"""Model G: Learned Stacking Ensemble, Out-of-Sample Isotonic Calibration, MLflow & Promotion Gate."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional
import mlflow
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from nifty_fno.ml.evaluation import (
    EvalProtocol,
    ModelMetadata,
    PromotionStatus,
    SkillVerdict,
    check_feature_leakage_canary,
    climatology_probs,
    compute_artifact_checksum,
    evaluate_oos_predictions,
    evaluate_promotion_decision,
    expanding_walk_forward_folds,
    load_eval_protocol,
    multiclass_brier_sum,
    verify_temporal_order,
)
from nifty_fno.ml.horizons import HORIZON_CONFIGS, build_horizon_dataset
from nifty_fno.ml.model_direction import DirectionPredictor, NoTradeBaseline


@dataclass(frozen=True)
class CalibrationMetrics:
    brier_score: float
    log_loss_val: float
    ece: float
    directional_accuracy: float
    sample_count: int
    suspected_leakage: bool
    calibration_degraded: bool


def compute_calibration_metrics(
    y_true_dir: np.ndarray,
    probs_down_side_up: np.ndarray,
    *,
    brier_degradation_limit: float = 0.30,
    ece_degradation_limit: float = 0.15,
    leakage_accuracy_limit: float = 0.60,
) -> CalibrationMetrics:
    """Compute legacy mean-class Brier score, log loss, top-1 ECE, hit rate, and >60% warning flag."""
    n = len(y_true_dir)
    if n == 0:
        return CalibrationMetrics(0.25, 1.1, 0.0, 0.0, 0, False, True)

    y_idx = np.array([0 if v < 0 else (2 if v > 0 else 1) for v in y_true_dir], dtype=int)
    probs = np.clip(probs_down_side_up, 1e-4, 1.0 - 1e-4)
    probs = probs / probs.sum(axis=1, keepdims=True)

    # Mean-per-class Brier (== multiclass Brier sum / 3) retained for backward compatibility
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(n), y_idx] = 1.0
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1) / 3.0))

    ll = float(log_loss(y_idx, probs, labels=[0, 1, 2]))
    pred_idx = np.argmax(probs, axis=1)
    acc = float(np.mean(pred_idx == y_idx))

    conf = np.max(probs, axis=1)
    correct = (pred_idx == y_idx).astype(float)
    bins = np.linspace(0.0, 1.0, 9)
    ece = 0.0
    for i in range(8):
        mask = (conf >= bins[i]) & (conf < bins[i + 1] if i < 7 else conf <= bins[i + 1])
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(float(np.mean(correct[mask])) - float(np.mean(conf[mask])))

    suspected_leakage = acc > leakage_accuracy_limit
    degraded = brier > brier_degradation_limit or ece > ece_degradation_limit
    return CalibrationMetrics(
        brier_score=round(brier, 6),
        log_loss_val=round(ll, 6),
        ece=round(float(ece), 6),
        directional_accuracy=round(acc, 6),
        sample_count=n,
        suspected_leakage=suspected_leakage,
        calibration_degraded=degraded,
    )


@dataclass
class HorizonTrainingResult:
    horizon: str
    model_version: str
    promoted: bool
    reason: str
    baseline_metrics: CalibrationMetrics
    validation_metrics: CalibrationMetrics
    test_metrics: CalibrationMetrics
    holdout_metrics: Optional[CalibrationMetrics]
    mlflow_run_id: Optional[str] = None
    skill_verdict: SkillVerdict = "INSUFFICIENT_SAMPLES"
    status: PromotionStatus = "INSUFFICIENT_EVIDENCE"
    bss: Optional[float] = None
    bss_ci_low: Optional[float] = None
    bss_ci_high: Optional[float] = None
    n_oos: int = 0
    n_eff: int = 0
    folds_evaluated: int = 0
    fold_metrics: list[dict[str, Any]] = field(default_factory=list)
    oos_summary: dict[str, Any] = field(default_factory=dict)
    evaluation_protocol_version: str = "1.0.0"
    fit_window: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    leakage_canary: dict[str, Any] = field(default_factory=dict)


def _fit_meta_and_calibrators(
    base_models: list[DirectionPredictor],
    val_df: pd.DataFrame,
    *,
    purge_gap: int,
    random_state: int = 42,
) -> tuple[LogisticRegression, list[IsotonicRegression], np.ndarray]:
    """Fit stacking meta-learner and per-class isotonic calibrators strictly chronologically on val_df."""
    meta_clf = LogisticRegression(C=0.4, max_iter=300, random_state=random_state)
    calibrators = [IsotonicRegression(y_min=0.02, y_max=0.98, out_of_bounds="clip") for _ in range(3)]
    val_meta_X = np.hstack([m.predict_proba_ordered(val_df) for m in base_models])
    avg_probs = np.mean([m.predict_proba_ordered(val_df) for m in base_models], axis=0)
    y_val_dir = val_df["target_direction"].astype(int).to_numpy()
    y_val_idx = np.array([0 if v < 0 else (2 if v > 0 else 1) for v in y_val_dir], dtype=int)

    # Strictly chronological internal OOF blocks inside val_df (no future validation rows used for earlier rows)
    n_val = len(val_df)
    oof_stacked = avg_probs.copy()
    if n_val >= max(24, purge_gap * 3 + 12):
        bounds = np.linspace(0, n_val, 4, dtype=int)
        for b_idx in (1, 2):
            s, e = int(bounds[b_idx]), int(bounds[b_idx + 1])
            tr_end = max(0, s - purge_gap)
            if tr_end >= 12 and len(set(y_val_idx[:tr_end].tolist())) >= 2:
                fold_meta = LogisticRegression(C=0.4, max_iter=300, random_state=random_state)
                fold_meta.fit(val_meta_X[:tr_end], y_val_idx[:tr_end])
                raw = fold_meta.predict_proba(val_meta_X[s:e])
                block_p = np.zeros((e - s, 3), dtype=float)
                for col_i, cls_id in enumerate(fold_meta.classes_):
                    block_p[:, int(cls_id)] = raw[:, col_i]
                oof_stacked[s:e] = block_p

    if len(set(y_val_idx.tolist())) >= 2:
        meta_clf.fit(val_meta_X, y_val_idx)

    for c in range(3):
        y_bin = (y_val_idx == c).astype(float)
        if len(y_bin) >= 2 and len(set(y_bin.tolist())) >= 2:
            calibrators[c].fit(oof_stacked[:, c], y_bin)
        else:
            # Constant target fallback: isotonic identity map across [0, 1]
            calibrators[c].fit(np.array([0.0, 1.0]), np.array([float(y_bin.mean()), float(y_bin.mean())]))
    return meta_clf, calibrators, oof_stacked


def _apply_stack_and_cal(
    base_models: list[DirectionPredictor],
    meta_clf: LogisticRegression,
    calibrators: list[IsotonicRegression],
    df: pd.DataFrame,
) -> np.ndarray:
    meta_X = np.hstack([m.predict_proba_ordered(df) for m in base_models])
    if hasattr(meta_clf, "classes_"):
        raw = meta_clf.predict_proba(meta_X)
        stacked = np.zeros((len(df), 3), dtype=float)
        for col_i, cls_id in enumerate(meta_clf.classes_):
            stacked[:, int(cls_id)] = raw[:, col_i]
    else:
        stacked = np.mean([m.predict_proba_ordered(df) for m in base_models], axis=0)
    cal = np.zeros_like(stacked)
    for c in range(3):
        cal[:, c] = calibrators[c].predict(stacked[:, c])
    row_sum = np.maximum(cal.sum(axis=1, keepdims=True), 1e-9)
    return np.clip(cal / row_sum, 1e-4, 1.0 - 1e-4)


class EnsemblePipeline:
    """Trains base models (LogReg, RF, XGB, LGBM) with expanding purged walk-forward & skill gating."""

    def __init__(
        self,
        horizon: str,
        mlflow_tracking_uri: Optional[str] = None,
        protocol: Optional[EvalProtocol] = None,
    ) -> None:
        self.horizon = horizon
        self.mlflow_tracking_uri = mlflow_tracking_uri
        self.protocol = protocol or load_eval_protocol()
        self.base_models: list[DirectionPredictor] = self._new_base_models()
        self.meta_clf = LogisticRegression(C=0.4, max_iter=300, random_state=42)
        self.calibrators: list[IsotonicRegression] = [
            IsotonicRegression(y_min=0.02, y_max=0.98, out_of_bounds="clip") for _ in range(3)
        ]
        self.fitted = False
        self.last_result: Optional[HorizonTrainingResult] = None

    def _new_base_models(self) -> list[DirectionPredictor]:
        return [
            DirectionPredictor(horizon=self.horizon, model_kind="logistic_regression"),
            DirectionPredictor(horizon=self.horizon, model_kind="random_forest"),
            DirectionPredictor(horizon=self.horizon, model_kind="xgboost"),
            DirectionPredictor(horizon=self.horizon, model_kind="lightgbm"),
        ]

    def _calibrate_probs(self, raw_probs: np.ndarray) -> np.ndarray:
        cal = np.zeros_like(raw_probs)
        for c in range(3):
            cal[:, c] = self.calibrators[c].predict(raw_probs[:, c])
        row_sum = np.maximum(cal.sum(axis=1, keepdims=True), 1e-9)
        return np.clip(cal / row_sum, 1e-4, 1.0 - 1e-4)

    def fit_and_evaluate(
        self,
        df: pd.DataFrame,
        *,
        feature_cols: list[str],
        flat_threshold_return: Optional[float] = None,
        champion_brier: Optional[float] = None,
        n_horizons_evaluated: int = 1,
    ) -> HorizonTrainingResult:
        spec = HORIZON_CONFIGS[self.horizon]
        purge_gap = max(spec.purge_bars, spec.bars_ahead + self.protocol.min_purge_offset)
        embargo = max(spec.embargo_bars, self.protocol.min_embargo_bars)

        labeled = build_horizon_dataset(
            df,
            horizon=self.horizon,
            flat_threshold_return=flat_threshold_return if flat_threshold_return is not None else 0.0012,
        )
        folds, holdout_idx = expanding_walk_forward_folds(
            len(labeled),
            bars_ahead=spec.bars_ahead,
            n_folds=self.protocol.min_folds,
            purge_gap=purge_gap,
            embargo=embargo,
            val_frac_of_dev_fold=self.protocol.val_frac_of_dev_fold,
            holdout_frac=self.protocol.holdout_frac,
        )
        holdout_df = labeled.iloc[holdout_idx].copy() if len(holdout_idx) > 0 else pd.DataFrame()

        # Leakage canary across full dev features (never peeking at holdout)
        dev_end = int(holdout_idx[0]) if len(holdout_idx) > 0 else len(labeled)
        X_dev_check = labeled.iloc[:dev_end][feature_cols].astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()
        y_dev_ret = labeled.iloc[:dev_end]["target_return"].astype(float).to_numpy()
        canary = check_feature_leakage_canary(
            X_dev_check,
            y_dev_ret,
            feature_cols,
            corr_threshold=self.protocol.canary_corr_threshold,
            single_feature_bss_threshold=self.protocol.canary_single_feature_bss_threshold,
        )

        oof_y_parts: list[np.ndarray] = []
        oof_p_parts: list[np.ndarray] = []
        oof_c_parts: list[np.ndarray] = []
        fold_metrics: list[dict[str, Any]] = []
        fold_bss_values: list[float] = []
        last_val_oof_y = np.array([], dtype=int)
        last_val_oof_p = np.zeros((0, 3), dtype=float)

        for fold in folds:
            tr_df = labeled.iloc[fold.train_idx].copy()
            va_df = labeled.iloc[fold.val_idx].copy()
            te_df = labeled.iloc[fold.test_idx].copy()
            verify_temporal_order(tr_df["event_time"], va_df["event_time"], te_df["event_time"])

            f_models = self._new_base_models()
            for m in f_models:
                m.feature_cols = list(feature_cols)
                m.fit(tr_df)

            f_meta, f_cals, val_oof_p = _fit_meta_and_calibrators(f_models, va_df, purge_gap=purge_gap)
            te_probs = _apply_stack_and_cal(f_models, f_meta, f_cals, te_df)
            y_te = te_df["target_direction"].astype(int).to_numpy()
            y_tr_all = np.concatenate([tr_df["target_direction"].astype(int).to_numpy(), va_df["target_direction"].astype(int).to_numpy()])
            c_te = climatology_probs(y_tr_all, len(te_df))

            bm = multiclass_brier_sum(y_te, te_probs)
            bc = multiclass_brier_sum(y_te, c_te)
            f_bss = float(1.0 - bm / max(bc, 1e-12))
            fold_bss_values.append(f_bss)
            fold_metrics.append(
                {
                    "fold": fold.fold_index,
                    "n_train": int(len(tr_df)),
                    "n_val": int(len(va_df)),
                    "n_test": int(len(te_df)),
                    "brier_model_sum": round(bm, 6),
                    "brier_clim_sum": round(bc, 6),
                    "bss": round(f_bss, 6),
                    "train_end": str(tr_df["event_time"].iloc[-1]),
                    "test_start": str(te_df["event_time"].iloc[0]),
                    "test_end": str(te_df["event_time"].iloc[-1]),
                }
            )
            oof_y_parts.append(y_te)
            oof_p_parts.append(te_probs)
            oof_c_parts.append(c_te)
            last_val_oof_y = va_df["target_direction"].astype(int).to_numpy()
            last_val_oof_p = val_oof_p

        pooled_y = np.concatenate(oof_y_parts)
        pooled_p = np.vstack(oof_p_parts)
        pooled_c = np.vstack(oof_c_parts)

        oos_summary = evaluate_oos_predictions(
            y_true_dir=pooled_y,
            probs_model=pooled_p,
            probs_climatology=pooled_c,
            bars_ahead=spec.bars_ahead,
            fold_bss_values=fold_bss_values,
            protocol=self.protocol,
            n_horizons_evaluated=n_horizons_evaluated,
            n_candidates_tried=max(1, n_horizons_evaluated),
        )

        val_metrics = compute_calibration_metrics(last_val_oof_y, last_val_oof_p)
        test_metrics = compute_calibration_metrics(pooled_y, pooled_p)
        baseline_metrics = compute_calibration_metrics(pooled_y, pooled_c)

        # Fit pre-holdout candidate for single quarantined holdout evaluation
        dev_df = labeled.iloc[:dev_end].copy()
        val_len = max(8, int(round(len(dev_df) * self.protocol.val_frac_of_dev_fold)))
        tr_end = max(12, len(dev_df) - purge_gap - val_len)
        pre_models = self._new_base_models()
        for m in pre_models:
            m.feature_cols = list(feature_cols)
            m.fit(dev_df.iloc[:tr_end])
        pre_meta, pre_cals, _ = _fit_meta_and_calibrators(
            pre_models, dev_df.iloc[tr_end + purge_gap :], purge_gap=purge_gap
        )

        holdout_metrics = None
        if not holdout_df.empty:
            hold_probs = _apply_stack_and_cal(pre_models, pre_meta, pre_cals, holdout_df)
            holdout_metrics = compute_calibration_metrics(
                holdout_df["target_direction"].astype(int).to_numpy(), hold_probs
            )

        # Refit final deployment ensemble on dev_df (or all labeled if caller wants live refit)
        self.base_models = pre_models
        self.meta_clf = pre_meta
        self.calibrators = pre_cals
        self.fitted = True

        promoted, status, reason = evaluate_promotion_decision(
            oos_summary=oos_summary,
            leakage_detected=bool(canary["leakage_detected"]),
            protocol=self.protocol,
        )
        # Honor optional stricter champion Brier bound without relaxing skill gate
        if promoted and champion_brier is not None and test_metrics.brier_score > champion_brier + 1e-6:
            promoted = False
            status = "REJECTED"
            reason = f"REJECTED: pooled OOS Brier ({test_metrics.brier_score:.4f}) worse than champion ({champion_brier:.4f})"

        warnings: list[str] = []
        if test_metrics.suspected_leakage:
            warnings.append(
                f"ACCURACY_WARNING: directional_accuracy={test_metrics.directional_accuracy:.2%} > {self.protocol.leakage_warning_accuracy:.0%} (smell test warning; inspect labels/features)"
            )
        if canary["leakage_detected"]:
            warnings.append(f"LEAKAGE_CANARY: flagged {canary['flagged_features']}")

        version = f"{self.horizon}-ens-{datetime.now().strftime('%Y%m%d%H%M%S')}"
        run_id = self._log_to_mlflow(
            version=version,
            val_metrics=val_metrics,
            test_metrics=test_metrics,
            baseline_metrics=baseline_metrics,
            oos_summary=oos_summary,
            promoted=promoted,
            status=status,
        )

        fit_window = {
            "total_labeled": int(len(labeled)),
            "dev_rows": int(dev_end),
            "holdout_rows": int(len(holdout_df)),
            "purge_gap": purge_gap,
            "embargo": embargo,
            "start_time": str(labeled["event_time"].iloc[0]),
            "end_time": str(labeled["event_time"].iloc[-1]),
        }

        result = HorizonTrainingResult(
            horizon=self.horizon,
            model_version=version,
            promoted=promoted,
            reason=reason,
            baseline_metrics=baseline_metrics,
            validation_metrics=val_metrics,
            test_metrics=test_metrics,
            holdout_metrics=holdout_metrics,
            mlflow_run_id=run_id,
            skill_verdict=oos_summary["skill_verdict"],
            status=status,
            bss=oos_summary["bss"],
            bss_ci_low=oos_summary["bss_ci_low"],
            bss_ci_high=oos_summary["bss_ci_high"],
            n_oos=oos_summary["n_oos"],
            n_eff=oos_summary["n_eff"],
            folds_evaluated=oos_summary["folds_evaluated"],
            fold_metrics=fold_metrics,
            oos_summary=oos_summary,
            evaluation_protocol_version=self.protocol.protocol_version,
            fit_window=fit_window,
            warnings=warnings,
            leakage_canary=canary,
        )
        self.last_result = result
        return result

    def predict_proba_calibrated(self, df: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("EnsemblePipeline must be fitted first")
        return _apply_stack_and_cal(self.base_models, self.meta_clf, self.calibrators, df)

    def get_metadata(self) -> dict[str, Any]:
        res = self.last_result
        return ModelMetadata(
            model_name=f"EnsemblePipeline[{self.horizon}]",
            training_status="FITTED" if self.fitted else "UNFITTED",
            dataset_identity=res.fit_window.get("start_time") if res else None,
            sample_count=int(res.fit_window.get("total_labeled", 0)) if res else 0,
            training_period=(
                f"{res.fit_window.get('start_time')} -> {res.fit_window.get('end_time')}" if res else None
            ),
            feature_schema_version=res.evaluation_protocol_version if res else None,
            model_version=res.model_version if res else None,
            validation_results=res.oos_summary if res else {},
            calibration_status=res.status if res else "UNVERIFIED",
            artifact_checksum=compute_artifact_checksum(res.oos_summary) if res else None,
            using_fallback=not self.fitted,
            notes=res.reason if res else "EnsemblePipeline has not been fitted yet.",
        ).to_dict()

    def _log_to_mlflow(
        self,
        *,
        version: str,
        val_metrics: CalibrationMetrics,
        test_metrics: CalibrationMetrics,
        baseline_metrics: CalibrationMetrics,
        oos_summary: dict[str, Any],
        promoted: bool,
        status: PromotionStatus,
    ) -> Optional[str]:
        if not self.mlflow_tracking_uri:
            return None
        mlflow.set_tracking_uri(self.mlflow_tracking_uri)
        mlflow.set_experiment(f"nifty_fno_{self.horizon}")
        with mlflow.start_run(run_name=version) as run:
            mlflow.log_params(
                {
                    "horizon": self.horizon,
                    "promoted": promoted,
                    "status": status,
                    "skill_verdict": oos_summary.get("skill_verdict"),
                    "protocol_version": self.protocol.protocol_version,
                    "folds_evaluated": oos_summary.get("folds_evaluated"),
                }
            )
            mlflow.log_metrics(
                {
                    "val_brier": val_metrics.brier_score,
                    "test_brier": test_metrics.brier_score,
                    "test_ece": test_metrics.ece,
                    "test_accuracy": test_metrics.directional_accuracy,
                    "baseline_brier": baseline_metrics.brier_score,
                    "bss": float(oos_summary.get("bss", 0.0)),
                    "bss_ci_low": float(oos_summary.get("bss_ci_low", 0.0)),
                    "n_oos": float(oos_summary.get("n_oos", 0)),
                }
            )
            return run.info.run_id
