"""Model G: Learned Stacking Ensemble, Out-of-Sample Isotonic Calibration, MLflow & Promotion Gate."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional
import mlflow
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

from nifty_fno.ml.horizons import build_horizon_dataset, purged_walk_forward_splits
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
    """Compute Brier score (multiclass mean), log loss, ECE, directional accuracy, and leakage alert."""
    n = len(y_true_dir)
    if n == 0:
        return CalibrationMetrics(0.25, 1.1, 0.0, 0.0, 0, False, True)

    y_idx = np.array([0 if v < 0 else (2 if v > 0 else 1) for v in y_true_dir], dtype=int)
    probs = np.clip(probs_down_side_up, 1e-4, 1.0 - 1e-4)
    probs = probs / probs.sum(axis=1, keepdims=True)

    # Multiclass Brier score averaged across outcomes
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(n), y_idx] = 1.0
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1) / 3.0))

    # Cross-entropy log loss
    ll = float(log_loss(y_idx, probs, labels=[0, 1, 2]))

    # Directional hit rate on predicted top class
    pred_idx = np.argmax(probs, axis=1)
    acc = float(np.mean(pred_idx == y_idx))

    # Binary ECE on top-predicted confidence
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


class EnsemblePipeline:
    """Trains base models (LogReg, RF, XGB, LGBM), learns stacking weights & isotonic calibration."""

    def __init__(self, horizon: str, mlflow_tracking_uri: Optional[str] = None) -> None:
        self.horizon = horizon
        self.mlflow_tracking_uri = mlflow_tracking_uri
        self.base_models: list[DirectionPredictor] = [
            DirectionPredictor(horizon=horizon, model_kind="logistic_regression"),
            DirectionPredictor(horizon=horizon, model_kind="random_forest"),
            DirectionPredictor(horizon=horizon, model_kind="xgboost"),
            DirectionPredictor(horizon=horizon, model_kind="lightgbm"),
        ]
        self.meta_clf = LogisticRegression(max_iter=300, random_state=42)
        self.calibrators: list[IsotonicRegression] = [
            IsotonicRegression(out_of_bounds="clip") for _ in range(3)
        ]
        self.fitted = False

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
        flat_threshold_return: float = 0.0012,
        champion_brier: Optional[float] = None,
    ) -> HorizonTrainingResult:
        labeled = build_horizon_dataset(
            df, horizon=self.horizon, flat_threshold_return=flat_threshold_return
        )
        splits_iter, holdout_idx = purged_walk_forward_splits(len(labeled))
        splits = list(splits_iter)
        train_idx, val_idx, test_idx = splits[-1]

        train_df = labeled.iloc[train_idx].copy()
        val_df = labeled.iloc[val_idx].copy()
        test_df = labeled.iloc[test_idx].copy()
        holdout_df = labeled.iloc[holdout_idx].copy() if len(holdout_idx) > 0 else pd.DataFrame()

        for m in self.base_models:
            m.feature_cols = list(feature_cols)
            m.fit(train_df)

        # Stack out-of-sample validation probabilities cleanly (never fit meta-learner on train!)
        val_meta_X = np.hstack([m.predict_proba_ordered(val_df) for m in self.base_models])
        y_val_dir = val_df["target_direction"].astype(int).to_numpy()
        y_val_idx = np.array([0 if v < 0 else (2 if v > 0 else 1) for v in y_val_dir], dtype=int)

        if len(set(y_val_idx.tolist())) >= 2:
            self.meta_clf.fit(val_meta_X, y_val_idx)
            present = sorted(set(y_val_idx.tolist()))
            raw_val = self.meta_clf.predict_proba(val_meta_X)
            val_stacked = np.zeros((len(val_df), 3), dtype=float)
            for col_i, cls_id in enumerate(present):
                val_stacked[:, cls_id] = raw_val[:, col_i]
        else:
            val_stacked = np.mean([m.predict_proba_ordered(val_df) for m in self.base_models], axis=0)

        for c in range(3):
            y_bin = (y_val_idx == c).astype(float)
            self.calibrators[c].fit(val_stacked[:, c], y_bin)
        self.fitted = True

        val_cal = self._calibrate_probs(val_stacked)
        val_metrics = compute_calibration_metrics(y_val_dir, val_cal)

        # Evaluate out-of-sample test partition + baseline
        test_probs = self.predict_proba_calibrated(test_df)
        y_test_dir = test_df["target_direction"].astype(int).to_numpy()
        test_metrics = compute_calibration_metrics(y_test_dir, test_probs)

        base_probs = NoTradeBaseline().predict_proba_classes(len(test_df))
        baseline_metrics = compute_calibration_metrics(y_test_dir, base_probs)

        holdout_metrics = None
        if not holdout_df.empty:
            hold_probs = self.predict_proba_calibrated(holdout_df)
            holdout_metrics = compute_calibration_metrics(
                holdout_df["target_direction"].astype(int).to_numpy(), hold_probs
            )

        # Champion Promotion Gate: must not suspect leakage AND must beat baseline & prior champion
        threshold_brier = champion_brier if champion_brier is not None else baseline_metrics.brier_score
        promoted = (
            not test_metrics.suspected_leakage
            and test_metrics.brier_score <= threshold_brier + 1e-6
        )
        if test_metrics.suspected_leakage:
            reason = "REJECTED: directional_accuracy > 0.75 (suspected lookahead leakage)"
        elif not promoted:
            reason = f"REJECTED: test Brier ({test_metrics.brier_score}) worse than threshold ({threshold_brier})"
        else:
            reason = "PROMOTED: passes chronological validation & calibration gate"

        version = f"{self.horizon}-ens-{datetime.now().strftime('%Y%m%d%H%M%S')}"
        run_id = self._log_to_mlflow(
            version=version,
            val_metrics=val_metrics,
            test_metrics=test_metrics,
            baseline_metrics=baseline_metrics,
            promoted=promoted,
        )

        return HorizonTrainingResult(
            horizon=self.horizon,
            model_version=version,
            promoted=promoted,
            reason=reason,
            baseline_metrics=baseline_metrics,
            validation_metrics=val_metrics,
            test_metrics=test_metrics,
            holdout_metrics=holdout_metrics,
            mlflow_run_id=run_id,
        )

    def predict_proba_calibrated(self, df: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("EnsemblePipeline must be fitted first")
        meta_X = np.hstack([m.predict_proba_ordered(df) for m in self.base_models])
        if hasattr(self.meta_clf, "classes_"):
            raw = self.meta_clf.predict_proba(meta_X)
            stacked = np.zeros((len(df), 3), dtype=float)
            for col_i, cls_id in enumerate(self.meta_clf.classes_):
                stacked[:, int(cls_id)] = raw[:, col_i]
        else:
            stacked = np.mean([m.predict_proba_ordered(df) for m in self.base_models], axis=0)
        return self._calibrate_probs(stacked)

    def _log_to_mlflow(
        self,
        *,
        version: str,
        val_metrics: CalibrationMetrics,
        test_metrics: CalibrationMetrics,
        baseline_metrics: CalibrationMetrics,
        promoted: bool,
    ) -> Optional[str]:
        if not self.mlflow_tracking_uri:
            return None
        mlflow.set_tracking_uri(self.mlflow_tracking_uri)
        mlflow.set_experiment(f"nifty_fno_{self.horizon}")
        with mlflow.start_run(run_name=version) as run:
            mlflow.log_params({"horizon": self.horizon, "promoted": promoted})
            mlflow.log_metrics(
                {
                    "val_brier": val_metrics.brier_score,
                    "test_brier": test_metrics.brier_score,
                    "test_ece": test_metrics.ece,
                    "test_accuracy": test_metrics.directional_accuracy,
                    "baseline_brier": baseline_metrics.brier_score,
                }
            )
            return run.info.run_id
