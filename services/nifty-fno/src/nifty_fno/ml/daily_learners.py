"""Phase 8: Fair regularized daily learners with train-fold-only preprocessing & nested inner-val selection."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
import yaml

from nifty_fno.analytics.chart_patterns import CHART_PATTERN_FEATURE_NAMES
from nifty_fno.ml.evaluation import (
    EvalProtocol,
    climatology_probs,
    evaluate_oos_predictions,
    expanding_walk_forward_folds,
    load_eval_protocol,
    multiclass_brier_sum,
    verify_temporal_order,
)
from nifty_fno.ml.horizons import HORIZON_CONFIGS, fit_deadband_threshold
from nifty_fno.ml.model_direction import DirectionPredictor
from nifty_fno.ml.registry import count_lineage_candidates, register_candidate_evaluation


DEFAULT_DAILY_CANDIDATES_PATH = Path(__file__).resolve().parents[3] / "config" / "daily_candidates.yaml"


def load_daily_candidates_config(path: Optional[Path] = None) -> dict[str, Any]:
    target = path or DEFAULT_DAILY_CANDIDATES_PATH
    return yaml.safe_load(target.read_text(encoding="utf-8"))


def assert_records_pit_safe(records: list[dict[str, Any]]) -> None:
    """Fail hard if any record used for morning decision time has known_at > decision_time."""
    for rec in records:
        kn = pd.Timestamp(rec["known_at"])
        dt = pd.Timestamp(rec["decision_time"])
        if kn > dt:
            raise ValueError(
                f"PIT violation for trade_date={rec.get('trade_date')}: known_at={kn.isoformat()} > decision_time={dt.isoformat()}"
            )


def select_usable_features_by_coverage(
    df: pd.DataFrame,
    cols: list[str],
    *,
    min_coverage_frac: float = 0.90,
) -> tuple[list[str], dict[str, float]]:
    """Keep only features present with non-NaN coverage >= `min_coverage_frac`; report dropped coverage."""
    usable: list[str] = []
    dropped: dict[str, float] = {}
    n = max(1, len(df))
    for c in cols:
        if c not in df.columns:
            dropped[c] = 0.0
            continue
        cov = float(df[c].notna().sum()) / n
        if cov >= min_coverage_frac:
            usable.append(c)
        else:
            dropped[c] = round(cov, 4)
    return usable, dropped


class TrainFoldPreprocessor:
    """Median impute -> winsorize at train-fold [low, high] quantiles -> standardize. Fit strictly on train."""

    def __init__(self, winsor_low: float = 0.01, winsor_high: float = 0.99) -> None:
        self.winsor_low = winsor_low
        self.winsor_high = winsor_high
        self.medians_: Optional[np.ndarray] = None
        self.lo_: Optional[np.ndarray] = None
        self.hi_: Optional[np.ndarray] = None
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None

    def fit(self, X_df: pd.DataFrame) -> "TrainFoldPreprocessor":
        arr = X_df.to_numpy(dtype=float)
        arr = np.where(np.isfinite(arr), arr, np.nan)
        meds = np.nanmedian(arr, axis=0)
        meds = np.where(np.isfinite(meds), meds, 0.0)
        filled = np.where(np.isnan(arr), meds[None, :], arr)
        lo = np.quantile(filled, self.winsor_low, axis=0)
        hi = np.quantile(filled, self.winsor_high, axis=0)
        clipped = np.clip(filled, lo[None, :], hi[None, :])
        mean = np.mean(clipped, axis=0)
        std = np.std(clipped, axis=0)
        std = np.where(std > 1e-8, std, 1.0)
        self.medians_ = meds
        self.lo_ = lo
        self.hi_ = hi
        self.mean_ = mean
        self.std_ = std
        return self

    def transform(self, X_df: pd.DataFrame) -> np.ndarray:
        assert self.medians_ is not None and self.lo_ is not None and self.hi_ is not None
        assert self.mean_ is not None and self.std_ is not None
        arr = X_df.to_numpy(dtype=float)
        arr = np.where(np.isfinite(arr), arr, np.nan)
        filled = np.where(np.isnan(arr), self.medians_[None, :], arr)
        clipped = np.clip(filled, self.lo_[None, :], self.hi_[None, :])
        return (clipped - self.mean_[None, :]) / self.std_[None, :]


def _align_probs(classes: np.ndarray, raw_probs: np.ndarray, n_classes: int = 3) -> np.ndarray:
    out = np.zeros((raw_probs.shape[0], n_classes), dtype=float)
    for ci, cls_id in enumerate(classes):
        out[:, int(cls_id)] = raw_probs[:, ci]
    row_sum = out.sum(axis=1, keepdims=True)
    return np.where(row_sum > 1e-12, out / np.maximum(row_sum, 1e-12), 1.0 / n_classes)


def nested_fit_predict_logreg_l2(
    X_tr_df: pd.DataFrame,
    y_tr_dir: np.ndarray,
    X_va_df: pd.DataFrame,
    y_va_dir: np.ndarray,
    X_te_df: pd.DataFrame,
    *,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Nested selection of (C, shrink_lambda) on inner validation block `va` by multiclass Brier."""
    wq = cfg.get("winsorize_quantiles", [0.01, 0.99])
    prep = TrainFoldPreprocessor(float(wq[0]), float(wq[1])).fit(X_tr_df)
    X_tr = prep.transform(X_tr_df)
    X_va = prep.transform(X_va_df)
    X_te = prep.transform(X_te_df)

    c_va = climatology_probs(y_tr_dir, n_out=len(y_va_dir))
    c_te = climatology_probs(y_tr_dir, n_out=len(X_te_df))
    y_tr_idx = y_tr_dir + 1

    best_brier = float("inf")
    best_c = float(cfg["C_grid"][0])
    best_lam = float(cfg["shrink_lambda_grid"][0])
    best_te_probs = c_te.copy()

    if len(np.unique(y_tr_idx)) < 2:
        return best_te_probs, {"chosen_C": best_c, "chosen_lambda": 1.0, "val_brier": multiclass_brier_sum(y_va_dir, c_va)}

    max_iter = int(cfg.get("max_iter", 500))
    for C in cfg["C_grid"]:
        clf = LogisticRegression(C=float(C), max_iter=max_iter, random_state=42)
        clf.fit(X_tr, y_tr_idx)
        p_va_raw = _align_probs(clf.classes_, clf.predict_proba(X_va))
        p_te_raw = _align_probs(clf.classes_, clf.predict_proba(X_te))
        for lam in cfg["shrink_lambda_grid"]:
            lam_f = float(lam)
            p_va = (1.0 - lam_f) * p_va_raw + lam_f * c_va
            brier_va = multiclass_brier_sum(y_va_dir, p_va)
            if brier_va < best_brier:
                best_brier = brier_va
                best_c = float(C)
                best_lam = lam_f
                best_te_probs = (1.0 - lam_f) * p_te_raw + lam_f * c_te

    return best_te_probs, {"chosen_C": best_c, "chosen_lambda": best_lam, "val_brier": round(best_brier, 6)}


def nested_fit_predict_lgbm_small(
    X_tr_df: pd.DataFrame,
    y_tr_dir: np.ndarray,
    X_va_df: pd.DataFrame,
    y_va_dir: np.ndarray,
    X_te_df: pd.DataFrame,
    *,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Small heavily-regularized LightGBM with train-median imputation & inner-val shrink lambda selection."""
    prep = TrainFoldPreprocessor(0.0, 1.0).fit(X_tr_df)
    X_tr = prep.transform(X_tr_df)
    X_va = prep.transform(X_va_df)
    X_te = prep.transform(X_te_df)

    c_va = climatology_probs(y_tr_dir, n_out=len(y_va_dir))
    c_te = climatology_probs(y_tr_dir, n_out=len(X_te_df))
    y_tr_idx = y_tr_dir + 1

    if len(np.unique(y_tr_idx)) < 2:
        return c_te.copy(), {"chosen_lambda": 1.0, "val_brier": multiclass_brier_sum(y_va_dir, c_va)}

    params = dict(cfg["params"])
    clf = lgb.LGBMClassifier(**params)
    clf.fit(X_tr, y_tr_idx)
    p_va_raw = _align_probs(clf.classes_, clf.predict_proba(X_va))
    p_te_raw = _align_probs(clf.classes_, clf.predict_proba(X_te))

    best_brier = float("inf")
    best_lam = float(cfg["shrink_lambda_grid"][0])
    best_te_probs = c_te.copy()
    for lam in cfg["shrink_lambda_grid"]:
        lam_f = float(lam)
        p_va = (1.0 - lam_f) * p_va_raw + lam_f * c_va
        brier_va = multiclass_brier_sum(y_va_dir, p_va)
        if brier_va < best_brier:
            best_brier = brier_va
            best_lam = lam_f
            best_te_probs = (1.0 - lam_f) * p_te_raw + lam_f * c_te

    return best_te_probs, {"chosen_lambda": best_lam, "val_brier": round(best_brier, 6)}


def resolve_feature_set_cols(
    name: str,
    cfg: dict[str, Any],
    daily_df: pd.DataFrame,
    *,
    extra_fno_cols: Optional[list[str]] = None,
) -> list[str]:
    fs_cfg = cfg["feature_sets"]
    if name == "price_plus_fno":
        base = list(fs_cfg["price_plus_context"]) + list(extra_fno_cols or [])
        return base
    if name == "price_plus_fno_plus_patterns":
        base = list(fs_cfg["price_plus_context"]) + list(extra_fno_cols or [])
        return base + [c for c in CHART_PATTERN_FEATURE_NAMES if c in daily_df.columns]
    spec = fs_cfg[name]
    if isinstance(spec, list):
        return list(spec)
    if "columns" in spec:
        return list(spec["columns"])
    base_spec = fs_cfg[spec["base"]]
    base = list(base_spec["columns"]) if isinstance(base_spec, dict) and "columns" in base_spec else list(base_spec)
    if spec.get("include_chart_patterns"):
        base += [c for c in CHART_PATTERN_FEATURE_NAMES if c in daily_df.columns]
    return base


def evaluate_daily_learners_matrix(
    daily_df: pd.DataFrame,
    *,
    feature_set_names: list[str],
    learner_names: list[str] = ("logreg_l2", "lgbm_small", "legacy_lgbm"),  # type: ignore[assignment]
    horizons: tuple[str, ...] = ("1d", "3d", "7d"),
    candidates_cfg: Optional[dict[str, Any]] = None,
    protocol: Optional[EvalProtocol] = None,
    registry_path: Optional[Path] = None,
    lineage: str = "daily_nsei",
    data_manifest_hash: str = "unknown",
    extra_fno_cols: Optional[list[str]] = None,
    compute_perm_importance: bool = False,
) -> dict[str, Any]:
    """
    Evaluate `(horizon, feature_set, learner)` combinations using nested inner-val hyperparameter
    selection and Protocol v1.1.0 multi-block bootstrap & cumulative candidate registry Bonferroni.
    Comparing combinations on outer OOS is DIAGNOSTIC only.
    """
    cfg = candidates_cfg or load_daily_candidates_config()
    proto = protocol or load_eval_protocol(version="1.1.0")
    min_cov = float(cfg.get("min_feature_coverage_frac", 0.90))

    # First register every combination to be evaluated so Bonferroni reflects cumulative looks truthfully
    if registry_path is not None:
        for h in horizons:
            for fs_name in feature_set_names:
                for l_name in learner_names:
                    role = str(cfg["learners"][l_name].get("role", "DIAGNOSTIC"))
                    register_candidate_evaluation(
                        registry_path,
                        lineage=lineage,
                        horizon=h,
                        feature_set=fs_name,
                        learner_family=l_name,
                        target="direction_3c",
                        protocol_version=proto.protocol_version,
                        data_manifest_hash=data_manifest_hash,
                        status=role,
                    )
        n_cand = max(1, count_lineage_candidates(registry_path, lineage))
    else:
        n_cand = max(1, len(horizons) * len(feature_set_names) * len(learner_names))

    report: dict[str, Any] = {
        "schema_version": cfg.get("schema_version", "daily-candidates-v1"),
        "protocol_version": proto.protocol_version,
        "cumulative_candidates_for_lineage": n_cand,
        "alpha_bonferroni": round(proto.alpha_family / n_cand, 6),
        "lineage": lineage,
        "data_manifest_hash": data_manifest_hash,
        "min_feature_coverage_frac": min_cov,
        "outer_comparison_note": "DIAGNOSTIC only; hyperparameters chosen on inner val block only.",
        "horizons": {},
    }

    for h in horizons:
        spec = HORIZON_CONFIGS[h]
        target_col = f"fwd_ret_{h}"
        if target_col not in daily_df.columns:
            continue
        sub = daily_df.dropna(subset=[target_col]).reset_index(drop=True)
        if len(sub) < 60:
            report["horizons"][h] = {"status": "INSUFFICIENT_SAMPLES", "rows": int(len(sub))}
            continue

        purge = max(spec.purge_bars, spec.bars_ahead + proto.min_purge_offset)
        folds, _ = expanding_walk_forward_folds(
            len(sub),
            bars_ahead=spec.bars_ahead,
            n_folds=proto.min_folds,
            purge_gap=purge,
            embargo=max(spec.embargo_bars, proto.min_embargo_bars),
            val_frac_of_dev_fold=proto.val_frac_of_dev_fold,
            holdout_frac=proto.holdout_frac,
            min_train_rows=20,
            min_val_rows=10,
            min_test_rows=8,
        )

        h_res: dict[str, Any] = {}
        for fs_name in feature_set_names:
            raw_cols = resolve_feature_set_cols(fs_name, cfg, sub, extra_fno_cols=extra_fno_cols)
            usable, dropped = select_usable_features_by_coverage(sub, raw_cols, min_coverage_frac=min_cov)
            if not usable:
                h_res[fs_name] = {"status": "NO_USABLE_FEATURES", "dropped_coverage": dropped}
                continue

            learners_out: dict[str, Any] = {}
            for l_name in learner_names:
                l_cfg = cfg["learners"][l_name]
                role = str(l_cfg.get("role", "DIAGNOSTIC"))
                oof_y, oof_p, oof_c, f_bss = [], [], [], []
                selected_params: list[dict[str, Any]] = []
                perm_deltas: dict[str, list[float]] = {c: [] for c in usable} if (compute_perm_importance and l_name == "logreg_l2") else {}
                rng = np.random.default_rng(42)

                for fold in folds:
                    tr = sub.iloc[fold.train_idx].copy()
                    va = sub.iloc[fold.val_idx].copy()
                    te = sub.iloc[fold.test_idx].copy()
                    verify_temporal_order(tr["decision_time"], va["decision_time"], te["decision_time"])
                    thresh = fit_deadband_threshold(
                        tr[target_col].to_numpy(dtype=float),
                        quantile=proto.train_abs_return_quantile,
                        min_floor=proto.min_floor_return,
                    )
                    y_tr = np.where(tr[target_col].to_numpy(dtype=float) > thresh, 1, np.where(tr[target_col].to_numpy(dtype=float) < -thresh, -1, 0))
                    y_va = np.where(va[target_col].to_numpy(dtype=float) > thresh, 1, np.where(va[target_col].to_numpy(dtype=float) < -thresh, -1, 0))
                    y_te = np.where(te[target_col].to_numpy(dtype=float) > thresh, 1, np.where(te[target_col].to_numpy(dtype=float) < -thresh, -1, 0))
                    c_te = climatology_probs(y_tr, len(te))

                    if l_name == "logreg_l2":
                        p_te, sel = nested_fit_predict_logreg_l2(tr[usable], y_tr, va[usable], y_va, te[usable], cfg=l_cfg)
                        selected_params.append(sel)
                        if compute_perm_importance:
                            bm_f = multiclass_brier_sum(y_te, p_te)
                            for col_i, col_name in enumerate(usable):
                                te_perm = te[usable].copy()
                                vals = te_perm[col_name].to_numpy(copy=True)
                                rng.shuffle(vals)
                                te_perm[col_name] = vals
                                pp, _ = nested_fit_predict_logreg_l2(tr[usable], y_tr, va[usable], y_va, te_perm, cfg=l_cfg)
                                perm_deltas[col_name].append(multiclass_brier_sum(y_te, pp) - bm_f)
                    elif l_name == "lgbm_small":
                        p_te, sel = nested_fit_predict_lgbm_small(tr[usable], y_tr, va[usable], y_va, te[usable], cfg=l_cfg)
                        selected_params.append(sel)
                    elif l_name == "legacy_lgbm":
                        tr_leg = tr.copy()
                        tr_leg["target_return"] = tr[target_col].to_numpy(dtype=float)
                        tr_leg["target_range_pct"] = np.abs(tr_leg["target_return"])
                        tr_leg["target_direction"] = y_tr
                        mdl = DirectionPredictor(horizon=h, model_kind="lightgbm", feature_cols=usable)
                        mdl.fit(tr_leg)
                        p_te = mdl.predict_proba_ordered(te)
                        selected_params.append({"note": "legacy_default_no_val_selection"})
                    else:
                        raise ValueError(f"Unknown daily learner: {l_name}")

                    bm = multiclass_brier_sum(y_te, p_te)
                    bc = multiclass_brier_sum(y_te, c_te)
                    f_bss.append(1.0 - bm / max(bc, 1e-12))
                    oof_y.append(y_te)
                    oof_p.append(p_te)
                    oof_c.append(c_te)

                oos = evaluate_oos_predictions(
                    y_true_dir=np.concatenate(oof_y),
                    probs_model=np.vstack(oof_p),
                    probs_climatology=np.vstack(oof_c),
                    bars_ahead=spec.bars_ahead,
                    fold_bss_values=f_bss,
                    protocol=proto,
                    n_candidates_tried=n_cand,
                    median_bars_per_session=1,
                )
                entry_out: dict[str, Any] = {
                    "role": role,
                    "n_oos": oos["n_oos"],
                    "n_eff": oos["n_eff"],
                    "n_boot_used": oos["n_boot_used"],
                    "bss": oos["bss"],
                    "bss_ci_low": oos["bss_ci_low"],
                    "bss_ci_high": oos["bss_ci_high"],
                    "boot_se": oos["boot_se"],
                    "mde_bss_80pct": oos["mde_bss_80pct"],
                    "mde_bss_80pct_max_block": oos["mde_bss_80pct_max_block"],
                    "actionable_bss": oos["actionable_bss"],
                    "block_len": oos["block_len"],
                    "block_len_cis": oos["block_len_cis"],
                    "overlapping_diagnostics": oos["overlapping_diagnostics"],
                    "alpha_bonferroni": oos["alpha_bonferroni"],
                    "folds_positive_bss": oos["folds_positive_bss"],
                    "folds_evaluated": oos["folds_evaluated"],
                    "skill_verdict": oos["skill_verdict"],
                    "non_flat_accuracy": oos["non_flat"]["accuracy"],
                    "selected_hyperparams_per_fold": selected_params,
                }
                if perm_deltas:
                    entry_out["oos_permutation_brier_delta"] = dict(
                        sorted(
                            ((k, round(float(np.mean(v)), 6)) for k, v in perm_deltas.items()),
                            key=lambda kv: kv[1],
                            reverse=True,
                        )
                    )
                learners_out[l_name] = entry_out

                if registry_path is not None:
                    register_candidate_evaluation(
                        registry_path,
                        lineage=lineage,
                        horizon=h,
                        feature_set=fs_name,
                        learner_family=l_name,
                        target="direction_3c",
                        protocol_version=proto.protocol_version,
                        data_manifest_hash=data_manifest_hash,
                        status=role,
                        verdict=oos["skill_verdict"],
                        bss=oos["bss"],
                    )

            h_res[fs_name] = {
                "usable_features": usable,
                "usable_count": len(usable),
                "dropped_coverage": dropped,
                "learners": learners_out,
            }
        report["horizons"][h] = h_res
    return report
