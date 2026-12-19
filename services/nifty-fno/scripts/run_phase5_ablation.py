"""Phase 5 D9 capacity, drop-column ablation, OOS permutation importance, and alternative-target evaluation."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVICE_ROOT / "src"))

from nifty_fno.analytics.chart_patterns import CHART_PATTERN_FEATURE_NAMES
from nifty_fno.ml.evaluation import (
    climatology_probs,
    evaluate_oos_predictions,
    expanding_walk_forward_folds,
    load_eval_protocol,
    multiclass_brier_sum,
    verify_temporal_order,
)
from nifty_fno.ml.horizons import compute_session_aware_forward_labels, fit_deadband_threshold
from nifty_fno.ml.registry import build_dataset_manifest, count_lineage_candidates, write_dataset_manifest
from nifty_fno.ml.short_term_trainer import SHORT_TERM_FEATURES, SHORT_TERM_SPECS, compute_intraday_short_term_features
from nifty_fno.ml.targets import evaluate_alternative_targets


def _eval_feature_subset(
    df: pd.DataFrame,
    horizon: str,
    cols: list[str],
    *,
    compute_perm_importance: bool = False,
) -> dict[str, Any]:
    spec = SHORT_TERM_SPECS[horizon]
    proto = load_eval_protocol()
    k = int(spec["bars_ahead"])
    purge = k + 1
    feat_df = compute_intraday_short_term_features(df, annual_periods=float(spec["annual_periods"]))
    lbl_df = compute_session_aware_forward_labels(feat_df, bars_ahead=k, is_intraday=True)
    feat_df["fwd_ret"] = lbl_df["target_return"]
    labeled = feat_df.iloc[26:].dropna(subset=["fwd_ret", *cols]).reset_index(drop=True)

    folds, _ = expanding_walk_forward_folds(
        len(labeled),
        bars_ahead=k,
        n_folds=proto.min_folds,
        purge_gap=purge,
        embargo=proto.min_embargo_bars,
        val_frac_of_dev_fold=proto.val_frac_of_dev_fold,
        holdout_frac=proto.holdout_frac,
    )
    oof_p: list[np.ndarray] = []
    oof_c: list[np.ndarray] = []
    oof_y: list[np.ndarray] = []
    fold_bsss: list[float] = []
    perm_deltas: dict[str, list[float]] = {c: [] for c in cols} if compute_perm_importance else {}
    rng = np.random.default_rng(42)

    for f in folds:
        tr_idx = np.concatenate([f.train_idx, f.val_idx])
        te_idx = f.test_idx
        verify_temporal_order(
            pd.to_datetime(labeled.iloc[f.train_idx]["event_time"]),
            pd.to_datetime(labeled.iloc[f.val_idx]["event_time"]),
            pd.to_datetime(labeled.iloc[te_idx]["event_time"]),
        )
        tr = labeled.iloc[tr_idx]
        te = labeled.iloc[te_idx]
        thr = fit_deadband_threshold(tr["fwd_ret"].to_numpy(dtype=float))
        y_tr_dir = np.where(tr["fwd_ret"] > thr, 1, np.where(tr["fwd_ret"] < -thr, -1, 0))
        y_te_dir = np.where(te["fwd_ret"] > thr, 1, np.where(te["fwd_ret"] < -thr, -1, 0))
        X_tr = tr[cols].to_numpy(dtype=float)
        X_te = te[cols].to_numpy(dtype=float)
        clf = lgb.LGBMClassifier(
            n_estimators=90,
            max_depth=3,
            learning_rate=0.05,
            num_leaves=7,
            subsample_for_bin=1000,
            random_state=42,
            verbose=-1,
        )
        clf.fit(X_tr, y_tr_dir + 1)
        p_te = clf.predict_proba(X_te)
        c_te = climatology_probs(y_tr_dir, n_out=len(te_idx))
        bm = multiclass_brier_sum(y_te_dir, p_te)
        bc = multiclass_brier_sum(y_te_dir, c_te)
        fold_bsss.append(1.0 - (bm / bc) if bc > 1e-12 else 0.0)
        oof_p.append(p_te)
        oof_c.append(c_te)
        oof_y.append(y_te_dir)

        if compute_perm_importance:
            for ci, cname in enumerate(cols):
                Xp = X_te.copy()
                rng.shuffle(Xp[:, ci])
                bp = multiclass_brier_sum(y_te_dir, clf.predict_proba(Xp))
                perm_deltas[cname].append(bp - bm)

    ya = np.concatenate(oof_y)
    pa_prob = np.vstack(oof_p)
    ca_prob = np.vstack(oof_c)
    rep = evaluate_oos_predictions(
        y_true_dir=ya,
        probs_model=pa_prob,
        probs_climatology=ca_prob,
        bars_ahead=k,
        fold_bss_values=fold_bsss,
        protocol=proto,
        n_horizons_evaluated=3,
        n_candidates_tried=max(1, count_lineage_candidates(SERVICE_ROOT / "docs" / "candidate_registry.json", "intraday_nsei")),
    )
    pa_dir = np.argmax(pa_prob, axis=1) - 1
    flat_mask = ya == 0
    out: dict[str, Any] = {
        "feature_count": len(cols),
        "n_labeled_total": len(labeled),
        "n_oos": int(rep["n_oos"]),
        "n_folds": len(folds),
        "brier_model_sum": round(float(rep["multiclass_brier_sum"]), 6),
        "brier_climatology_sum": round(float(rep["climatology_brier_sum"]), 6),
        "bss": round(float(rep["bss"]), 6),
        "bss_ci_low": round(float(rep["bss_ci_low"]), 6),
        "bss_ci_high": round(float(rep["bss_ci_high"]), 6),
        "skill_verdict": rep["skill_verdict"],
        "non_flat_accuracy": rep["non_flat"].get("accuracy"),
        "non_flat_n": rep["non_flat"].get("n_non_flat"),
        "non_flat_ci_95": [rep["non_flat"].get("accuracy_ci_low"), rep["non_flat"].get("accuracy_ci_high")],
        "flat_class_recall": round(float(np.mean(pa_dir[flat_mask] == 0)), 4) if flat_mask.any() else None,
        "dir_class_recall": round(float(np.mean(pa_dir[~flat_mask] != 0)), 4) if (~flat_mask).any() else None,
        "predicted_flat_rate": round(float(np.mean(pa_dir == 0)), 4),
    }

    if compute_perm_importance:
        means = {k: round(float(np.mean(v)), 6) for k, v in perm_deltas.items()}
        out["oos_permutation_brier_delta_top10"] = dict(
            sorted(means.items(), key=lambda kv: kv[1], reverse=True)[:10]
        )
        out["tod_permutation_brier_delta"] = {
            k: means.get(k) for k in ("sin_tod", "cos_tod") if k in means
        }
    return out


def main() -> None:
    data_dir = SERVICE_ROOT / "data" / "trained"
    manifests_dir = SERVICE_ROOT / "docs" / "manifests"
    repo_root = SERVICE_ROOT.parents[1]
    f15 = data_dir / "nsei_15m_train_archive.csv"
    f60 = data_dir / "nsei_60m_train_archive.csv"
    m15 = build_dataset_manifest(
        dataset_name="nsei_15m_train_archive",
        file_path=f15,
        source="yahoo_finance_v8_chart_cached",
        symbol="^NSEI",
        interval="15m",
        schema_version="ohlcv-ist-v1",
        repo_root=repo_root,
    )
    m60 = build_dataset_manifest(
        dataset_name="nsei_60m_train_archive",
        file_path=f60,
        source="yahoo_finance_v8_chart_cached",
        symbol="^NSEI",
        interval="60m",
        schema_version="ohlcv-ist-v1",
        repo_root=repo_root,
    )
    write_dataset_manifest(m15, manifests_dir)
    write_dataset_manifest(m60, manifests_dir)
    df_15 = pd.read_csv(f15)
    df_60 = pd.read_csv(f60)

    all_cols = list(SHORT_TERM_FEATURES)
    pat_set = set(CHART_PATTERN_FEATURE_NAMES)
    tod_set = {"sin_tod", "cos_tod"}
    price_tod = [c for c in all_cols if c not in pat_set]
    price_pats = [c for c in all_cols if c not in tod_set]
    price_only = [c for c in all_cols if c not in pat_set and c not in tod_set]

    report: dict[str, Any] = {
        "description": "Phase 5 D9 capacity, drop-column ablation, OOS permutation importance, and alternative target evaluation on cached real ^NSEI bars.",
        "data_sources": {
            "15m": "nsei_15m_train_archive.csv",
            "60m": "nsei_60m_train_archive.csv",
        },
        "horizons": {},
    }

    for h, src_df in (("15m", df_15), ("30m", df_15), ("60m", df_60)):
        print(f"Running ablation for {h}...")
        full = _eval_feature_subset(src_df, h, all_cols, compute_perm_importance=True)
        no_pats = _eval_feature_subset(src_df, h, price_tod)
        no_tod = _eval_feature_subset(src_df, h, price_pats)
        p_only = _eval_feature_subset(src_df, h, price_only)

        spec = SHORT_TERM_SPECS[h]
        fdf = compute_intraday_short_term_features(src_df, annual_periods=float(spec["annual_periods"]))
        alt = evaluate_alternative_targets(fdf, horizon=h, feature_cols=price_only, n_horizons_evaluated=3)

        report["horizons"][h] = {
            "ablation": {
                "full_36": full,
                "drop_22_patterns_price_plus_tod": no_pats,
                "drop_tod_price_plus_patterns": no_tod,
                "price_only_12": p_only,
            },
            "alternative_targets_price_only": {
                k: {
                    "target_name": v.target_name,
                    "n_oos": v.n_oos,
                    "n_folds": v.n_folds,
                    "brier_or_mse_model": v.brier_model,
                    "brier_or_mse_baseline": v.brier_climatology,
                    "bss_or_r2": v.bss,
                    "bss_ci_low": v.bss_ci_low,
                    "bss_ci_high": v.bss_ci_high,
                    "skill_verdict": v.skill_verdict,
                    "extra": v.extra,
                }
                for k, v in alt.items()
            },
        }

    out_path = SERVICE_ROOT / "docs" / "ablation_phase5.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
