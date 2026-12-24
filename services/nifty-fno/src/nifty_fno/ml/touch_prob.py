"""Phase 32: Strictly causal touch-probability model P(high >= ref+x) and P(low <= ref-x).

Evaluates L2 logistic regression against a volatility-scaled historical empirical baseline
on expanding walk-forward folds with session-bounded intraday forward windows (zero overnight bleed).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from nifty_fno.ml.evaluation import (
    EvalProtocol,
    compute_adaptive_block_length,
    compute_required_bootstrap_draws,
    expanding_walk_forward_folds,
    load_eval_protocol,
    moving_block_bootstrap_bss,
    verify_temporal_order,
)
from nifty_fno.ml.registry import count_lineage_candidates, register_candidate_evaluation
from nifty_fno.models.time_contracts import IST

TOUCH_FEATURES_BASE: tuple[str, ...] = ("sigma_ratio_5_20", "abs_ret_1", "range_pct", "body_pct", "ret_1")
TOUCH_FEATURES_INTRADAY: tuple[str, ...] = (*TOUCH_FEATURES_BASE, "sin_tod", "cos_tod")


def _to_ist_series(ts: pd.Series) -> pd.Series:
    dt = pd.to_datetime(ts)
    return dt.dt.tz_localize(IST) if dt.dt.tz is None else dt.dt.tz_convert(IST)


def _compute_ece_10bin(y_true: np.ndarray, p_pred: np.ndarray) -> tuple[float, list[dict[str, float]]]:
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(p_pred, dtype=float), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0, []
    edges = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    bins: list[dict[str, float]] = []
    for i in range(10):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p < hi if i < 9 else p <= hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        conf = float(np.mean(p[mask]))
        acc = float(np.mean(y[mask]))
        ece += (cnt / n) * abs(acc - conf)
        bins.append(
            {
                "bin_low": round(float(lo), 2),
                "bin_high": round(float(hi), 2),
                "count": cnt,
                "mean_pred": round(conf, 4),
                "empirical_rate": round(acc, 4),
            }
        )
    return round(float(ece), 6), bins


def build_touch_dataset(
    df: pd.DataFrame,
    *,
    bars_ahead: int = 1,
    is_intraday: bool = True,
    vol_window: int = 20,
    min_vol_obs: int = 10,
    sigma_mult: float = 1.0,
) -> pd.DataFrame:
    """Build strictly causal features and session-bounded forward touch targets."""
    ts_col = "event_time" if "event_time" in df.columns else "trade_date"
    work = df.sort_values(ts_col).reset_index(drop=True).copy()
    ev_ist = _to_ist_series(work[ts_col])
    sess_dates = ev_ist.dt.date.to_numpy()

    o = pd.to_numeric(work["open"], errors="coerce").to_numpy(dtype=float)
    h = pd.to_numeric(work["high"], errors="coerce").to_numpy(dtype=float)
    l = pd.to_numeric(work["low"], errors="coerce").to_numpy(dtype=float)
    c = pd.to_numeric(work["close"], errors="coerce").to_numpy(dtype=float)

    log_ret = np.full(len(c), np.nan, dtype=float)
    if len(c) > 1:
        raw_r = np.log(np.maximum(c[1:], 1e-6) / np.maximum(c[:-1], 1e-6))
        if is_intraday:
            same = sess_dates[1:] == sess_dates[:-1]
            intra_r = np.log(np.maximum(c[1:], 1e-6) / np.maximum(o[1:], 1e-6))
            log_ret[1:] = np.where(same, raw_r, intra_r)
        else:
            log_ret[1:] = raw_r

    ret_s = pd.Series(log_ret)
    sig_20 = ret_s.rolling(max(2, vol_window), min_periods=max(2, min_vol_obs)).std(ddof=1).to_numpy(dtype=float)
    sig_5 = ret_s.rolling(5, min_periods=2).std(ddof=1).to_numpy(dtype=float)
    k = max(1, int(bars_ahead))
    sigma_h = sig_20 * math.sqrt(k)
    barrier_x_pct = sigma_mult * sigma_h

    work["event_time_ist"] = ev_ist
    work["ret_1"] = log_ret
    work["abs_ret_1"] = np.abs(log_ret)
    work["range_pct"] = (h - l) / np.maximum(c, 1e-6)
    work["body_pct"] = (c - o) / np.maximum(o, 1e-6)
    work["sigma_h_pct"] = sigma_h
    work["barrier_x_pct"] = barrier_x_pct
    work["sigma_ratio_5_20"] = np.where(
        np.isfinite(sig_20) & (sig_20 > 1e-10),
        np.clip(sig_5 / np.maximum(sig_20, 1e-10), 0.1, 10.0),
        np.nan,
    )
    if is_intraday:
        mins = ev_ist.dt.hour * 60 + ev_ist.dt.minute - (9 * 60 + 15)
        ang = 2.0 * np.pi * np.clip(mins / 375.0, 0.0, 1.0)
        work["sin_tod"] = np.sin(ang)
        work["cos_tod"] = np.cos(ang)

    n = len(work)
    touch_up = np.full(n, np.nan, dtype=float)
    touch_down = np.full(n, np.nan, dtype=float)
    for t in range(n - k):
        if not np.isfinite(barrier_x_pct[t]) or barrier_x_pct[t] <= 0.0:
            continue
        if is_intraday and sess_dates[t + k] != sess_dates[t]:
            continue
        hi_fwd = float(np.max(h[t + 1 : t + k + 1]))
        lo_fwd = float(np.min(l[t + 1 : t + k + 1]))
        up_lvl = c[t] * (1.0 + barrier_x_pct[t])
        dn_lvl = c[t] * (1.0 - barrier_x_pct[t])
        touch_up[t] = 1.0 if hi_fwd >= up_lvl else 0.0
        touch_down[t] = 1.0 if lo_fwd <= dn_lvl else 0.0

    work["touch_up"] = touch_up
    work["touch_down"] = touch_down
    return work


def _vol_scaled_baseline_predict(
    y_train: np.ndarray,
    sigma_train: np.ndarray,
    sigma_target: np.ndarray,
) -> np.ndarray:
    """Volatility-scaled historical baseline: empirical touch rate bucketed by train volatility ratio."""
    base_rate = float(np.clip(np.mean(y_train), 0.02, 0.98))
    med_sig = float(np.nanmedian(sigma_train)) if np.any(np.isfinite(sigma_train)) else 0.0
    if med_sig <= 1e-10:
        return np.full(len(sigma_target), base_rate, dtype=float)
    # Two-regime causal empirical rate (low/high relative to train median vol)
    lo_mask = np.isfinite(sigma_train) & (sigma_train <= med_sig)
    hi_mask = np.isfinite(sigma_train) & (sigma_train > med_sig)
    rate_lo = float(np.clip(np.mean(y_train[lo_mask]), 0.02, 0.98)) if np.sum(lo_mask) >= 15 else base_rate
    rate_hi = float(np.clip(np.mean(y_train[hi_mask]), 0.02, 0.98)) if np.sum(hi_mask) >= 15 else base_rate
    return np.where(np.isfinite(sigma_target) & (sigma_target > med_sig), rate_hi, rate_lo)


def _eval_single_side(
    sub: pd.DataFrame,
    target_col: str,
    feat_cols: list[str],
    folds: list[Any],
    *,
    bars_ahead: int,
    protocol: EvalProtocol,
    n_candidates_tried: int,
    actionable_bss: float,
    median_bars_per_session: int,
) -> dict[str, Any]:
    oof_y: list[np.ndarray] = []
    oof_p_mod: list[np.ndarray] = []
    oof_p_base: list[np.ndarray] = []

    for f in folds:
        tr = sub.iloc[f.train_idx]
        va = sub.iloc[f.val_idx]
        te = sub.iloc[f.test_idx]
        verify_temporal_order(tr["event_time_ist"], va["event_time_ist"], te["event_time_ist"])

        y_tr = tr[target_col].to_numpy(dtype=int)
        y_va = va[target_col].to_numpy(dtype=int)
        y_te = te[target_col].to_numpy(dtype=int)
        if len(np.unique(y_tr)) < 2:
            rate = float(np.clip(np.mean(y_tr), 0.02, 0.98))
            oof_y.append(y_te)
            oof_p_mod.append(np.full(len(y_te), rate))
            oof_p_base.append(np.full(len(y_te), rate))
            continue

        scaler = StandardScaler().fit(tr[feat_cols].to_numpy(dtype=float))
        X_tr = np.clip(scaler.transform(tr[feat_cols].to_numpy(dtype=float)), -5.0, 5.0)
        X_va = np.clip(scaler.transform(va[feat_cols].to_numpy(dtype=float)), -5.0, 5.0)
        X_te = np.clip(scaler.transform(te[feat_cols].to_numpy(dtype=float)), -5.0, 5.0)

        best_brier = float("inf")
        best_c = 0.2
        for c_val in (0.05, 0.2, 1.0):
            clf = LogisticRegression(C=c_val, max_iter=500).fit(X_tr, y_tr)
            p_va = clf.predict_proba(X_va)[:, 1]
            br = float(np.mean((p_va - y_va) ** 2))
            if br < best_brier:
                best_brier = br
                best_c = c_val

        # Refit chosen C on train+val
        trva = pd.concat([tr, va], ignore_index=True)
        sc_tv = StandardScaler().fit(trva[feat_cols].to_numpy(dtype=float))
        X_tv = np.clip(sc_tv.transform(trva[feat_cols].to_numpy(dtype=float)), -5.0, 5.0)
        X_te_tv = np.clip(sc_tv.transform(te[feat_cols].to_numpy(dtype=float)), -5.0, 5.0)
        y_tv = trva[target_col].to_numpy(dtype=int)
        clf_final = LogisticRegression(C=best_c, max_iter=500).fit(X_tv, y_tv)
        p_te = clf_final.predict_proba(X_te_tv)[:, 1]
        p_base = _vol_scaled_baseline_predict(
            y_tv.astype(float),
            trva["sigma_h_pct"].to_numpy(dtype=float),
            te["sigma_h_pct"].to_numpy(dtype=float),
        )
        oof_y.append(y_te)
        oof_p_mod.append(p_te)
        oof_p_base.append(p_base)

    y_all = np.concatenate(oof_y).astype(float)
    pm = np.concatenate(oof_p_mod)
    pb = np.concatenate(oof_p_base)
    lm = (y_all - pm) ** 2
    lb = (y_all - pb) ** 2

    n_oos = len(y_all)
    n_eff = max(1, int(round(n_oos / max(1, bars_ahead))))
    alpha_bonf = protocol.alpha_family / max(1, int(n_candidates_tried))
    n_boot = min(10_000, compute_required_bootstrap_draws(alpha_bonf, protocol))
    block_len = compute_adaptive_block_length(
        lm - lb,
        bars_ahead=bars_ahead,
        median_bars_per_session=median_bars_per_session,
        min_block_length=protocol.min_block_length,
        cap_frac=protocol.block_len_cap_frac,
        use_acf=protocol.use_acf_block_length,
        use_session_median=protocol.use_session_median_block_length,
    )
    bs = moving_block_bootstrap_bss(
        lm,
        lb,
        bars_ahead=bars_ahead,
        block_len=block_len,
        alpha=alpha_bonf,
        n_boot=n_boot,
        seed=protocol.bootstrap_seed,
    )
    ece_mod, bins_mod = _compute_ece_10bin(y_all, pm)
    ece_base, _ = _compute_ece_10bin(y_all, pb)

    if n_oos < protocol.min_pooled_oos_samples or n_eff < protocol.min_effective_oos_samples:
        verdict = "INSUFFICIENT_SAMPLES"
    elif bs["bss_ci_low"] > 0.0:
        verdict = "VERIFIED_TOUCH_SKILL"
    elif bs["bss_ci_high"] < actionable_bss:
        verdict = "NO_TOUCH_SKILL"
    else:
        verdict = "INCONCLUSIVE"

    return {
        "n_oos": int(n_oos),
        "n_eff": int(n_eff),
        "base_rate": round(float(np.mean(y_all)), 4),
        "brier_model": round(float(np.mean(lm)), 6),
        "brier_baseline": round(float(np.mean(lb)), 6),
        "bss_vs_vol_baseline": round(float(bs["bss"]), 6),
        "bss_ci_low": bs["bss_ci_low"],
        "bss_ci_high": bs["bss_ci_high"],
        "alpha_bonferroni": round(alpha_bonf, 6),
        "block_len": bs["block_len"],
        "ece_model": ece_mod,
        "ece_baseline": ece_base,
        "reliability_bins": bins_mod,
        "verdict": verdict,
    }


def evaluate_touch_horizon(
    df: pd.DataFrame,
    *,
    horizon_label: str,
    bars_ahead: int,
    is_intraday: bool,
    vol_window: int = 20,
    min_vol_obs: int = 10,
    sigma_mult: float = 1.0,
    protocol: Optional[EvalProtocol] = None,
    registry_path: Optional[Path] = None,
    lineage: str = "touch_prob_nsei",
    data_manifest_hash: str = "unknown",
    actionable_bss: float = 0.02,
) -> dict[str, Any]:
    """Evaluate upside & downside touch probability models for one horizon."""
    proto = protocol or load_eval_protocol(version="1.2.1")
    ds = build_touch_dataset(
        df,
        bars_ahead=bars_ahead,
        is_intraday=is_intraday,
        vol_window=vol_window,
        min_vol_obs=min_vol_obs,
        sigma_mult=sigma_mult,
    )
    feat_cols = list(TOUCH_FEATURES_INTRADAY if is_intraday else TOUCH_FEATURES_BASE)
    sub = ds.dropna(subset=[*feat_cols, "touch_up", "touch_down", "sigma_h_pct"]).reset_index(drop=True)
    med_bars = (
        int(max(1, round(float(sub["event_time_ist"].dt.date.value_counts().median()))))
        if is_intraday and not sub.empty
        else 1
    )
    purge = max(bars_ahead + proto.min_purge_offset, 2)
    folds, _ = expanding_walk_forward_folds(
        len(sub),
        bars_ahead=bars_ahead,
        n_folds=proto.min_folds,
        purge_gap=purge,
        embargo=proto.min_embargo_bars,
        val_frac_of_dev_fold=proto.val_frac_of_dev_fold,
        holdout_frac=proto.holdout_frac,
        min_train_rows=30,
        min_val_rows=15,
        min_test_rows=10,
    )
    if registry_path is not None:
        for side in ("touch_up", "touch_down"):
            register_candidate_evaluation(
                registry_path,
                lineage=lineage,
                horizon=horizon_label,
                feature_set="touch_causal_vol",
                learner_family="logreg_touch_l2",
                target=side,
                protocol_version=proto.protocol_version,
                data_manifest_hash=data_manifest_hash,
                status="PRIMARY",
            )
        n_cand = max(1, count_lineage_candidates(registry_path, lineage))
    else:
        n_cand = 8

    up_res = _eval_single_side(
        sub,
        "touch_up",
        feat_cols,
        folds,
        bars_ahead=bars_ahead,
        protocol=proto,
        n_candidates_tried=n_cand,
        actionable_bss=actionable_bss,
        median_bars_per_session=med_bars,
    )
    dn_res = _eval_single_side(
        sub,
        "touch_down",
        feat_cols,
        folds,
        bars_ahead=bars_ahead,
        protocol=proto,
        n_candidates_tried=n_cand,
        actionable_bss=actionable_bss,
        median_bars_per_session=med_bars,
    )
    return {
        "horizon": horizon_label,
        "bars_ahead": bars_ahead,
        "is_intraday": is_intraday,
        "sigma_mult": sigma_mult,
        "n_candidates_tried": n_cand,
        "up": up_res,
        "down": dn_res,
    }


def predict_latest_touch_probs(
    df: pd.DataFrame,
    *,
    bars_ahead: int = 1,
    is_intraday: bool = True,
    vol_window: int = 20,
    min_vol_obs: int = 10,
    sigma_mult: float = 1.0,
) -> dict[str, Optional[float]]:
    """Compute strictly causal latest-row touch probabilities and barrier distance in points."""
    if df is None or len(df) < max(vol_window + bars_ahead + 20, 40):
        return {"touch_up_prob": None, "touch_down_prob": None, "barrier_pts": None}
    ds = build_touch_dataset(
        df,
        bars_ahead=bars_ahead,
        is_intraday=is_intraday,
        vol_window=vol_window,
        min_vol_obs=min_vol_obs,
        sigma_mult=sigma_mult,
    )
    feat_cols = list(TOUCH_FEATURES_INTRADAY if is_intraday else TOUCH_FEATURES_BASE)
    last_row = ds.iloc[-1]
    bx = last_row.get("barrier_x_pct")
    close_last = last_row.get("close")
    if not (isinstance(bx, (int, float)) and np.isfinite(bx) and bx > 0 and isinstance(close_last, (int, float))):
        return {"touch_up_prob": None, "touch_down_prob": None, "barrier_pts": None}
    barrier_pts = round(float(close_last) * float(bx), 2)

    train_df = ds.iloc[:-bars_ahead].dropna(subset=[*feat_cols, "touch_up", "touch_down"]).copy()
    if len(train_df) < 30 or any(not np.isfinite(last_row.get(c, np.nan)) for c in feat_cols):
        return {"touch_up_prob": None, "touch_down_prob": None, "barrier_pts": barrier_pts}

    scaler = StandardScaler().fit(train_df[feat_cols].to_numpy(dtype=float))
    X_tr = np.clip(scaler.transform(train_df[feat_cols].to_numpy(dtype=float)), -5.0, 5.0)
    X_last = np.clip(scaler.transform(np.array([[float(last_row[c]) for c in feat_cols]])), -5.0, 5.0)

    probs: dict[str, Optional[float]] = {"barrier_pts": barrier_pts}
    for key, col in (("touch_up_prob", "touch_up"), ("touch_down_prob", "touch_down")):
        y = train_df[col].to_numpy(dtype=int)
        if len(np.unique(y)) < 2:
            probs[key] = round(float(np.clip(np.mean(y), 0.02, 0.98)), 4)
        else:
            clf = LogisticRegression(C=0.2, max_iter=500).fit(X_tr, y)
            probs[key] = round(float(clf.predict_proba(X_last)[0, 1]), 4)
    return probs
