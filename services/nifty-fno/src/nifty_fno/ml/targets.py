"""Alternative horizon targets (triple-barrier, tradeable-move, realized-range) with session-aware PIT integrity."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal, Optional

import lightgbm as lgb
import numpy as np
import pandas as pd

from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.ml.evaluation import (
    EvalProtocol,
    climatology_probs,
    evaluate_oos_predictions,
    evaluate_skill_verdict,
    expanding_walk_forward_folds,
    load_eval_protocol,
    moving_block_bootstrap_bss,
    multiclass_brier_sum,
    verify_temporal_order,
)
from nifty_fno.ml.horizons import HORIZON_CONFIGS, compute_session_aware_forward_labels
from nifty_fno.models.time_contracts import IST
from nifty_fno.signals.costs_calculator import compute_fno_charges


def _ensure_ist_series(s: pd.Series) -> pd.Series:
    dt = pd.to_datetime(s)
    if dt.dt.tz is None:
        return dt.dt.tz_localize(IST)
    return dt.dt.tz_convert(IST)


def estimate_option_breakeven_return(
    *,
    as_of_date,
    rules: DatedRuleResolver,
    underlying_price: float,
    option_premium: float,
    abs_delta: float = 0.50,
    lots: int = 1,
    slippage_bps_per_side: float = 2.0,
) -> float:
    """Estimate round-trip underlying return magnitude needed to break even after dated option charges."""
    if underlying_price <= 0 or option_premium <= 0 or abs_delta <= 0:
        return 0.005
    chg = compute_fno_charges(
        as_of_date=as_of_date,
        rules=rules,
        instrument_kind="OPTIDX",
        lots=lots,
        entry_price=option_premium,
        exit_price=option_premium,
        slippage_bps_per_side=slippage_bps_per_side,
    )
    qty = max(1, chg.quantity)
    premium_pts_needed = chg.total_charges_and_slippage_inr / qty
    spot_pts_needed = premium_pts_needed / abs_delta
    return float(spot_pts_needed / underlying_price)


def build_triple_barrier_labels(
    df: pd.DataFrame,
    *,
    bars_ahead: int,
    is_intraday: bool,
    up_barrier_pct: float,
    down_barrier_pct: float,
) -> pd.DataFrame:
    """
    Session-aware triple-barrier labeling matching signal T1/SL geometry.
    Conservative tie-breaker: if both upper and lower barriers are touched in the same bar,
    lower barrier (SL = -1) wins. Intraday rows crossing an IST session boundary are masked to NaN.
    """
    work = df.sort_values("event_time").reset_index(drop=True).copy()
    ev_ist = _ensure_ist_series(work["event_time"])
    sess_dates = ev_ist.dt.date.to_numpy()
    close = work["close"].astype(float).to_numpy()
    high = work["high"].astype(float).to_numpy()
    low = work["low"].astype(float).to_numpy()
    n = len(work)
    k = max(1, int(bars_ahead))

    labels = np.full(n, np.nan)
    barrier_ret = np.full(n, np.nan)
    exit_offset = np.full(n, np.nan)
    target_end = pd.Series(pd.NaT, index=work.index, dtype=ev_ist.dtype)

    for i in range(n - k):
        c0 = close[i]
        if not np.isfinite(c0) or c0 <= 0:
            continue
        if is_intraday and sess_dates[i + k] != sess_dates[i]:
            continue
        up_px = c0 * (1.0 + abs(up_barrier_pct))
        dn_px = c0 * (1.0 - abs(down_barrier_pct))
        hit_label = 0
        hit_ret = (close[i + k] / c0) - 1.0
        hit_off = k
        for step in range(1, k + 1):
            j = i + step
            if is_intraday and sess_dates[j] != sess_dates[i]:
                hit_label = -999
                break
            hit_dn = low[j] <= dn_px
            hit_up = high[j] >= up_px
            if hit_dn:
                hit_label = -1
                hit_ret = -abs(down_barrier_pct)
                hit_off = step
                break
            if hit_up:
                hit_label = 1
                hit_ret = abs(up_barrier_pct)
                hit_off = step
                break
        if hit_label == -999:
            continue
        labels[i] = float(hit_label)
        barrier_ret[i] = float(hit_ret)
        exit_offset[i] = float(hit_off)
        target_end.iloc[i] = ev_ist.iloc[i + int(hit_off)]

    work["tb_label"] = labels
    work["tb_return"] = barrier_ret
    work["tb_exit_offset"] = exit_offset
    work["tb_target_end_time"] = target_end
    return work


def build_tradeable_move_labels(
    df: pd.DataFrame,
    *,
    bars_ahead: int,
    is_intraday: bool,
    breakeven_return_pct: float,
) -> pd.DataFrame:
    """Binary label: 1 when |fwd_ret| strictly exceeds round-trip breakeven threshold, else 0."""
    base = compute_session_aware_forward_labels(df, bars_ahead=bars_ahead, is_intraday=is_intraday)
    fwd = base["target_return"].astype(float)
    valid = fwd.notna()
    base["tradeable_move"] = np.where(valid, (fwd.abs() > abs(breakeven_return_pct)).astype(float), np.nan)
    base["breakeven_return_pct"] = float(abs(breakeven_return_pct))
    return base


def build_realized_range_target(
    df: pd.DataFrame,
    *,
    bars_ahead: int,
    is_intraday: bool,
) -> pd.DataFrame:
    """Session-aware forward realized high-low range ratio `(max_high - min_low) / close`."""
    base = compute_session_aware_forward_labels(df, bars_ahead=bars_ahead, is_intraday=is_intraday)
    base["realized_range_pct"] = base["target_range_pct"].astype(float)
    return base


@dataclass(frozen=True)
class TargetEvalResult:
    target_name: str
    horizon: str
    n_oos: int
    n_folds: int
    brier_model: float
    brier_climatology: float
    bss: float
    bss_ci_low: float
    bss_ci_high: float
    skill_verdict: Literal["VERIFIED_SKILL", "NO_SKILL", "INSUFFICIENT_SAMPLES"]
    extra: dict[str, Any]


def evaluate_alternative_targets(
    feat_df: pd.DataFrame,
    *,
    horizon: str,
    feature_cols: list[str],
    protocol: Optional[EvalProtocol] = None,
    up_barrier_pct: Optional[float] = None,
    down_barrier_pct: Optional[float] = None,
    breakeven_return_pct: Optional[float] = None,
    n_horizons_evaluated: int = 3,
) -> dict[str, TargetEvalResult]:
    """
    Evaluate triple-barrier, tradeable-move, and realized-range targets via the pre-registered
    expanding walk-forward protocol. Never adopts any target unless `VERIFIED_SKILL`.
    """
    proto = protocol or load_eval_protocol()
    spec = HORIZON_CONFIGS[horizon]
    k = spec.bars_ahead
    purge = max(spec.purge_bars, k + 1)
    embargo = max(spec.embargo_bars, 1)

    base = compute_session_aware_forward_labels(feat_df, bars_ahead=k, is_intraday=spec.is_intraday)
    valid_ret = base["target_return"].dropna().abs()
    if len(valid_ret) < 100:
        empty = TargetEvalResult("none", horizon, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, "INSUFFICIENT_SAMPLES", {})
        return {"triple_barrier": empty, "tradeable_move": empty, "realized_range": empty}

    med_move = float(np.quantile(valid_ret.to_numpy(dtype=float), 0.55))
    up_b = up_barrier_pct if up_barrier_pct is not None else max(0.0008, med_move * 1.25)
    dn_b = down_barrier_pct if down_barrier_pct is not None else max(0.0006, med_move * 1.0)
    be_pct = (
        breakeven_return_pct
        if breakeven_return_pct is not None
        else max(0.0010, float(np.quantile(valid_ret.to_numpy(dtype=float), 0.65)))
    )

    results: dict[str, TargetEvalResult] = {}

    # 1. Triple-barrier 3-class target {-1, 0, +1}
    tb_df = (
        build_triple_barrier_labels(
            feat_df, bars_ahead=k, is_intraday=spec.is_intraday, up_barrier_pct=up_b, down_barrier_pct=dn_b
        )
        .dropna(subset=["tb_label", *feature_cols])
        .reset_index(drop=True)
    )
    tb_y_dir = tb_df["tb_label"].astype(int).to_numpy()
    tb_y_idx = tb_y_dir + 1  # {-1,0,1} -> {0,1,2}
    tb_X = tb_df[feature_cols].to_numpy(dtype=float)
    tb_ts = pd.to_datetime(tb_df["event_time"])
    tb_folds, _ = expanding_walk_forward_folds(
        len(tb_df),
        bars_ahead=k,
        n_folds=proto.min_folds,
        purge_gap=purge,
        embargo=embargo,
        val_frac_of_dev_fold=proto.val_frac_of_dev_fold,
        holdout_frac=proto.holdout_frac,
    )
    if len(tb_folds) >= proto.min_folds:
        oof_p: list[np.ndarray] = []
        oof_c: list[np.ndarray] = []
        oof_y: list[np.ndarray] = []
        fold_bsss: list[float] = []
        for f in tb_folds:
            tr_idx = np.concatenate([f.train_idx, f.val_idx])
            te_idx = f.test_idx
            verify_temporal_order(tb_ts.iloc[f.train_idx], tb_ts.iloc[f.val_idx], tb_ts.iloc[te_idx])
            clim_te = climatology_probs(tb_y_dir[tr_idx], n_out=len(te_idx))
            if len(np.unique(tb_y_idx[tr_idx])) < 3:
                probs_te = clim_te.copy()
            else:
                clf = lgb.LGBMClassifier(
                    n_estimators=80,
                    max_depth=3,
                    learning_rate=0.05,
                    num_leaves=7,
                    subsample_for_bin=1000,
                    random_state=42,
                    verbose=-1,
                )
                clf.fit(tb_X[tr_idx], tb_y_idx[tr_idx])
                probs_te = clf.predict_proba(tb_X[te_idx])
            bm = multiclass_brier_sum(tb_y_dir[te_idx], probs_te)
            bc = multiclass_brier_sum(tb_y_dir[te_idx], clim_te)
            fold_bsss.append(1.0 - (bm / bc) if bc > 1e-12 else 0.0)
            oof_p.append(probs_te)
            oof_c.append(clim_te)
            oof_y.append(tb_y_dir[te_idx])
        rep = evaluate_oos_predictions(
            y_true_dir=np.concatenate(oof_y),
            probs_model=np.vstack(oof_p),
            probs_climatology=np.vstack(oof_c),
            bars_ahead=k,
            fold_bss_values=fold_bsss,
            protocol=proto,
            n_horizons_evaluated=n_horizons_evaluated,
            n_candidates_tried=max(1, n_horizons_evaluated * 3),
        )
        results["triple_barrier"] = TargetEvalResult(
            target_name="triple_barrier",
            horizon=horizon,
            n_oos=int(rep["n_oos"]),
            n_folds=len(tb_folds),
            brier_model=round(float(rep["multiclass_brier_sum"]), 6),
            brier_climatology=round(float(rep["climatology_brier_sum"]), 6),
            bss=round(float(rep["bss"]), 6),
            bss_ci_low=round(float(rep["bss_ci_low"]), 6),
            bss_ci_high=round(float(rep["bss_ci_high"]), 6),
            skill_verdict=rep["skill_verdict"],
            extra={
                "up_barrier_pct": round(up_b, 6),
                "down_barrier_pct": round(dn_b, 6),
                "class_counts_down_to_up": np.bincount(tb_y_idx, minlength=3).tolist(),
                "non_flat": rep["non_flat"],
            },
        )
    else:
        results["triple_barrier"] = TargetEvalResult(
            "triple_barrier", horizon, 0, len(tb_folds), 0.0, 0.0, 0.0, 0.0, 0.0, "INSUFFICIENT_SAMPLES", {}
        )

    # 2. Tradeable-move binary target
    tm_df = (
        build_tradeable_move_labels(
            feat_df, bars_ahead=k, is_intraday=spec.is_intraday, breakeven_return_pct=be_pct
        )
        .dropna(subset=["tradeable_move", *feature_cols])
        .reset_index(drop=True)
    )
    tm_y = tm_df["tradeable_move"].astype(int).to_numpy()
    tm_X = tm_df[feature_cols].to_numpy(dtype=float)
    tm_ts = pd.to_datetime(tm_df["event_time"])
    tm_folds, _ = expanding_walk_forward_folds(
        len(tm_df),
        bars_ahead=k,
        n_folds=proto.min_folds,
        purge_gap=purge,
        embargo=embargo,
        val_frac_of_dev_fold=proto.val_frac_of_dev_fold,
        holdout_frac=proto.holdout_frac,
    )
    if len(tm_folds) >= proto.min_folds:
        loss_m_all: list[np.ndarray] = []
        loss_c_all: list[np.ndarray] = []
        fold_bsss2: list[float] = []
        total_oos = 0
        for f in tm_folds:
            tr_idx = np.concatenate([f.train_idx, f.val_idx])
            te_idx = f.test_idx
            verify_temporal_order(tm_ts.iloc[f.train_idx], tm_ts.iloc[f.val_idx], tm_ts.iloc[te_idx])
            p_base = float(np.clip(np.mean(tm_y[tr_idx]), 1e-6, 1.0 - 1e-6))
            if len(np.unique(tm_y[tr_idx])) < 2:
                p_pos = np.full(len(te_idx), p_base, dtype=float)
            else:
                clf2 = lgb.LGBMClassifier(
                    n_estimators=80,
                    max_depth=3,
                    learning_rate=0.05,
                    num_leaves=7,
                    subsample_for_bin=1000,
                    random_state=42,
                    verbose=-1,
                )
                clf2.fit(tm_X[tr_idx], tm_y[tr_idx])
                p_pos = np.clip(clf2.predict_proba(tm_X[te_idx])[:, 1], 1e-6, 1.0 - 1e-6)
            yt = tm_y[te_idx].astype(float)
            lm = (p_pos - yt) ** 2
            lc = (p_base - yt) ** 2
            bm2 = float(np.mean(lm))
            bc2 = float(np.mean(lc))
            fold_bsss2.append(1.0 - (bm2 / bc2) if bc2 > 1e-12 else 0.0)
            loss_m_all.append(lm)
            loss_c_all.append(lc)
            total_oos += len(te_idx)
        alpha_bonf = proto.alpha_family / max(1, n_horizons_evaluated)
        bs2 = moving_block_bootstrap_bss(
            np.concatenate(loss_m_all),
            np.concatenate(loss_c_all),
            bars_ahead=k,
            block_len=max(k, proto.min_block_length),
            alpha=alpha_bonf,
            n_boot=proto.bootstrap_iterations,
            seed=proto.bootstrap_seed,
        )
        verdict2 = evaluate_skill_verdict(
            n_oos=total_oos,
            bss_ci_low=float(bs2["bss_ci_low"]),
            fold_bss_values=fold_bsss2,
            protocol=proto,
        )
        results["tradeable_move"] = TargetEvalResult(
            target_name="tradeable_move",
            horizon=horizon,
            n_oos=total_oos,
            n_folds=len(tm_folds),
            brier_model=round(float(bs2["brier_model_sum"]), 6),
            brier_climatology=round(float(bs2["brier_clim_sum"]), 6),
            bss=round(float(bs2["bss"]), 6),
            bss_ci_low=round(float(bs2["bss_ci_low"]), 6),
            bss_ci_high=round(float(bs2["bss_ci_high"]), 6),
            skill_verdict=verdict2,
            extra={
                "breakeven_return_pct": round(be_pct, 6),
                "positive_rate": round(float(tm_y.mean()), 4),
                "folds_positive_bss": sum(1 for x in fold_bsss2 if x > 0.0),
            },
        )
    else:
        results["tradeable_move"] = TargetEvalResult(
            "tradeable_move", horizon, 0, len(tm_folds), 0.0, 0.0, 0.0, 0.0, 0.0, "INSUFFICIENT_SAMPLES", {}
        )

    # 3. Realized-range regression (OOS R^2 vs train-mean baseline)
    rr_df = (
        build_realized_range_target(feat_df, bars_ahead=k, is_intraday=spec.is_intraday)
        .dropna(subset=["realized_range_pct", *feature_cols])
        .reset_index(drop=True)
    )
    rr_y = rr_df["realized_range_pct"].astype(float).to_numpy()
    rr_X = rr_df[feature_cols].to_numpy(dtype=float)
    rr_ts = pd.to_datetime(rr_df["event_time"])
    rr_folds, _ = expanding_walk_forward_folds(
        len(rr_df),
        bars_ahead=k,
        n_folds=proto.min_folds,
        purge_gap=purge,
        embargo=embargo,
        val_frac_of_dev_fold=proto.val_frac_of_dev_fold,
        holdout_frac=proto.holdout_frac,
    )
    if len(rr_folds) >= proto.min_folds:
        preds_r: list[np.ndarray] = []
        means_r: list[np.ndarray] = []
        ys_r: list[np.ndarray] = []
        for f in rr_folds:
            tr_idx = np.concatenate([f.train_idx, f.val_idx])
            te_idx = f.test_idx
            verify_temporal_order(rr_ts.iloc[f.train_idx], rr_ts.iloc[f.val_idx], rr_ts.iloc[te_idx])
            reg = lgb.LGBMRegressor(
                n_estimators=80, max_depth=3, learning_rate=0.05, num_leaves=7, random_state=42, verbose=-1
            )
            reg.fit(rr_X[tr_idx], rr_y[tr_idx])
            preds_r.append(reg.predict(rr_X[te_idx]))
            means_r.append(np.full(len(te_idx), float(np.mean(rr_y[tr_idx]))))
            ys_r.append(rr_y[te_idx])
        yr = np.concatenate(ys_r)
        pr = np.concatenate(preds_r)
        mr = np.concatenate(means_r)
        mse_m = float(np.mean((yr - pr) ** 2))
        mse_b = float(np.mean((yr - mr) ** 2))
        r2_oos = 1.0 - (mse_m / mse_b) if mse_b > 1e-12 else 0.0
        results["realized_range"] = TargetEvalResult(
            target_name="realized_range",
            horizon=horizon,
            n_oos=int(len(yr)),
            n_folds=len(rr_folds),
            brier_model=round(mse_m, 8),
            brier_climatology=round(mse_b, 8),
            bss=round(r2_oos, 6),
            bss_ci_low=round(r2_oos, 6),
            bss_ci_high=round(r2_oos, 6),
            skill_verdict="NO_SKILL",
            extra={
                "rmse_model": round(math.sqrt(mse_m), 6),
                "rmse_mean_baseline": round(math.sqrt(mse_b), 6),
                "metric": "oos_r2_vs_train_mean",
            },
        )
    else:
        results["realized_range"] = TargetEvalResult(
            "realized_range", horizon, 0, len(rr_folds), 0.0, 0.0, 0.0, 0.0, 0.0, "INSUFFICIENT_SAMPLES", {}
        )

    return results
