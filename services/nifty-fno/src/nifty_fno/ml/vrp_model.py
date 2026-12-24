"""Phase 24 (G4b): VRP forecasting (`log(RV_fwd_k / IV_var_k)`) under Protocol v1.2.1."""

from __future__ import annotations

import math
from typing import Any, Literal, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
import statsmodels.api as sm

from nifty_fno.ml.daily_learners import TrainFoldPreprocessor
from nifty_fno.ml.evaluation import EvalProtocol, expanding_walk_forward_folds, load_eval_protocol, verify_temporal_order
from nifty_fno.ml.evaluation_vol import (
    build_forward_realized_var,
    evaluate_vol_loss_skill,
    garman_klass_bar_variance,
    total_realized_bar_variance,
)

VRP_FEATURE_COLS: tuple[str, ...] = (
    "log_rv_d",
    "log_rv_w",
    "log_rv_m",
    "log_iv_var",
    "iv_term_slope_v3",
    "iv_skew_3pct_monthly_v3",
    "vix_pctile_252d",
    "dte_days",
    "sp500_overnight_ret",
)

HAR_VRP_COLS: tuple[str, ...] = ("log_rv_d", "log_rv_w", "log_rv_m", "log_iv_var")


def causal_rolling_percentile_rank(
    scores: np.ndarray,
    *,
    window: int = 252,
    min_obs: int = 60,
) -> np.ndarray:
    """Strictly causal rolling percentile rank using only finite scores in [max(0, t-window+1), t]."""
    arr = np.asarray(scores, dtype=float)
    n = len(arr)
    w = max(1, int(window))
    m_obs = max(1, int(min_obs))
    out = np.full(n, np.nan, dtype=float)
    for t in range(n):
        val = arr[t]
        if not math.isfinite(val):
            continue
        seg = arr[max(0, t - w + 1) : t + 1]
        finite = seg[np.isfinite(seg)]
        if len(finite) < m_obs:
            continue
        out[t] = float(np.mean(finite <= val))
    return out


def build_vrp_target_and_features(
    df: pd.DataFrame,
    *,
    bars_ahead: int,
    variance_estimator: Literal["garman_klass", "gk_plus_overnight"] = "garman_klass",
) -> pd.DataFrame:
    """Build causal `y_vrp = log(RV_fwd_k / IV_var_k)` and D 23:00-known features."""
    work = df.sort_values("trade_date").reset_index(drop=True).copy()
    bar_var = (
        total_realized_bar_variance(work)
        if variance_estimator == "gk_plus_overnight"
        else garman_klass_bar_variance(work)
    )
    fwd_var = build_forward_realized_var(bar_var, bars_ahead=bars_ahead, is_intraday=False)

    dte = pd.to_numeric(work.get("dte_days", np.nan), errors="coerce")
    iv_wk = pd.to_numeric(work.get("iv_atm_weekly_v3", np.nan), errors="coerce")
    iv_mo = pd.to_numeric(work.get("iv_atm_monthly_v3", np.nan), errors="coerce")
    iv_sel = np.where((dte >= 3.0) & np.isfinite(iv_wk), iv_wk, iv_mo)
    iv_var_k = np.maximum((iv_sel ** 2) * (bars_ahead / 252.0), 1e-10)

    work["fwd_var"] = fwd_var
    work["iv_var_k"] = iv_var_k
    work["y_vrp"] = np.log(np.maximum(fwd_var, 1e-10) / iv_var_k)
    work["log_rv_d"] = np.log(bar_var)
    work["log_rv_w"] = work["log_rv_d"].rolling(5, min_periods=1).mean()
    work["log_rv_m"] = work["log_rv_d"].rolling(22, min_periods=1).mean()
    work["log_iv_var"] = np.log(iv_var_k)
    return work


def _causal_expanding_mean(y: np.ndarray, *, bars_ahead: int, min_obs: int = 20) -> np.ndarray:
    n = len(y)
    k = max(1, int(bars_ahead))
    out = np.zeros(n, dtype=float)
    r_sum = 0.0
    r_cnt = 0
    for t in range(n):
        s = t - k
        if s >= 0 and math.isfinite(y[s]):
            r_sum += float(y[s])
            r_cnt += 1
        if r_cnt >= min_obs:
            out[t] = r_sum / r_cnt
        elif r_cnt > 0:
            out[t] = r_sum / r_cnt
    return out


def evaluate_vrp_series(
    df: pd.DataFrame,
    *,
    horizon_label: str,
    bars_ahead: int,
    protocol: Optional[EvalProtocol] = None,
    n_candidates_tried: int = 6,
    actionable_skill: float = 0.02,
    n_boot_override: Optional[int] = None,
    variance_estimator: Literal["garman_klass", "gk_plus_overnight"] = "garman_klass",
    rolling_rank_window: int = 252,
    rolling_rank_min_obs: int = 60,
    rolling_rank_threshold: float = 2.0 / 3.0,
) -> dict[str, Any]:
    proto = protocol or load_eval_protocol(version="1.2.1")
    work = build_vrp_target_and_features(df, bars_ahead=bars_ahead, variance_estimator=variance_estimator)
    work["const_ratio_pred"] = _causal_expanding_mean(work["y_vrp"].to_numpy(dtype=float), bars_ahead=bars_ahead)
    needed = ["y_vrp", "fwd_var", "iv_var_k", *VRP_FEATURE_COLS]
    sub = work.iloc[25:].dropna(subset=needed).reset_index(drop=True)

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

    oof_y: list[np.ndarray] = []
    oof_const: list[np.ndarray] = []
    oof_har: list[np.ndarray] = []
    oof_ridge: list[np.ndarray] = []
    oof_dates: list[np.ndarray] = []
    oof_fwd_var: list[np.ndarray] = []
    oof_iv_var: list[np.ndarray] = []
    oof_har_rv_var: list[np.ndarray] = []
    oof_cutoffs: list[np.ndarray] = []
    fold_slices: list[slice] = []
    cursor = 0

    for f in folds:
        tr = sub.iloc[f.train_idx]
        va = sub.iloc[f.val_idx]
        te = sub.iloc[f.test_idx]
        verify_temporal_order(tr["trade_date"], va["trade_date"], te["trade_date"])

        y_tr = tr["y_vrp"].to_numpy(dtype=float)
        y_va = va["y_vrp"].to_numpy(dtype=float)
        y_te = te["y_vrp"].to_numpy(dtype=float)
        c_va = va["const_ratio_pred"].to_numpy(dtype=float)
        c_te = te["const_ratio_pred"].to_numpy(dtype=float)

        # HAR ratio on train+val
        trva = pd.concat([tr, va], ignore_index=True)
        X_har_tr = sm.add_constant(trva[list(HAR_VRP_COLS)].to_numpy(dtype=float), has_constant="add")
        X_har_te = sm.add_constant(te[list(HAR_VRP_COLS)].to_numpy(dtype=float), has_constant="add")
        har_ols = sm.OLS(trva["y_vrp"].to_numpy(dtype=float), X_har_tr).fit()
        p_har_te = har_ols.predict(X_har_te)

        # Nested Ridge shrunk toward const_ratio
        prep = TrainFoldPreprocessor(0.01, 0.99).fit(tr[list(VRP_FEATURE_COLS)])
        X_tr_s = prep.transform(tr[list(VRP_FEATURE_COLS)])
        X_va_s = prep.transform(va[list(VRP_FEATURE_COLS)])
        X_te_s = prep.transform(te[list(VRP_FEATURE_COLS)])

        best_mse = float("inf")
        best_p_te = c_te.copy()
        best_p_trva = trva["const_ratio_pred"].to_numpy(dtype=float)
        for a in (0.1, 1.0, 10.0, 100.0):
            reg = Ridge(alpha=a).fit(X_tr_s, y_tr)
            p_va_raw = reg.predict(X_va_s)
            p_te_raw = reg.predict(X_te_s)
            for lam in (0.0, 0.25, 0.5, 0.75):
                p_va = (1.0 - lam) * p_va_raw + lam * c_va
                mse_va = float(np.mean((p_va - y_va) ** 2))
                if mse_va < best_mse:
                    best_mse = mse_va
                    best_p_te = (1.0 - lam) * p_te_raw + lam * c_te
                    X_trva_s = prep.transform(trva[list(VRP_FEATURE_COLS)])
                    best_p_trva = (1.0 - lam) * reg.predict(X_trva_s) + lam * trva["const_ratio_pred"].to_numpy(dtype=float)

        # Train-only top-tercile cutoff for conditional replay
        cutoff_val = float(np.quantile(best_p_trva, 2.0 / 3.0))

        # Auxiliary HAR-RV variance forecast for encompassing regression
        har_var_tr = sm.add_constant(trva[["log_rv_d", "log_rv_w", "log_rv_m"]].to_numpy(dtype=float), has_constant="add")
        har_var_te = sm.add_constant(te[["log_rv_d", "log_rv_w", "log_rv_m"]].to_numpy(dtype=float), has_constant="add")
        y_lv = np.log(np.maximum(trva["fwd_var"].to_numpy(dtype=float), 1e-10))
        hv_ols = sm.OLS(y_lv, har_var_tr).fit()
        smear = math.exp(0.5 * float(np.var(y_lv - hv_ols.predict(har_var_tr), ddof=1)))
        oof_har_rv_var.append(np.exp(np.clip(hv_ols.predict(har_var_te), -20.0, 2.0)) * smear)

        oof_y.append(y_te)
        oof_const.append(c_te)
        oof_har.append(p_har_te)
        oof_ridge.append(best_p_te)
        oof_dates.append(pd.to_datetime(te["trade_date"]).dt.date.to_numpy())
        oof_fwd_var.append(te["fwd_var"].to_numpy(dtype=float))
        oof_iv_var.append(te["iv_var_k"].to_numpy(dtype=float))
        oof_cutoffs.append(np.full(len(te), cutoff_val, dtype=float))
        fold_slices.append(slice(cursor, cursor + len(te)))
        cursor += len(te)

    y_all = np.concatenate(oof_y)
    c_all = np.concatenate(oof_const)
    lb = (y_all - c_all) ** 2

    models_out: dict[str, Any] = {}
    for m_name, p_arr in (("har_ratio", np.concatenate(oof_har)), ("ridge_ratio", np.concatenate(oof_ridge))):
        lm = (y_all - p_arr) ** 2
        f_skills = [1.0 - float(np.mean(lm[sl])) / max(float(np.mean(lb[sl])), 1e-12) for sl in fold_slices]
        ev = evaluate_vol_loss_skill(
            loss_model=lm,
            loss_baseline=lb,
            bars_ahead=bars_ahead,
            fold_skills=f_skills,
            protocol=proto,
            n_candidates_tried=n_candidates_tried,
            actionable_skill=actionable_skill,
            n_boot_override=n_boot_override,
        )
        # Map VolVerdict to VRP verdict labels
        v_map = {
            "VERIFIED_VOL_SKILL": "VERIFIED_VRP_SKILL",
            "NO_VOL_SKILL": "NO_VRP_SKILL",
            "INCONCLUSIVE": "INCONCLUSIVE",
            "INSUFFICIENT_SAMPLES": "INSUFFICIENT_SAMPLES",
        }
        ev["verdict"] = v_map.get(str(ev["verdict"]), str(ev["verdict"]))
        models_out[m_name] = ev

    # Encompassing OLS of fwd_var on [1, har_rv_var, iv_var] with HAC SE
    fv_all = np.concatenate(oof_fwd_var)
    iv_all = np.concatenate(oof_iv_var)
    hv_all = np.concatenate(oof_har_rv_var)
    n_oos = len(fv_all)
    max_lags = min(max(1, n_oos - 3), max(max(0, bars_ahead - 1), int(math.floor(4.0 * ((max(n_oos, 1) / 100.0) ** (2.0 / 9.0))))))
    res_enc = sm.OLS(fv_all, sm.add_constant(np.column_stack([hv_all, iv_all]), has_constant="add")).fit(
        cov_type="HAC", cov_kwds={"maxlags": max_lags}
    )

    ridge_all = np.concatenate(oof_ridge)
    cut_all = np.concatenate(oof_cutoffs)
    dev_all = ridge_all - c_all
    roll_rank = causal_rolling_percentile_rank(
        dev_all,
        window=rolling_rank_window,
        min_obs=rolling_rank_min_obs,
    )
    active_roll = np.isfinite(roll_rank) & (roll_rank >= rolling_rank_threshold)
    valid_roll_n = int(np.sum(np.isfinite(roll_rank)))
    active_rate_roll = float(np.sum(active_roll) / valid_roll_n) if valid_roll_n > 0 else 0.0
    active_rate_static = float(np.mean(ridge_all >= cut_all)) if len(ridge_all) > 0 else 0.0

    oos_df = pd.DataFrame(
        {
            "signal_date": np.concatenate(oof_dates),
            "y_vrp": y_all,
            "const_ratio_pred": c_all,
            "ridge_pred": ridge_all,
            "deviation_from_baseline": dev_all,
            "rolling_rank": roll_rank,
            "active_rolling_rank": active_roll,
            "train_top_tercile_cutoff": cut_all,
        }
    )

    return {
        "horizon": horizon_label,
        "bars_ahead": bars_ahead,
        "variance_estimator": variance_estimator,
        "n_oos": int(n_oos),
        "n_eff": int(max(1, round(n_oos / max(1, bars_ahead)))),
        "static_cutoff_active_rate": round(active_rate_static, 4),
        "rolling_rank_valid_n": valid_roll_n,
        "rolling_rank_active_rate": round(active_rate_roll, 4),
        "models": models_out,
        "encompassing_har_and_iv_hac": {
            "har_coef": round(float(res_enc.params[1]), 6),
            "har_p_value": round(float(res_enc.pvalues[1]), 8),
            "iv_coef": round(float(res_enc.params[2]), 6),
            "iv_p_value": round(float(res_enc.pvalues[2]), 8),
            "r2": round(float(res_enc.rsquared), 6),
        },
        "oos_predictions": oos_df,
    }
