"""Phase 13 (S1): Fair continuous volatility-edge evaluation harness.

Fixes Phase 10 baseline mismatch:
- Same-estimator EWMA(0.94) on Garman-Klass bar variance (reset per IST session for intraday).
- Causal expanding log-ratio re-centring (`ewma_gk_recentred`) using only already-closed windows.
- Causal smearing bias correction `exp(0.5 * var(train_residuals, ddof=1))` before QLIKE.
- Primary loss QLIKE vs primary baseline `ewma_gk_recentred` (Protocol v1.2.0 bootstrap resolution).
- Proper VRP diagnostics: HAC calibration regression, HAR-beyond-VIX encompassing test, GK vs CC VRP.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal, Optional

from arch import arch_model
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
import statsmodels.api as sm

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

VolVerdict = Literal["VERIFIED_VOL_SKILL", "NO_VOL_SKILL", "INSUFFICIENT_SAMPLES"]


def garman_klass_bar_variance(df: pd.DataFrame, *, eps: float = 1e-10) -> np.ndarray:
    """Per-bar Garman-Klass variance (non-negative, clipped below by `eps`)."""
    o = np.maximum(df["open"].to_numpy(dtype=float), 1e-6)
    h = np.maximum(df["high"].to_numpy(dtype=float), 1e-6)
    l = np.maximum(df["low"].to_numpy(dtype=float), 1e-6)
    c = np.maximum(df["close"].to_numpy(dtype=float), 1e-6)
    hl = np.log(np.maximum(h / l, 1.0))
    co = np.log(c / o)
    var = 0.5 * (hl ** 2) - (2.0 * math.log(2.0) - 1.0) * (co ** 2)
    return np.maximum(var, eps)


def qlike_loss(realized_var: np.ndarray, forecast_var: np.ndarray, *, eps: float = 1e-10) -> np.ndarray:
    """QLIKE proper scoring loss for variance forecasts: r/f - log(r/f) - 1 (minimum 0 at r==f)."""
    r = np.maximum(np.asarray(realized_var, dtype=float), eps)
    f = np.maximum(np.asarray(forecast_var, dtype=float), eps)
    ratio = r / f
    return ratio - np.log(ratio) - 1.0


def mse_log_rv(realized_var: np.ndarray, forecast_var: np.ndarray, *, eps: float = 1e-10) -> np.ndarray:
    """Squared error on log realized variance."""
    r = np.maximum(np.asarray(realized_var, dtype=float), eps)
    f = np.maximum(np.asarray(forecast_var, dtype=float), eps)
    return (np.log(r) - np.log(f)) ** 2


def ewma_variance_forecast(returns: np.ndarray, *, decay: float = 0.94, eps: float = 1e-10) -> np.ndarray:
    """Legacy close-to-close RiskMetrics EWMA(0.94) variance forecast (kept for Phase 10 regression tests)."""
    r = np.asarray(returns, dtype=float)
    r = np.where(np.isfinite(r), r, 0.0)
    out = np.empty_like(r)
    init = float(np.var(r[: min(20, len(r))])) if len(r) > 2 else 1e-4
    cur = max(init, eps)
    for t in range(len(r)):
        cur = decay * cur + (1.0 - decay) * (r[t] ** 2)
        out[t] = max(cur, eps)
    return out


def ewma_gk_variance_forecast(
    bar_var: np.ndarray,
    *,
    decay: float = 0.94,
    session_dates: Optional[np.ndarray] = None,
    is_intraday: bool = False,
    eps: float = 1e-10,
) -> np.ndarray:
    """
    Same-estimator RiskMetrics EWMA over Garman-Klass bar variances.
    For intraday series (`is_intraday=True` with `session_dates`), resets strictly at each
    IST session boundary so overnight variance never bleeds into the next session.
    """
    bv = np.maximum(np.asarray(bar_var, dtype=float), eps)
    bv = np.where(np.isfinite(bv), bv, eps)
    out = np.empty_like(bv)
    if len(bv) == 0:
        return out
    cur = float(bv[0])
    out[0] = max(cur, eps)
    for t in range(1, len(bv)):
        if is_intraday and session_dates is not None and session_dates[t] != session_dates[t - 1]:
            cur = float(bv[t])
        else:
            cur = decay * cur + (1.0 - decay) * float(bv[t])
        out[t] = max(cur, eps)
    return out


def causal_recentre_variance_forecast(
    raw_baseline_var: np.ndarray,
    realized_fwd_var: np.ndarray,
    *,
    bars_ahead: int = 1,
    min_obs: int = 20,
    eps: float = 1e-10,
) -> np.ndarray:
    """
    Causally level-re-centre a variance baseline in log space.
    At index `t`, uses ONLY already-realised log ratios `log(realized_fwd_var[s]) - log(raw_baseline_var[s])`
    for `s <= t - bars_ahead` (so the target window `[s+1, s+k]` closed strictly `<= t`).
    """
    base = np.maximum(np.asarray(raw_baseline_var, dtype=float), eps)
    real = np.asarray(realized_fwd_var, dtype=float)
    n = len(base)
    k = max(1, int(bars_ahead))
    out = base.copy()
    running_sum = 0.0
    running_cnt = 0
    for t in range(n):
        s = t - k
        if s >= 0 and math.isfinite(real[s]) and real[s] > 0.0 and math.isfinite(base[s]) and base[s] > 0.0:
            running_sum += math.log(max(real[s], eps)) - math.log(max(base[s], eps))
            running_cnt += 1
        if running_cnt >= min_obs:
            shift = max(-4.0, min(4.0, running_sum / running_cnt))
            out[t] = max(base[t] * math.exp(shift), eps)
    return out


def build_forward_realized_var(
    bar_var: np.ndarray,
    *,
    bars_ahead: int,
    session_dates: Optional[np.ndarray] = None,
    is_intraday: bool = False,
) -> np.ndarray:
    """Sum forward realized variance over `[t+1, t+bars_ahead]`; masks cross-session intraday windows to NaN."""
    n = len(bar_var)
    k = max(1, int(bars_ahead))
    out = np.full(n, np.nan, dtype=float)
    for t in range(n - k):
        if is_intraday and session_dates is not None and session_dates[t + k] != session_dates[t]:
            continue
        out[t] = float(np.sum(bar_var[t + 1 : t + k + 1]))
    return out


def evaluate_vol_loss_skill(
    *,
    loss_model: np.ndarray,
    loss_baseline: np.ndarray,
    bars_ahead: int,
    fold_skills: list[float],
    protocol: EvalProtocol,
    n_candidates_tried: int,
    median_bars_per_session: int = 1,
) -> dict[str, Any]:
    """Protocol v1.2.0 multi-block bootstrap skill test for continuous volatility loss."""
    lm = np.asarray(loss_model, dtype=float)
    lb = np.asarray(loss_baseline, dtype=float)
    n_oos = len(lm)
    n_eff = max(1, int(round(n_oos / max(1, bars_ahead))))
    alpha_bonf = protocol.alpha_family / max(1, int(n_candidates_tried))
    n_boot = compute_required_bootstrap_draws(alpha_bonf, protocol)
    base_b = compute_adaptive_block_length(
        lm - lb,
        bars_ahead=bars_ahead,
        median_bars_per_session=median_bars_per_session,
        min_block_length=protocol.min_block_length,
        cap_frac=protocol.block_len_cap_frac,
        use_acf=protocol.use_acf_block_length,
        use_session_median=protocol.use_session_median_block_length,
    )
    cis: dict[str, dict[str, Any]] = {}
    ci_lows: list[float] = []
    primary_bs: Optional[dict[str, Any]] = None
    for mult in protocol.block_len_multipliers:
        eb = max(1, min(n_oos, int(base_b * mult)))
        rb = moving_block_bootstrap_bss(
            lm,
            lb,
            bars_ahead=bars_ahead,
            block_len=eb,
            alpha=alpha_bonf,
            n_boot=n_boot,
            seed=protocol.bootstrap_seed,
        )
        cis[f"{mult}x"] = {"block_len": rb["block_len"], "ci_low": rb["bss_ci_low"], "ci_high": rb["bss_ci_high"]}
        ci_lows.append(float(rb["bss_ci_low"]))
        if primary_bs is None:
            primary_bs = rb
    assert primary_bs is not None
    pos_folds = sum(1 for v in fold_skills if v > 0.0)
    maj_ok = pos_folds > (len(fold_skills) / 2.0) if fold_skills else False
    if n_oos < protocol.min_pooled_oos_samples or n_eff < protocol.min_effective_oos_samples:
        verdict: VolVerdict = "INSUFFICIENT_SAMPLES"
    elif all(c > 0.0 for c in ci_lows) and maj_ok:
        verdict = "VERIFIED_VOL_SKILL"
    else:
        verdict = "NO_VOL_SKILL"
    return {
        "n_oos": int(n_oos),
        "n_eff": int(n_eff),
        "n_boot_used": int(n_boot),
        "mean_loss_model": round(float(np.mean(lm)), 6),
        "mean_loss_baseline": round(float(np.mean(lb)), 6),
        "skill": round(float(primary_bs["bss"]), 6),
        "block_len": primary_bs["block_len"],
        "block_len_cis": cis,
        "alpha_bonferroni": round(alpha_bonf, 6),
        "folds_positive": pos_folds,
        "folds_evaluated": len(fold_skills),
        "verdict": verdict,
    }


def _fit_arch_var_k(ret_pct: np.ndarray, *, kind: Literal["Garch", "EGARCH"], horizon_k: int, fallback: float) -> float:
    if len(ret_pct) < 30 or float(np.std(ret_pct)) < 1e-6:
        return max(fallback, 1e-10)
    try:
        am = arch_model(ret_pct, mean="Constant", vol=kind, p=1, q=1, rescale=False)
        res = am.fit(disp="off", show_warning=False)
        fc = res.forecast(horizon=horizon_k, reindex=False)
        var_sum_pct2 = float(np.sum(fc.variance.values[-1, :horizon_k]))
        return max(var_sum_pct2 / 10000.0, 1e-10)
    except Exception:
        return max(fallback, 1e-10)


def _compute_vrp_diagnostics(
    *,
    y_gk: np.ndarray,
    y_cc: np.ndarray,
    vix_var: np.ndarray,
    fc_har: np.ndarray,
    bars_ahead: int,
) -> dict[str, Any]:
    """
    Phase 13 VRP diagnostics (replaces uninformative sign-accuracy & R2-vs-zero tests):
    1. Calibration OLS of forward realised GK variance on VIX-implied variance (HAC SE).
    2. Encompassing OLS of forward realised GK variance on [1, VIX_var, HAR_var] (HAC SE).
    3. VRP positivity comparison: Garman-Klass vs close-to-close squared returns (incl. overnight).
    """
    from scipy.stats import t as t_dist

    n = len(y_gk)
    max_lags = max(max(0, int(bars_ahead) - 1), int(math.floor(4.0 * ((max(n, 1) / 100.0) ** (2.0 / 9.0)))))
    max_lags = min(max_lags, max(1, n - 3))

    # 1. Calibration regression: y_gk = a + b * vix_var + u
    X_cal = sm.add_constant(vix_var, has_constant="add")
    res_cal = sm.OLS(y_gk, X_cal).fit(cov_type="HAC", cov_kwds={"maxlags": max_lags})
    slope = float(res_cal.params[1])
    slope_se = float(res_cal.bse[1])
    t_eq1 = (slope - 1.0) / max(slope_se, 1e-18)
    p_eq1 = float(2.0 * (1.0 - t_dist.cdf(abs(t_eq1), df=max(1, n - 2))))

    # 2. Encompassing regression: y_gk = a + b1 * vix_var + b2 * fc_har + u
    X_enc = sm.add_constant(np.column_stack([vix_var, fc_har]), has_constant="add")
    res_enc = sm.OLS(y_gk, X_enc).fit(cov_type="HAC", cov_kwds={"maxlags": max_lags})

    # 3. GK vs CC (including overnight) VRP positivity
    vrp_gk = vix_var - y_gk
    vrp_cc = vix_var - y_cc
    return {
        "disclaimer": "India VIX is a 30-day constant-maturity implied volatility proxy, NOT the traded option's IV. Zero option P&L is claimed.",
        "n_oos": int(n),
        "hac_maxlags": int(max_lags),
        "vix_calibration": {
            "intercept": round(float(res_cal.params[0]), 8),
            "intercept_hac_se": round(float(res_cal.bse[0]), 8),
            "slope": round(slope, 6),
            "slope_hac_se": round(slope_se, 6),
            "slope_eq_1_p_value": round(p_eq1, 8),
            "r2": round(float(res_cal.rsquared), 6),
        },
        "encompassing_har_beyond_vix": {
            "vix_coef": round(float(res_enc.params[1]), 6),
            "vix_hac_se": round(float(res_enc.bse[1]), 6),
            "vix_p_value": round(float(res_enc.pvalues[1]), 8),
            "har_coef": round(float(res_enc.params[2]), 6),
            "har_hac_se": round(float(res_enc.bse[2]), 6),
            "har_p_value": round(float(res_enc.pvalues[2]), 8),
            "r2": round(float(res_enc.rsquared), 6),
        },
        "gk_vs_cc_vrp": {
            "mean_vrp_gk": round(float(np.mean(vrp_gk)), 8),
            "mean_vrp_cc": round(float(np.mean(vrp_cc)), 8),
            "gk_vrp_positive_pct": round(float(np.mean(vrp_gk > 0.0) * 100.0), 2),
            "cc_vrp_positive_pct": round(float(np.mean(vrp_cc > 0.0) * 100.0), 2),
        },
    }


def evaluate_vol_series(
    df: pd.DataFrame,
    *,
    horizon_label: str,
    bars_ahead: int,
    is_intraday: bool,
    extra_feature_cols: list[str],
    vix_col: Optional[str] = None,
    protocol: Optional[EvalProtocol] = None,
    registry_path: Optional[Path] = None,
    lineage: str = "vol_nsei",
    data_manifest_hash: str = "unknown",
    median_bars_per_session: int = 1,
    include_garch: bool = True,
) -> dict[str, Any]:
    """
    Evaluate bias-corrected HAR-RV & Ridge(log-RV) (plus uncorrected diagnostics & optional GARCH/EGARCH)
    against same-estimator `ewma_gk_recentred` (PRIMARY), `ewma_gk_094`, and `persistence`.
    """
    proto = protocol or load_eval_protocol()
    work = df.sort_values("event_time").reset_index(drop=True).copy()
    ev_ist = pd.to_datetime(work["event_time"])
    if ev_ist.dt.tz is None:
        ev_ist = ev_ist.dt.tz_localize(IST)
    else:
        ev_ist = ev_ist.dt.tz_convert(IST)
    sess_dates = ev_ist.dt.date.to_numpy()

    bar_var = garman_klass_bar_variance(work)
    cc_ret = work["close"].astype(float).pct_change(fill_method=None).fillna(0.0).to_numpy()
    cc_sq_var = np.maximum(cc_ret ** 2, 1e-10)
    ewma_gk_1 = ewma_gk_variance_forecast(bar_var, decay=0.94, session_dates=sess_dates, is_intraday=is_intraday)
    fwd_var = build_forward_realized_var(bar_var, bars_ahead=bars_ahead, session_dates=sess_dates, is_intraday=is_intraday)
    fwd_var_cc = build_forward_realized_var(cc_sq_var, bars_ahead=bars_ahead, session_dates=sess_dates, is_intraday=is_intraday)
    ewma_gk_k_raw = ewma_gk_1 * bars_ahead
    ewma_gk_k_rec = causal_recentre_variance_forecast(ewma_gk_k_raw, fwd_var, bars_ahead=bars_ahead, min_obs=20)

    work["bar_var"] = bar_var
    work["log_rv_d"] = np.log(bar_var)
    work["log_rv_w"] = work["log_rv_d"].rolling(5, min_periods=1).mean()
    work["log_rv_m"] = work["log_rv_d"].rolling(22, min_periods=1).mean()
    work["ewma_gk_k"] = ewma_gk_k_raw
    work["ewma_gk_rec_k"] = ewma_gk_k_rec
    work["persist_k"] = bar_var * bars_ahead
    work["fwd_var"] = fwd_var
    work["fwd_var_cc"] = fwd_var_cc
    work["log_fwd_var"] = np.log(np.maximum(fwd_var, 1e-10))

    needed = ["fwd_var", "log_rv_d", "log_rv_w", "log_rv_m", *extra_feature_cols]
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

    candidates = [
        "har_rv",
        "ridge_log_rv",
        "har_rv_uncorrected",
        "ridge_log_rv_uncorrected",
    ] + (["garch_11", "egarch_11"] if include_garch else [])

    if registry_path is not None:
        for c_name in ("har_rv", "ridge_log_rv") + (("garch_11", "egarch_11") if include_garch else ()):
            for loss_name in ("qlike", "mse_log_rv"):
                register_candidate_evaluation(
                    registry_path,
                    lineage=lineage,
                    horizon=horizon_label,
                    feature_set="har_plus_ctx" if "ridge" in c_name else "rv_only",
                    learner_family=c_name,
                    target=f"realized_var_{loss_name}",
                    protocol_version=proto.protocol_version,
                    data_manifest_hash=data_manifest_hash,
                    status="PRIMARY",
                )
        n_cand = max(1, count_lineage_candidates(registry_path, lineage))
    else:
        n_cand = max(1, 4 * 2)

    har_cols = ["log_rv_d", "log_rv_w", "log_rv_m"]
    ridge_cols = har_cols + [c for c in extra_feature_cols if c in sub.columns]

    oof_y: list[np.ndarray] = []
    oof_y_cc: list[np.ndarray] = []
    oof_ew_raw: list[np.ndarray] = []
    oof_ew_rec: list[np.ndarray] = []
    oof_pers: list[np.ndarray] = []
    oof_preds: dict[str, list[np.ndarray]] = {c: [] for c in candidates}
    oof_vix_var: list[np.ndarray] = []
    har_smear_list: list[float] = []
    ridge_smear_list: list[float] = []
    fold_slices: list[slice] = []
    cursor = 0

    for f in folds:
        tr = sub.iloc[f.train_idx]
        va = sub.iloc[f.val_idx]
        te = sub.iloc[f.test_idx]
        verify_temporal_order(tr["event_time"], va["event_time"], te["event_time"])

        y_te = te["fwd_var"].to_numpy(dtype=float)
        y_cc_te = np.maximum(te["fwd_var_cc"].to_numpy(dtype=float), 1e-10)
        ew_raw_te = np.maximum(te["ewma_gk_k"].to_numpy(dtype=float), 1e-10)
        ew_rec_te = np.maximum(te["ewma_gk_rec_k"].to_numpy(dtype=float), 1e-10)
        pe_te = np.maximum(te["persist_k"].to_numpy(dtype=float), 1e-10)
        oof_y.append(y_te)
        oof_y_cc.append(y_cc_te)
        oof_ew_raw.append(ew_raw_te)
        oof_ew_rec.append(ew_rec_te)
        oof_pers.append(pe_te)
        if vix_col and vix_col in te.columns:
            v_arr = te[vix_col].to_numpy(dtype=float)
            oof_vix_var.append(np.maximum(((v_arr / 100.0) ** 2) * (bars_ahead / 252.0), 1e-10))

        # 1. HAR-RV on log realized variance + causal train+val smearing correction
        trva = pd.concat([tr, va], ignore_index=True)
        y_trva_log = trva["log_fwd_var"].to_numpy(dtype=float)
        X_har_tr = sm.add_constant(trva[har_cols].to_numpy(dtype=float), has_constant="add")
        X_har_te = sm.add_constant(te[har_cols].to_numpy(dtype=float), has_constant="add")
        ols = sm.OLS(y_trva_log, X_har_tr).fit()
        resid_har = y_trva_log - ols.predict(X_har_tr)
        smear_har = math.exp(0.5 * float(np.var(resid_har, ddof=1)))
        har_smear_list.append(smear_har)
        p_har_raw = np.exp(np.clip(ols.predict(X_har_te), -20.0, 2.0))
        oof_preds["har_rv_uncorrected"].append(p_har_raw)
        oof_preds["har_rv"].append(p_har_raw * smear_har)

        # 2. Nested Ridge on log(RV) with ToD/VIX features + causal smearing correction
        X_r_tr = tr[ridge_cols].to_numpy(dtype=float)
        X_r_va = va[ridge_cols].to_numpy(dtype=float)
        X_r_te = te[ridge_cols].to_numpy(dtype=float)
        mu = np.mean(X_r_tr, axis=0)
        sd = np.std(X_r_tr, axis=0)
        sd = np.where(sd > 1e-8, sd, 1.0)
        X_r_tr_s, X_r_va_s, X_r_te_s = (X_r_tr - mu) / sd, (X_r_va - mu) / sd, (X_r_te - mu) / sd
        best_reg = None
        best_mse = float("inf")
        best_log_te = np.log(ew_rec_te)
        y_tr_log = tr["log_fwd_var"].to_numpy(dtype=float)
        y_va_log = va["log_fwd_var"].to_numpy(dtype=float)
        for a in (0.1, 1.0, 10.0, 100.0):
            reg = Ridge(alpha=a).fit(X_r_tr_s, y_tr_log)
            m_va = float(np.mean((reg.predict(X_r_va_s) - y_va_log) ** 2))
            if m_va < best_mse:
                best_mse = m_va
                best_reg = reg
                best_log_te = reg.predict(X_r_te_s)
        assert best_reg is not None
        resid_r = y_tr_log - best_reg.predict(X_r_tr_s)
        smear_r = math.exp(0.5 * float(np.var(resid_r, ddof=1)))
        ridge_smear_list.append(smear_r)
        p_r_raw = np.exp(np.clip(best_log_te, -20.0, 2.0))
        oof_preds["ridge_log_rv_uncorrected"].append(p_r_raw)
        oof_preds["ridge_log_rv"].append(p_r_raw * smear_r)

        # 3. GARCH(1,1) and EGARCH(1,1) per fold
        if include_garch:
            ret_trva_pct = trva["close"].astype(float).pct_change(fill_method=None).dropna().to_numpy() * 100.0
            fb_var = float(np.median(trva["fwd_var"].to_numpy(dtype=float)))
            g_var = _fit_arch_var_k(ret_trva_pct, kind="Garch", horizon_k=bars_ahead, fallback=fb_var)
            eg_var = _fit_arch_var_k(ret_trva_pct, kind="EGARCH", horizon_k=bars_ahead, fallback=fb_var)
            oof_preds["garch_11"].append(np.full(len(te), g_var, dtype=float))
            oof_preds["egarch_11"].append(np.full(len(te), eg_var, dtype=float))

        fold_slices.append(slice(cursor, cursor + len(te)))
        cursor += len(te)

    y_all = np.concatenate(oof_y)
    y_cc_all = np.concatenate(oof_y_cc)
    ew_raw_all = np.concatenate(oof_ew_raw)
    ew_rec_all = np.concatenate(oof_ew_rec)
    pe_all = np.concatenate(oof_pers)

    baselines_map = (
        ("ewma_gk_recentred", ew_rec_all),
        ("ewma_gk_094", ew_raw_all),
        ("persistence", pe_all),
    )

    out_models: dict[str, Any] = {}
    for c_name in candidates:
        p_all = np.concatenate(oof_preds[c_name])
        res_c: dict[str, Any] = {}
        for loss_name, loss_fn in (("qlike", qlike_loss), ("mse_log_rv", mse_log_rv)):
            lm = loss_fn(y_all, p_all)
            for b_name, b_vec in baselines_map:
                lb = loss_fn(y_all, b_vec)
                f_skills = [1.0 - float(np.mean(lm[sl])) / max(float(np.mean(lb[sl])), 1e-12) for sl in fold_slices]
                res_c[f"{loss_name}_vs_{b_name}"] = evaluate_vol_loss_skill(
                    loss_model=lm,
                    loss_baseline=lb,
                    bars_ahead=bars_ahead,
                    fold_skills=f_skills,
                    protocol=proto,
                    n_candidates_tried=n_cand,
                    median_bars_per_session=median_bars_per_session,
                )
        out_models[c_name] = res_c

    vrp_diag: Optional[dict[str, Any]] = None
    if vix_col and oof_vix_var:
        vrp_diag = _compute_vrp_diagnostics(
            y_gk=y_all,
            y_cc=y_cc_all,
            vix_var=np.concatenate(oof_vix_var),
            fc_har=np.concatenate(oof_preds["har_rv"]),
            bars_ahead=bars_ahead,
        )

    raw_log_bias = float(np.mean(np.log(np.maximum(ew_raw_all, 1e-10)) - np.log(np.maximum(y_all, 1e-10))))
    rec_log_bias = float(np.mean(np.log(np.maximum(ew_rec_all, 1e-10)) - np.log(np.maximum(y_all, 1e-10))))

    return {
        "horizon": horizon_label,
        "bars_ahead": bars_ahead,
        "is_intraday": is_intraday,
        "n_oos": int(len(y_all)),
        "n_eff": int(max(1, round(len(y_all) / max(1, bars_ahead)))),
        "n_candidates_tried": n_cand,
        "baseline_diagnostics": {
            "ewma_gk_raw_log_bias": round(raw_log_bias, 6),
            "ewma_gk_recentred_log_bias": round(rec_log_bias, 6),
        },
        "smearing_factors": {
            "har_rv_mean": round(float(np.mean(har_smear_list)), 6),
            "ridge_log_rv_mean": round(float(np.mean(ridge_smear_list)), 6),
        },
        "models": out_models,
        "vrp_diagnostics": vrp_diag,
        # Preserved disclaimer field for backward compatibility with Phase 10 test
        "vrp_proxy_test": vrp_diag,
    }
