"""Phase 10 (R8): Continuous volatility-edge evaluation harness (QLIKE, MSE log-RV, EWMA(0.94), persistence, VRP proxy)."""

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
    """Causal RiskMetrics EWMA(0.94) one-step-ahead variance forecast array (aligned at index t using <= t)."""
    r = np.asarray(returns, dtype=float)
    r = np.where(np.isfinite(r), r, 0.0)
    out = np.empty_like(r)
    init = float(np.var(r[: min(20, len(r))])) if len(r) > 2 else 1e-4
    cur = max(init, eps)
    for t in range(len(r)):
        cur = decay * cur + (1.0 - decay) * (r[t] ** 2)
        out[t] = max(cur, eps)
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
    """Protocol v1.1.0 multi-block bootstrap skill test for continuous volatility loss."""
    lm = np.asarray(loss_model, dtype=float)
    lb = np.asarray(loss_baseline, dtype=float)
    n_oos = len(lm)
    n_eff = max(1, int(round(n_oos / max(1, bars_ahead))))
    alpha_bonf = protocol.alpha_family / max(1, int(n_candidates_tried))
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
            n_boot=protocol.bootstrap_iterations,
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
    """Evaluate HAR-RV, optional GARCH/EGARCH, and regularized Ridge(log-RV) vs EWMA(0.94) & persistence."""
    proto = protocol or load_eval_protocol(version="1.1.0")
    work = df.sort_values("event_time").reset_index(drop=True).copy()
    ev_ist = pd.to_datetime(work["event_time"])
    if ev_ist.dt.tz is None:
        ev_ist = ev_ist.dt.tz_localize(IST)
    else:
        ev_ist = ev_ist.dt.tz_convert(IST)
    sess_dates = ev_ist.dt.date.to_numpy()

    bar_var = garman_klass_bar_variance(work)
    ret = work["close"].astype(float).pct_change(fill_method=None).fillna(0.0).to_numpy()
    ewma_1 = ewma_variance_forecast(ret, decay=0.94)
    fwd_var = build_forward_realized_var(bar_var, bars_ahead=bars_ahead, session_dates=sess_dates, is_intraday=is_intraday)

    work["bar_var"] = bar_var
    work["log_rv_d"] = np.log(bar_var)
    work["log_rv_w"] = work["log_rv_d"].rolling(5, min_periods=1).mean()
    work["log_rv_m"] = work["log_rv_d"].rolling(22, min_periods=1).mean()
    work["ewma_k"] = ewma_1 * bars_ahead
    work["persist_k"] = bar_var * bars_ahead
    work["fwd_var"] = fwd_var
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

    candidates = ["har_rv", "ridge_log_rv"] + (["garch_11", "egarch_11"] if include_garch else [])
    if registry_path is not None:
        for c_name in candidates:
            for loss_name in ("qlike", "mse_log_rv"):
                register_candidate_evaluation(
                    registry_path,
                    lineage=lineage,
                    horizon=horizon_label,
                    feature_set="har_plus_ctx" if c_name == "ridge_log_rv" else "rv_only",
                    learner_family=c_name,
                    target=f"realized_var_{loss_name}",
                    protocol_version=proto.protocol_version,
                    data_manifest_hash=data_manifest_hash,
                    status="PRIMARY",
                )
        n_cand = max(1, count_lineage_candidates(registry_path, lineage))
    else:
        n_cand = max(1, len(candidates) * 2)

    har_cols = ["log_rv_d", "log_rv_w", "log_rv_m"]
    ridge_cols = har_cols + [c for c in extra_feature_cols if c in sub.columns]

    oof_y: list[np.ndarray] = []
    oof_ewma: list[np.ndarray] = []
    oof_pers: list[np.ndarray] = []
    oof_preds: dict[str, list[np.ndarray]] = {c: [] for c in candidates}
    oof_vix_var: list[np.ndarray] = []
    fold_slices: list[slice] = []
    cursor = 0

    for f in folds:
        tr = sub.iloc[f.train_idx]
        va = sub.iloc[f.val_idx]
        te = sub.iloc[f.test_idx]
        verify_temporal_order(tr["event_time"], va["event_time"], te["event_time"])

        y_te = te["fwd_var"].to_numpy(dtype=float)
        ew_te = np.maximum(te["ewma_k"].to_numpy(dtype=float), 1e-10)
        pe_te = np.maximum(te["persist_k"].to_numpy(dtype=float), 1e-10)
        oof_y.append(y_te)
        oof_ewma.append(ew_te)
        oof_pers.append(pe_te)
        if vix_col and vix_col in te.columns:
            v_arr = te[vix_col].to_numpy(dtype=float)
            oof_vix_var.append(np.maximum(((v_arr / 100.0) ** 2) * (bars_ahead / 252.0), 1e-10))

        # 1. HAR-RV on log realized variance (fit on train + val)
        trva = pd.concat([tr, va], ignore_index=True)
        X_har_tr = sm.add_constant(trva[har_cols].to_numpy(dtype=float), has_constant="add")
        X_har_te = sm.add_constant(te[har_cols].to_numpy(dtype=float), has_constant="add")
        ols = sm.OLS(trva["log_fwd_var"].to_numpy(dtype=float), X_har_tr).fit()
        p_har = np.exp(np.clip(ols.predict(X_har_te), -20.0, 2.0))
        oof_preds["har_rv"].append(p_har)

        # 2. Nested Ridge on log(RV) with ToD/VIX features (alpha chosen on inner va by MSE log-RV)
        X_r_tr = tr[ridge_cols].to_numpy(dtype=float)
        X_r_va = va[ridge_cols].to_numpy(dtype=float)
        X_r_te = te[ridge_cols].to_numpy(dtype=float)
        mu = np.mean(X_r_tr, axis=0)
        sd = np.std(X_r_tr, axis=0)
        sd = np.where(sd > 1e-8, sd, 1.0)
        X_r_tr_s, X_r_va_s, X_r_te_s = (X_r_tr - mu) / sd, (X_r_va - mu) / sd, (X_r_te - mu) / sd
        best_a, best_mse, best_p = 1.0, float("inf"), ew_te.copy()
        for a in (0.1, 1.0, 10.0, 100.0):
            reg = Ridge(alpha=a).fit(X_r_tr_s, tr["log_fwd_var"].to_numpy(dtype=float))
            m_va = float(np.mean((reg.predict(X_r_va_s) - va["log_fwd_var"].to_numpy(dtype=float)) ** 2))
            if m_va < best_mse:
                best_mse = m_va
                best_a = a
                best_p = np.exp(np.clip(reg.predict(X_r_te_s), -20.0, 2.0))
        oof_preds["ridge_log_rv"].append(best_p)

        # 3. GARCH(1,1) and EGARCH(1,1) per fold (fit once per fold on train+val returns for speed & honesty)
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
    ew_all = np.concatenate(oof_ewma)
    pe_all = np.concatenate(oof_pers)

    out_models: dict[str, Any] = {}
    for c_name in candidates:
        p_all = np.concatenate(oof_preds[c_name])
        res_c: dict[str, Any] = {}
        for loss_name, loss_fn in (("qlike", qlike_loss), ("mse_log_rv", mse_log_rv)):
            lm = loss_fn(y_all, p_all)
            for b_name, b_vec in (("ewma_094", ew_all), ("persistence", pe_all)):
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

    vrp_out: Optional[dict[str, Any]] = None
    if vix_col and oof_vix_var:
        vix_var = np.concatenate(oof_vix_var)
        vrp_proxy = vix_var - y_all
        # Predictor: VIX-implied minus Ridge forecast (positive => model says IV rich => VRP > 0)
        fc_ridge = np.concatenate(oof_preds["ridge_log_rv"])
        spread_pred = vix_var - fc_ridge
        sign_true = (vrp_proxy > 0.0).astype(int)
        sign_pred = (spread_pred > 0.0).astype(int)
        # Baseline: always predict majority sign on first half? Use simple mean sign OOS comparison cleanly reported
        sign_acc = float(np.mean(sign_pred == sign_true))
        maj_rate = max(float(sign_true.mean()), 1.0 - float(sign_true.mean()))
        mse_pred = float(np.mean((vrp_proxy - spread_pred) ** 2))
        mse_zero = float(np.mean(vrp_proxy ** 2))
        vrp_out = {
            "disclaimer": "India VIX is a 30-day constant-maturity implied volatility proxy, NOT the traded option's IV. Zero option P&L is claimed.",
            "n_oos": int(len(vrp_proxy)),
            "mean_vrp_proxy": round(float(np.mean(vrp_proxy)), 8),
            "positive_vrp_rate": round(float(np.mean(sign_true)), 4),
            "sign_accuracy_of_vix_minus_forecast": round(sign_acc, 4),
            "majority_sign_baseline": round(maj_rate, 4),
            "oos_r2_vs_zero_vrp": round(1.0 - mse_pred / max(mse_zero, 1e-18), 4),
        }

    return {
        "horizon": horizon_label,
        "bars_ahead": bars_ahead,
        "is_intraday": is_intraday,
        "n_oos": int(len(y_all)),
        "n_eff": int(max(1, round(len(y_all) / max(1, bars_ahead)))),
        "n_candidates_tried": n_cand,
        "models": out_models,
        "vrp_proxy_test": vrp_out,
    }
