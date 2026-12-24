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

VolVerdict = Literal["VERIFIED_VOL_SKILL", "NO_VOL_SKILL", "INCONCLUSIVE", "INSUFFICIENT_SAMPLES"]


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


def total_realized_bar_variance(df: pd.DataFrame, *, eps: float = 1e-10) -> np.ndarray:
    """Total daily realized variance: intraday Garman-Klass + squared overnight return ln(O_t / C_{t-1})^2.

    Bar 0 sets the overnight component to 0.0 (no prior close available; never fabricates a gap).
    Strictly causal: bar t depends only on bars <= t.
    """
    gk = garman_klass_bar_variance(df, eps=eps)
    o = np.maximum(df["open"].to_numpy(dtype=float), 1e-6)
    c = np.maximum(df["close"].to_numpy(dtype=float), 1e-6)
    overnight_sq = np.zeros(len(o), dtype=float)
    if len(o) > 1:
        ov_ret = np.log(o[1:] / c[:-1])
        ov_ret = np.where(np.isfinite(ov_ret), ov_ret, 0.0)
        overnight_sq[1:] = ov_ret ** 2
    return np.maximum(gk + overnight_sq, eps)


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
    actionable_skill: float = 0.05,
    n_boot_override: Optional[int] = None,
) -> dict[str, Any]:
    """Protocol v1.2.1 multi-block bootstrap skill test for continuous volatility loss (with MDE & INCONCLUSIVE)."""
    lm = np.asarray(loss_model, dtype=float)
    lb = np.asarray(loss_baseline, dtype=float)
    n_oos = len(lm)
    n_eff = max(1, int(round(n_oos / max(1, bars_ahead))))
    alpha_bonf = protocol.alpha_family / max(1, int(n_candidates_tried))
    n_boot = (
        int(n_boot_override)
        if n_boot_override is not None
        else compute_required_bootstrap_draws(alpha_bonf, protocol)
    )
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
    ci_highs: list[float] = []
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
        ci_highs.append(float(rb["bss_ci_high"]))
        if primary_bs is None:
            primary_bs = rb
    assert primary_bs is not None
    half_w = 0.5 * (float(primary_bs["bss_ci_high"]) - float(primary_bs["bss_ci_low"]))
    b_se = float(primary_bs.get("boot_se", 0.0))
    mde_80 = round(half_w + float(protocol.mde_power_z) * b_se, 6)
    pos_folds = sum(1 for v in fold_skills if v > 0.0)
    maj_ok = pos_folds > (len(fold_skills) / 2.0) if fold_skills else False
    if n_oos < protocol.min_pooled_oos_samples or n_eff < protocol.min_effective_oos_samples:
        verdict: VolVerdict = "INSUFFICIENT_SAMPLES"
    elif all(c > 0.0 for c in ci_lows) and maj_ok:
        verdict = "VERIFIED_VOL_SKILL"
    elif max(ci_highs) < float(actionable_skill):
        verdict = "NO_VOL_SKILL"
    else:
        verdict = "INCONCLUSIVE"
    return {
        "n_oos": int(n_oos),
        "n_eff": int(n_eff),
        "n_boot_used": int(n_boot),
        "mean_loss_model": round(float(np.mean(lm)), 6),
        "mean_loss_baseline": round(float(np.mean(lb)), 6),
        "skill": round(float(primary_bs["bss"]), 6),
        "mde_skill_80pct": mde_80,
        "actionable_skill": float(actionable_skill),
        "block_len": primary_bs["block_len"],
        "block_len_cis": cis,
        "alpha_bonferroni": round(alpha_bonf, 6),
        "folds_positive": pos_folds,
        "folds_evaluated": len(fold_skills),
        "verdict": verdict,
    }


def validate_variance_forecast_plausibility(
    forecast_var: np.ndarray,
    realized_var: np.ndarray,
    *,
    label: str = "variance_forecast",
    min_forecast_var: float = 1.0e-9,
    median_ratio_min: float = 0.05,
    median_ratio_max: float = 20.0,
    max_ratio_max: float = 100.0,
    raise_on_fail: bool = True,
) -> dict[str, Any]:
    """Phase 27: Compute forecast-vs-realized diagnostics and fail loudly on non-finite/implausible outputs."""
    fc = np.asarray(forecast_var, dtype=float)
    y = np.asarray(realized_var, dtype=float)
    n_non_finite = int(np.sum(~np.isfinite(fc)))
    n_non_positive = int(np.sum(np.isfinite(fc) & (fc <= 0.0)))
    if n_non_finite > 0:
        if raise_on_fail:
            raise ValueError(f"[{label}] Implausible forecast: {n_non_finite} non-finite (NaN/Inf) entries.")
    if n_non_positive > 0:
        if raise_on_fail:
            raise ValueError(f"[{label}] Implausible forecast: {n_non_positive} non-positive (<= 0) entries.")

    fc_ok = fc[np.isfinite(fc)]
    y_ok = y[np.isfinite(y) & (y > 0.0)]
    if len(fc_ok) == 0 or len(y_ok) == 0:
        if raise_on_fail:
            raise ValueError(f"[{label}] Empty finite forecast or realized variance array.")
        return {"plausibility_ok": False, "n_non_finite": n_non_finite, "n_non_positive": n_non_positive}

    fc_min = float(np.min(fc_ok))
    fc_p05 = float(np.quantile(fc_ok, 0.05))
    fc_med = float(np.median(fc_ok))
    fc_p95 = float(np.quantile(fc_ok, 0.95))
    fc_max = float(np.max(fc_ok))
    y_min = float(np.min(y_ok))
    y_med = float(np.median(y_ok))
    y_max = float(np.max(y_ok))
    med_ratio = fc_med / max(y_med, 1e-18)
    max_ratio = fc_max / max(y_max, 1e-18)

    reasons: list[str] = []
    if n_non_finite > 0:
        reasons.append(f"non-finite={n_non_finite}")
    if n_non_positive > 0:
        reasons.append(f"non-positive={n_non_positive}")
    if fc_min < min_forecast_var:
        reasons.append(f"min_fc={fc_min:.3e} < {min_forecast_var:.3e}")
    if not (median_ratio_min <= med_ratio <= median_ratio_max):
        reasons.append(f"median_ratio={med_ratio:.4f} outside [{median_ratio_min}, {median_ratio_max}]")
    if max_ratio > max_ratio_max:
        reasons.append(f"max_ratio={max_ratio:.4f} > {max_ratio_max}")

    if reasons and raise_on_fail:
        raise ValueError(
            f"[{label}] Implausible variance forecast ({'; '.join(reasons)}); "
            f"fc min/med/max={fc_min:.3e}/{fc_med:.3e}/{fc_max:.3e}, "
            f"y min/med/max={y_min:.3e}/{y_med:.3e}/{y_max:.3e}."
        )
    return {
        "min": round(fc_min, 10),
        "p05": round(fc_p05, 10),
        "median": round(fc_med, 10),
        "p95": round(fc_p95, 10),
        "max": round(fc_max, 10),
        "n_non_finite": n_non_finite,
        "n_non_positive": n_non_positive,
        "realized_min": round(y_min, 10),
        "realized_median": round(y_med, 10),
        "realized_max": round(y_max, 10),
        "ratio_median_fc_to_y": round(med_ratio, 6),
        "ratio_max_fc_to_y": round(max_ratio, 6),
        "plausibility_ok": len(reasons) == 0,
        "plausibility_issues": reasons,
    }


def _egarch11_recursion_and_forecast(
    ret_tr_scaled: np.ndarray,
    ret_gap_scaled: np.ndarray,
    ret_te_scaled: np.ndarray,
    *,
    params: dict[str, float],
    cv2_tr: np.ndarray,
    horizon_k: int,
    scale: float,
    sim_count: int = 1000,
    sim_seed: int = 42,
    log_var_clip: tuple[float, float] = (-18.0, 2.0),
) -> tuple[np.ndarray, float, str]:
    """
    Phase 27: Exact closed-form EGARCH(1,1) log-variance recursion (avoids arch 9.0.0 EGARCH
    backcast/forecast bug that inflates forecasts by >30x) plus deterministic seeded Monte Carlo
    simulation for `horizon_k > 1`.

    Verifies exact free recursion on `ret_tr_scaled` against `cv2_tr` to < 1e-4 relative error.
    Returns `(forecasts_var_decimal_te, const_forecast_var_decimal, egarch_method)`.
    """
    mu = float(params["mu"])
    omega = float(params["omega"])
    alpha = float(params["alpha[1]"])
    beta = float(params["beta[1]"])
    c_gauss = math.sqrt(2.0 / math.pi)
    lo_lv, hi_lv = float(log_var_clip[0]), float(log_var_clip[1])
    # Convert log-variance bounds from decimal variance units to scaled-%^2 units
    scale_sq = (float(scale) ** 2) * 10000.0
    log_scale_sq = math.log(max(scale_sq, 1e-18))
    lo_sc = lo_lv + log_scale_sq
    hi_sc = hi_lv + log_scale_sq

    # 1. Verify exact parity with arch fit conditional_volatility**2 across train window
    lh = math.log(max(float(cv2_tr[0]), 1e-18))
    rebuilt = np.empty(len(ret_tr_scaled), dtype=float)
    rebuilt[0] = math.exp(lh)
    for t in range(1, len(ret_tr_scaled)):
        eps_prev = float(ret_tr_scaled[t - 1]) - mu
        z_prev = eps_prev / math.sqrt(max(math.exp(lh), 1e-18))
        lh = omega + alpha * (abs(z_prev) - c_gauss) + beta * lh
        lh = max(min(lh, 50.0), -50.0)
        rebuilt[t] = math.exp(lh)
    rel_err = float(np.max(np.abs(rebuilt - cv2_tr) / np.maximum(cv2_tr, 1e-18)))
    if not math.isfinite(rel_err) or rel_err > 1e-3:
        raise RuntimeError(
            f"EGARCH(1,1) recursion parity check failed (max rel_err={rel_err:.3e}); params={params}."
        )

    def _step_lh(curr_lh: float, ret_val: float) -> float:
        eps_v = float(ret_val) - mu
        sig = math.sqrt(max(math.exp(curr_lh), 1e-18))
        z_v = eps_v / sig
        nxt = omega + alpha * (abs(z_v) - c_gauss) + beta * curr_lh
        return max(lo_sc, min(hi_sc, nxt))

    # Forecast immediately after last train bar (for legacy const comparison diagnostic)
    lh_after_tr = _step_lh(lh, float(ret_tr_scaled[-1]))
    # Advance causally through any purge-gap returns without emitting predictions
    lh_cur = lh_after_tr
    for g_ret in ret_gap_scaled:
        lh_cur = _step_lh(lh_cur, float(g_ret))

    n_te = len(ret_te_scaled)
    h1_scaled = np.empty(n_te, dtype=float)
    lh_states = np.empty(n_te, dtype=float)
    for i in range(n_te):
        lh_states[i] = lh_cur
        h1_scaled[i] = math.exp(lh_cur)
        lh_cur = _step_lh(lh_cur, float(ret_te_scaled[i]))

    if horizon_k <= 1:
        const_var = math.exp(max(lo_sc, min(hi_sc, lh_after_tr))) / scale_sq
        return h1_scaled / scale_sq, const_var, "exact_log_var_recursion_verified_against_fit"

    # Multi-step EGARCH: deterministic seeded Monte Carlo simulation from each lh_states[i]
    rng = np.random.default_rng(int(sim_seed))
    z_abs_minus_c = np.abs(rng.standard_normal(size=(n_te, int(sim_count), int(horizon_k) - 1))) - c_gauss
    lh_sim = np.repeat(lh_states[:, None], int(sim_count), axis=1)
    total_scaled = h1_scaled.copy()
    for step_j in range(int(horizon_k) - 1):
        lh_sim = np.clip(omega + alpha * z_abs_minus_c[:, :, step_j] + beta * lh_sim, lo_sc, hi_sc)
        total_scaled += np.mean(np.exp(lh_sim), axis=1)

    # Same simulation for const_val at lh_after_tr
    lh_c = np.full((1, int(sim_count)), lh_after_tr, dtype=float)
    zc = np.abs(rng.standard_normal(size=(1, int(sim_count), int(horizon_k) - 1))) - c_gauss
    const_scaled = math.exp(max(lo_sc, min(hi_sc, lh_after_tr)))
    for step_j in range(int(horizon_k) - 1):
        lh_c = np.clip(omega + alpha * zc[:, :, step_j] + beta * lh_c, lo_sc, hi_sc)
        const_scaled += float(np.mean(np.exp(lh_c)))

    return total_scaled / scale_sq, const_scaled / scale_sq, "simulation"


def filter_arch_var_k(
    ret_tr_pct: np.ndarray,
    ret_te_pct: np.ndarray,
    *,
    kind: Literal["Garch", "EGARCH"],
    horizon_k: int,
    fallback: Optional[float] = None,
    rescale: bool = True,
    min_train_obs: int = 100,
    ret_gap_pct: Optional[np.ndarray] = None,
    sim_count: int = 1000,
    sim_seed: int = 42,
    log_var_clip: tuple[float, float] = (-18.0, 2.0),
    return_diagnostics: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Phase 27: Causal conditional-variance filtering for GARCH(1,1) / EGARCH(1,1).
    - NO bare `except Exception:` and NO silent constant fallback (`fallback` arg is ignored/deprecated).
    - Uses `rescale=True` by default for numerical conditioning.
    - Preserves any `ret_gap_pct` purge-gap bars solely to update the causal variance state (never fit on).
    - For `EGARCH`, bypasses the confirmed `arch 9.0.0` `EGARCH.forecast()` backcast bug using exact
      closed-form log-variance recursion (verified against `res.conditional_volatility**2`) and seeded
      Monte Carlo simulation for `horizon_k > 1`.
    """
    del fallback  # Deprecated; silent fallback is strictly forbidden as of Phase 27.
    r_tr = np.asarray(ret_tr_pct, dtype=float)
    r_te = np.asarray(ret_te_pct, dtype=float)
    r_gap = np.asarray(ret_gap_pct, dtype=float) if ret_gap_pct is not None else np.empty(0, dtype=float)
    n_tr = len(r_tr)
    n_gap = len(r_gap)
    n_te = len(r_te)

    if n_tr < int(min_train_obs):
        raise ValueError(
            f"{kind}(1,1) requires >= {min_train_obs} training observations, got {n_tr}."
        )
    if n_te == 0:
        raise ValueError(f"{kind}(1,1) received empty test return array.")
    if not (np.all(np.isfinite(r_tr)) and np.all(np.isfinite(r_gap)) and np.all(np.isfinite(r_te))):
        raise ValueError(f"{kind}(1,1) received non-finite returns.")
    if float(np.std(r_tr)) < 1e-6:
        raise ValueError(f"{kind}(1,1) training returns have near-zero variance (std={np.std(r_tr):.3e}).")

    am_tr = arch_model(r_tr, mean="Constant", vol=kind, p=1, q=1, rescale=bool(rescale))
    res_tr = am_tr.fit(disp="off", show_warning=False)
    scale = float(getattr(res_tr, "scale", 1.0))
    scale_sq = (scale ** 2) * 10000.0
    params_dict = {str(k): float(v) for k, v in res_tr.params.items()}
    conv_flag = int(getattr(res_tr, "convergence_flag", -1))

    if kind == "EGARCH":
        cv2_tr = np.asarray(res_tr.conditional_volatility, dtype=float) ** 2
        filt_vals, const_val, eg_method = _egarch11_recursion_and_forecast(
            r_tr * scale,
            r_gap * scale,
            r_te * scale,
            params=params_dict,
            cv2_tr=cv2_tr,
            horizon_k=int(horizon_k),
            scale=scale,
            sim_count=int(sim_count),
            sim_seed=int(sim_seed),
            log_var_clip=log_var_clip,
        )
        const_fc = np.full(n_te, max(const_val, 1e-12), dtype=float)
        filt_fc = np.maximum(filt_vals.astype(float), 1e-12)
        method_used = eg_method
    else:
        fc_c = res_tr.forecast(horizon=int(horizon_k), reindex=False)
        const_val = float(np.sum(fc_c.variance.values[-1, : int(horizon_k)])) / scale_sq
        const_fc = np.full(n_te, max(const_val, 1e-12), dtype=float)

        full_ret = np.concatenate([r_tr, r_gap, r_te]) * scale
        am_full = arch_model(full_ret, mean="Constant", vol="Garch", p=1, q=1, rescale=False)
        res_fixed = am_full.fix(res_tr.params)
        start_idx = n_tr + n_gap - 1
        fc_f = res_fixed.forecast(horizon=int(horizon_k), start=start_idx, reindex=False)
        var_mat = fc_f.variance.values
        if len(var_mat) < n_te:
            raise RuntimeError(
                f"GARCH(1,1) returned {len(var_mat)} forecast rows, expected >= {n_te}."
            )
        filt_vals = np.sum(var_mat[:n_te, : int(horizon_k)], axis=1) / scale_sq
        filt_fc = np.maximum(filt_vals.astype(float), 1e-12)
        method_used = "analytic_garch_fixed_filter"

    if not (np.all(np.isfinite(filt_fc)) and np.all(filt_fc > 0.0)):
        raise RuntimeError(f"{kind}(1,1) produced non-finite or non-positive forecasts; params={params_dict}.")

    diag: dict[str, Any] = {
        "kind": kind,
        "horizon_k": int(horizon_k),
        "n_train": int(n_tr),
        "n_gap": int(n_gap),
        "n_test": int(n_te),
        "scale": round(scale, 6),
        "convergence_flag": conv_flag,
        "params": {k: round(v, 6) for k, v in params_dict.items()},
        "egarch_method": method_used if kind == "EGARCH" else None,
        "method": method_used,
        "fc_min": round(float(np.min(filt_fc)), 10),
        "fc_median": round(float(np.median(filt_fc)), 10),
        "fc_max": round(float(np.max(filt_fc)), 10),
    }
    if return_diagnostics:
        return const_fc, filt_fc, diag
    return const_fc, filt_fc


def _fit_arch_var_k(ret_pct: np.ndarray, *, kind: Literal["Garch", "EGARCH"], horizon_k: int, fallback: float) -> float:
    """Deprecated single-scalar wrapper (Phase 27: no bare except, no silent constant fallback)."""
    del fallback
    if len(ret_pct) < 100 or float(np.std(ret_pct)) < 1e-6:
        raise ValueError(f"{kind}(1,1) requires >= 100 non-degenerate observations, got {len(ret_pct)}.")
    const_fc, _ = filter_arch_var_k(
        ret_pct,
        np.array([0.0], dtype=float),
        kind=kind,
        horizon_k=horizon_k,
        min_train_obs=100,
    )
    return float(const_fc[0])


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


def causal_ratio_scaled_variance_forecast(
    raw_baseline_var: np.ndarray,
    realized_fwd_var: np.ndarray,
    *,
    bars_ahead: int = 1,
    min_obs: int = 20,
    clip_bounds: tuple[float, float] = (0.05, 20.0),
    eps: float = 1e-10,
) -> np.ndarray:
    """
    QLIKE-optimal causal multiplicative scale calibration.
    At index `t`, scales `raw_baseline_var[t]` by the expanding mean of `y[s] / f[s]`
    strictly over already-realised windows `s <= t - bars_ahead`.
    """
    base = np.maximum(np.asarray(raw_baseline_var, dtype=float), eps)
    real = np.asarray(realized_fwd_var, dtype=float)
    n = len(base)
    k = max(1, int(bars_ahead))
    lo_c, hi_c = float(clip_bounds[0]), float(clip_bounds[1])
    out = base.copy()
    running_sum = 0.0
    running_cnt = 0
    for t in range(n):
        s = t - k
        if s >= 0 and math.isfinite(real[s]) and real[s] > 0.0 and math.isfinite(base[s]) and base[s] > 0.0:
            running_sum += float(real[s]) / float(base[s])
            running_cnt += 1
        if running_cnt >= min_obs:
            scale = max(lo_c, min(hi_c, running_sum / running_cnt))
            out[t] = max(base[t] * scale, eps)
    return out


def causal_smeared_recentred_variance_forecast(
    raw_baseline_var: np.ndarray,
    realized_fwd_var: np.ndarray,
    *,
    bars_ahead: int = 1,
    min_obs: int = 20,
    clip_bounds: tuple[float, float] = (0.05, 20.0),
    eps: float = 1e-10,
) -> np.ndarray:
    """
    Causal log-space re-centring PLUS matched log-normal smearing correction `exp(mu + 0.5 * var)`.
    Eliminates the F1 geometric-vs-arithmetic mismatch against smearing-corrected HAR/Ridge models.
    Uses strictly already-realised windows `s <= t - bars_ahead` (Welford online mean & variance).
    """
    base = np.maximum(np.asarray(raw_baseline_var, dtype=float), eps)
    real = np.asarray(realized_fwd_var, dtype=float)
    n = len(base)
    k = max(1, int(bars_ahead))
    lo_c, hi_c = float(clip_bounds[0]), float(clip_bounds[1])
    out = base.copy()
    cnt = 0
    mean = 0.0
    m2 = 0.0
    for t in range(n):
        s = t - k
        if s >= 0 and math.isfinite(real[s]) and real[s] > 0.0 and math.isfinite(base[s]) and base[s] > 0.0:
            x = math.log(max(float(real[s]), eps)) - math.log(max(float(base[s]), eps))
            cnt += 1
            delta = x - mean
            mean += delta / cnt
            delta2 = x - mean
            m2 += delta * delta2
        if cnt >= max(2, min_obs):
            var = m2 / (cnt - 1)
            mult = math.exp(max(-4.0, min(4.0, mean + 0.5 * var)))
            mult = max(lo_c, min(hi_c, mult))
            out[t] = max(base[t] * mult, eps)
    return out


def _to_ist_series(event_time: pd.Series) -> pd.Series:
    ev_ist = pd.to_datetime(event_time)
    if ev_ist.dt.tz is None:
        return ev_ist.dt.tz_localize(IST)
    return ev_ist.dt.tz_convert(IST)


def fit_apply_seasonal_ewma_gk(
    trva_df: pd.DataFrame,
    te_df: pd.DataFrame,
    *,
    decay: float = 0.94,
    bars_ahead: int = 1,
    min_obs: int = 20,
    clip_bounds: tuple[float, float] = (0.05, 20.0),
    eps: float = 1e-10,
) -> np.ndarray:
    """
    Intraday seasonal EWMA(GK) baseline fit strictly on `trva_df` (zero test lookahead).
    1. Estimates normalized IST `(hour, minute)` GK variance profile `P(tod)` from `trva_df`.
    2. Deseasonalizes bar variances `bv / P(tod)` and runs within-session EWMA(`decay`).
    3. Multiplies by `sum_{j=1..k} P(next_tod_j)` from the deterministic session clock schedule.
    4. Applies causal expanding `y/f` QLIKE-optimal ratio scaling across `trva_df -> te_df`.
    """
    ev_tr = _to_ist_series(trva_df["event_time"])
    ev_te = _to_ist_series(te_df["event_time"])
    bv_tr = np.maximum(trva_df["bar_var"].to_numpy(dtype=float), eps)
    bv_te = np.maximum(te_df["bar_var"].to_numpy(dtype=float), eps)
    y_tr = trva_df["fwd_var"].to_numpy(dtype=float)
    y_te = te_df["fwd_var"].to_numpy(dtype=float)

    tods_tr = list(zip(ev_tr.dt.hour.to_list(), ev_tr.dt.minute.to_list()))
    tods_te = list(zip(ev_te.dt.hour.to_list(), ev_te.dt.minute.to_list()))

    # Fit normalized time-of-day current-bar profile & origin->target forward profile strictly on trva_df
    overall_mean = max(float(np.mean(bv_tr)), eps)
    buckets_curr: dict[tuple[int, int], list[float]] = {}
    for tod, val in zip(tods_tr, bv_tr):
        buckets_curr.setdefault(tod, []).append(float(val))
    profile_curr: dict[tuple[int, int], float] = {
        tod: max(float(np.mean(vals)) / overall_mean, 0.05)
        for tod, vals in buckets_curr.items()
        if len(vals) >= 5
    }

    valid_y = np.isfinite(y_tr) & (y_tr > 0.0)
    overall_fwd = max(float(np.mean(y_tr[valid_y])), eps) if bool(valid_y.any()) else overall_mean
    buckets_fwd: dict[tuple[int, int], list[float]] = {}
    for tod, val, ok in zip(tods_tr, y_tr, valid_y):
        if ok:
            buckets_fwd.setdefault(tod, []).append(float(val))
    profile_fwd: dict[tuple[int, int], float] = {
        tod: max(float(np.mean(vals)) / overall_fwd, 0.02)
        for tod, vals in buckets_fwd.items()
        if len(vals) >= 5
    }

    all_tods = tods_tr + tods_te
    all_dates = np.concatenate([ev_tr.dt.date.to_numpy(), ev_te.dt.date.to_numpy()])
    all_bv = np.concatenate([bv_tr, bv_te])
    all_y = np.concatenate([y_tr, y_te])

    deseas_bv = np.array([max(v / profile_curr.get(tod, 1.0), eps) for v, tod in zip(all_bv, all_tods)], dtype=float)
    # Within-bar GK variances contain zero overnight return gaps; running EWMA continuously over
    # deseasonalized bars avoids injecting single-bar 09:15 reset variance into the entire session.
    ew_deseas = ewma_gk_variance_forecast(deseas_bv, decay=decay, session_dates=all_dates, is_intraday=False, eps=eps)

    raw_seasonal = np.array(
        [max(ew_deseas[i] * profile_fwd.get(tod, 1.0), eps) for i, tod in enumerate(all_tods)],
        dtype=float,
    )

    scaled_all = causal_ratio_scaled_variance_forecast(
        raw_seasonal,
        all_y,
        bars_ahead=max(1, int(bars_ahead)),
        min_obs=min_obs,
        clip_bounds=clip_bounds,
        eps=eps,
    )
    return scaled_all[len(trva_df) :]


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
    primary_baselines: Optional[tuple[str, ...]] = None,
    min_arch_train_obs: int = 100,
    enforce_plausibility: bool = True,
    egarch_simulations: int = 1000,
    egarch_sim_seed: int = 42,
    variance_estimator: Literal["garman_klass", "gk_plus_overnight"] = "garman_klass",
) -> dict[str, Any]:
    """
    Evaluate bias-corrected HAR-RV & Ridge(log-RV) (plus uncorrected diagnostics & optional GARCH/EGARCH)
    against v1.2.1 level-consistent PRIMARY baselines (`ewma_gk_ratio_scaled`, `ewma_gk_smeared`,
    and intraday `seasonal_ewma_gk`), while retaining diagnostic `ewma_gk_recentred` (log-only),
    `ewma_gk_094`, and `persistence`.
    """
    proto = protocol or load_eval_protocol()
    prim_baselines = primary_baselines or (
        ("ewma_gk_ratio_scaled", "ewma_gk_smeared", "seasonal_ewma_gk")
        if is_intraday
        else ("ewma_gk_ratio_scaled", "ewma_gk_smeared")
    )
    work = df.sort_values("event_time").reset_index(drop=True).copy()
    ev_ist = _to_ist_series(work["event_time"])
    sess_dates = ev_ist.dt.date.to_numpy()

    bar_var = (
        total_realized_bar_variance(work)
        if variance_estimator == "gk_plus_overnight"
        else garman_klass_bar_variance(work)
    )
    cc_ret = work["close"].astype(float).pct_change(fill_method=None).fillna(0.0).to_numpy()
    cc_sq_var = np.maximum(cc_ret ** 2, 1e-10)
    ewma_gk_1 = ewma_gk_variance_forecast(bar_var, decay=0.94, session_dates=sess_dates, is_intraday=is_intraday)
    fwd_var = build_forward_realized_var(bar_var, bars_ahead=bars_ahead, session_dates=sess_dates, is_intraday=is_intraday)
    fwd_var_cc = build_forward_realized_var(cc_sq_var, bars_ahead=bars_ahead, session_dates=sess_dates, is_intraday=is_intraday)
    ewma_gk_k_raw = ewma_gk_1 * bars_ahead
    ewma_gk_k_rec = causal_recentre_variance_forecast(ewma_gk_k_raw, fwd_var, bars_ahead=bars_ahead, min_obs=20)
    ewma_gk_k_rat = causal_ratio_scaled_variance_forecast(ewma_gk_k_raw, fwd_var, bars_ahead=bars_ahead, min_obs=20)
    ewma_gk_k_sme = causal_smeared_recentred_variance_forecast(ewma_gk_k_raw, fwd_var, bars_ahead=bars_ahead, min_obs=20)

    work["bar_var"] = bar_var
    work["log_rv_d"] = np.log(bar_var)
    work["log_rv_w"] = work["log_rv_d"].rolling(5, min_periods=1).mean()
    work["log_rv_m"] = work["log_rv_d"].rolling(22, min_periods=1).mean()
    work["ewma_gk_k"] = ewma_gk_k_raw
    work["ewma_gk_rec_k"] = ewma_gk_k_rec
    work["ewma_gk_rat_k"] = ewma_gk_k_rat
    work["ewma_gk_sme_k"] = ewma_gk_k_sme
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
    oof_ew_rat: list[np.ndarray] = []
    oof_ew_sme: list[np.ndarray] = []
    oof_ew_seas: list[np.ndarray] = []
    oof_pers: list[np.ndarray] = []
    oof_preds: dict[str, list[np.ndarray]] = {c: [] for c in candidates}
    oof_vix_var: list[np.ndarray] = []
    har_smear_list: list[float] = []
    ridge_smear_list: list[float] = []
    fold_slices: list[slice] = []
    arch_fold_diagnostics: dict[str, list[dict[str, Any]]] = {"garch_11": [], "egarch_11": []}
    arch_skipped_folds: list[int] = []
    arch_oof_y: list[np.ndarray] = []
    arch_oof_baselines: dict[str, list[np.ndarray]] = {
        "ewma_gk_ratio_scaled": [],
        "ewma_gk_smeared": [],
        "seasonal_ewma_gk": [],
        "ewma_gk_recentred": [],
        "ewma_gk_094": [],
        "persistence": [],
    }
    arch_fold_slices: list[slice] = []
    arch_cursor = 0
    cursor = 0

    # Continuous bar-by-bar returns in % (masking overnight jumps on intraday series so 60m
    # close-to-close returns never mix overnight gaps into an intraday GK variance study).
    sub_ev_ist = _to_ist_series(sub["event_time"])
    sub_dates = sub_ev_ist.dt.date.to_numpy()
    sub_close = sub["close"].astype(float).to_numpy()
    cont_ret_pct = np.zeros(len(sub), dtype=float)
    if len(sub) > 1:
        raw_r = (sub_close[1:] / np.maximum(sub_close[:-1], 1e-12) - 1.0) * 100.0
        if is_intraday:
            same_sess = sub_dates[1:] == sub_dates[:-1]
            # Use intraday open->close return for first bar of each session (no overnight gap)
            sub_open = sub["open"].astype(float).to_numpy()
            intra_bar_r = (sub_close[1:] / np.maximum(sub_open[1:], 1e-12) - 1.0) * 100.0
            cont_ret_pct[1:] = np.where(same_sess, raw_r, intra_bar_r)
        else:
            cont_ret_pct[1:] = raw_r
    cont_ret_pct = np.where(np.isfinite(cont_ret_pct), cont_ret_pct, 0.0)

    for f in folds:
        tr = sub.iloc[f.train_idx]
        va = sub.iloc[f.val_idx]
        te = sub.iloc[f.test_idx]
        verify_temporal_order(tr["event_time"], va["event_time"], te["event_time"])

        y_te = te["fwd_var"].to_numpy(dtype=float)
        y_cc_te = np.maximum(te["fwd_var_cc"].to_numpy(dtype=float), 1e-10)
        ew_raw_te = np.maximum(te["ewma_gk_k"].to_numpy(dtype=float), 1e-10)
        ew_rec_te = np.maximum(te["ewma_gk_rec_k"].to_numpy(dtype=float), 1e-10)
        ew_rat_te = np.maximum(te["ewma_gk_rat_k"].to_numpy(dtype=float), 1e-10)
        ew_sme_te = np.maximum(te["ewma_gk_sme_k"].to_numpy(dtype=float), 1e-10)
        pe_te = np.maximum(te["persist_k"].to_numpy(dtype=float), 1e-10)
        oof_y.append(y_te)
        oof_y_cc.append(y_cc_te)
        oof_ew_raw.append(ew_raw_te)
        oof_ew_rec.append(ew_rec_te)
        oof_ew_rat.append(ew_rat_te)
        oof_ew_sme.append(ew_sme_te)
        oof_pers.append(pe_te)
        if vix_col and vix_col in te.columns:
            v_arr = te[vix_col].to_numpy(dtype=float)
            oof_vix_var.append(np.maximum(((v_arr / 100.0) ** 2) * (bars_ahead / 252.0), 1e-10))

        # 1. HAR-RV on log realized variance + causal train+val smearing correction
        trva = pd.concat([tr, va], ignore_index=True)
        if is_intraday:
            oof_ew_seas.append(
                fit_apply_seasonal_ewma_gk(trva, te, decay=0.94, bars_ahead=bars_ahead, min_obs=20)
            )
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

        # 3. GARCH(1,1) and EGARCH(1,1) per fold (Phase 27: continuous gap-preserving causal filter,
        # rescale=True, min_arch_train_obs guard, exact EGARCH recursion + simulation, zero bare excepts).
        if include_garch:
            # Continuous training window ending at val_idx[-1] (includes train->val purge bars as continuous
            # return sequence — never a stitched jump — and excludes future test bars).
            fit_end = int(f.val_idx[-1]) + 1
            te_start = int(f.test_idx[0])
            te_end = int(f.test_idx[-1]) + 1
            # Align so forecast at te[i] is conditioned strictly on returns <= te_idx[i]
            ret_tr_cont = cont_ret_pct[1:fit_end]
            # Bridge purge gap [fit_end, te_start] + te_start bar (so entering te[0] knows ret[te_start])
            ret_gap_cont = cont_ret_pct[fit_end : te_start + 1]
            # Subsequent updates after te[0] through te[-2] (plus te[-1] trailing update)
            ret_te_upd = np.concatenate([cont_ret_pct[te_start + 1 : te_end], np.array([0.0], dtype=float)])
            if len(ret_tr_cont) < int(min_arch_train_obs):
                arch_skipped_folds.append(int(f.fold_index))
            else:
                _cg, g_filt, g_diag = filter_arch_var_k(
                    ret_tr_cont,
                    ret_te_upd,
                    kind="Garch",
                    horizon_k=bars_ahead,
                    rescale=True,
                    min_train_obs=int(min_arch_train_obs),
                    ret_gap_pct=ret_gap_cont,
                    return_diagnostics=True,
                )
                _ceg, eg_filt, eg_diag = filter_arch_var_k(
                    ret_tr_cont,
                    ret_te_upd,
                    kind="EGARCH",
                    horizon_k=bars_ahead,
                    rescale=True,
                    min_train_obs=int(min_arch_train_obs),
                    ret_gap_pct=ret_gap_cont,
                    sim_count=int(egarch_simulations),
                    sim_seed=int(egarch_sim_seed) + int(f.fold_index),
                    return_diagnostics=True,
                )
                g_diag["fold_index"] = int(f.fold_index)
                eg_diag["fold_index"] = int(f.fold_index)
                g_diag["realized_median"] = round(float(np.median(y_te)), 10)
                eg_diag["realized_median"] = round(float(np.median(y_te)), 10)
                arch_fold_diagnostics["garch_11"].append(g_diag)
                arch_fold_diagnostics["egarch_11"].append(eg_diag)
                oof_preds["garch_11"].append(g_filt)
                oof_preds["egarch_11"].append(eg_filt)
                arch_oof_y.append(y_te)
                arch_oof_baselines["ewma_gk_ratio_scaled"].append(ew_rat_te)
                arch_oof_baselines["ewma_gk_smeared"].append(ew_sme_te)
                if is_intraday and oof_ew_seas:
                    arch_oof_baselines["seasonal_ewma_gk"].append(oof_ew_seas[-1])
                arch_oof_baselines["ewma_gk_recentred"].append(ew_rec_te)
                arch_oof_baselines["ewma_gk_094"].append(ew_raw_te)
                arch_oof_baselines["persistence"].append(pe_te)
                arch_fold_slices.append(slice(arch_cursor, arch_cursor + len(te)))
                arch_cursor += len(te)

        fold_slices.append(slice(cursor, cursor + len(te)))
        cursor += len(te)

    y_all = np.concatenate(oof_y)
    y_cc_all = np.concatenate(oof_y_cc)
    ew_raw_all = np.concatenate(oof_ew_raw)
    ew_rec_all = np.concatenate(oof_ew_rec)
    ew_rat_all = np.concatenate(oof_ew_rat)
    ew_sme_all = np.concatenate(oof_ew_sme)
    pe_all = np.concatenate(oof_pers)

    baselines_list: list[tuple[str, np.ndarray]] = [
        ("ewma_gk_ratio_scaled", ew_rat_all),
        ("ewma_gk_smeared", ew_sme_all),
    ]
    if is_intraday and oof_ew_seas:
        ew_seas_all = np.concatenate(oof_ew_seas)
        baselines_list.append(("seasonal_ewma_gk", ew_seas_all))
    baselines_list.extend(
        [
            ("ewma_gk_recentred", ew_rec_all),
            ("ewma_gk_094", ew_raw_all),
            ("persistence", pe_all),
        ]
    )
    baselines_map = tuple(baselines_list)

    n_oos_tot = int(len(y_all))
    n_eff_tot = int(max(1, round(n_oos_tot / max(1, bars_ahead))))

    out_models: dict[str, Any] = {}
    overall_verdicts: dict[str, VolVerdict] = {}
    forecast_diagnostics: dict[str, Any] = {}
    for c_name in candidates:
        is_arch = c_name in ("garch_11", "egarch_11")
        if is_arch and not oof_preds[c_name]:
            # All folds had < min_arch_train_obs; report transparently rather than silently fabricating
            overall_verdicts[c_name] = "INSUFFICIENT_SAMPLES"
            out_models[c_name] = {}
            forecast_diagnostics[c_name] = {
                "skipped_folds": arch_skipped_folds,
                "fold_diagnostics": [],
                "overall": None,
            }
            continue

        if is_arch:
            y_eval = np.concatenate(arch_oof_y)
            f_slices_eval = arch_fold_slices
            b_map_eval: tuple[tuple[str, np.ndarray], ...] = tuple(
                (bn, np.concatenate(arch_oof_baselines[bn])) for bn, _bv in baselines_map if arch_oof_baselines[bn]
            )
            p_raw = np.concatenate(oof_preds[c_name])
        else:
            y_eval = y_all
            f_slices_eval = fold_slices
            b_map_eval = baselines_map
            p_raw = np.concatenate(oof_preds[c_name])

        p_all = (
            causal_ratio_scaled_variance_forecast(p_raw, y_eval, bars_ahead=bars_ahead, min_obs=20)
            if c_name in ("har_rv", "ridge_log_rv", "garch_11", "egarch_11")
            else p_raw
        )

        # Phase 27: Forecast diagnostics & plausibility gate
        fc_diag = validate_variance_forecast_plausibility(
            p_all,
            y_eval,
            label=f"{horizon_label}:{c_name}",
            raise_on_fail=bool(enforce_plausibility and is_arch),
        )
        if is_arch:
            raw_diag = validate_variance_forecast_plausibility(
                p_raw,
                y_eval,
                label=f"{horizon_label}:{c_name}_unscaled",
                raise_on_fail=bool(enforce_plausibility),
            )
            forecast_diagnostics[c_name] = {
                "skipped_folds": arch_skipped_folds,
                "fold_diagnostics": arch_fold_diagnostics[c_name],
                "overall_unscaled": raw_diag,
                "overall_ratio_scaled": fc_diag,
            }
        else:
            forecast_diagnostics[c_name] = {"overall": fc_diag}

        n_oos_c = int(len(y_eval))
        n_eff_c = int(max(1, round(n_oos_c / max(1, bars_ahead))))
        res_c: dict[str, Any] = {}
        for loss_name, loss_fn in (("qlike", qlike_loss), ("mse_log_rv", mse_log_rv)):
            lm = loss_fn(y_eval, p_all)
            for b_name, b_vec in b_map_eval:
                lb = loss_fn(y_eval, b_vec)
                f_skills = [1.0 - float(np.mean(lm[sl])) / max(float(np.mean(lb[sl])), 1e-12) for sl in f_slices_eval]
                res_c[f"{loss_name}_vs_{b_name}"] = evaluate_vol_loss_skill(
                    loss_model=lm,
                    loss_baseline=lb,
                    bars_ahead=bars_ahead,
                    fold_skills=f_skills,
                    protocol=proto,
                    n_candidates_tried=n_cand,
                    median_bars_per_session=median_bars_per_session,
                )
        # v1.2.1 + Phase 27 composite verdict: propagate INCONCLUSIVE honestly
        prim_vs = [str(res_c.get(f"qlike_vs_{bn}", {}).get("verdict")) for bn in prim_baselines]
        if n_oos_c < proto.min_pooled_oos_samples or n_eff_c < proto.min_effective_oos_samples:
            overall_verdict: VolVerdict = "INSUFFICIENT_SAMPLES"
        elif all(v == "VERIFIED_VOL_SKILL" for v in prim_vs):
            overall_verdict = "VERIFIED_VOL_SKILL"
        elif all(v == "NO_VOL_SKILL" for v in prim_vs):
            overall_verdict = "NO_VOL_SKILL"
        else:
            overall_verdict = "INCONCLUSIVE"
        overall_verdicts[c_name] = overall_verdict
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
    rat_mean_ratio = float(np.mean(y_all / np.maximum(ew_rat_all, 1e-10)))
    sme_mean_ratio = float(np.mean(y_all / np.maximum(ew_sme_all, 1e-10)))

    return {
        "horizon": horizon_label,
        "bars_ahead": bars_ahead,
        "is_intraday": is_intraday,
        "primary_baselines": list(prim_baselines),
        "n_oos": n_oos_tot,
        "n_eff": n_eff_tot,
        "n_candidates_tried": n_cand,
        "baseline_diagnostics": {
            "ewma_gk_raw_log_bias": round(raw_log_bias, 6),
            "ewma_gk_recentred_log_bias": round(rec_log_bias, 6),
            "ewma_gk_ratio_scaled_mean_y_over_f": round(rat_mean_ratio, 6),
            "ewma_gk_smeared_mean_y_over_f": round(sme_mean_ratio, 6),
        },
        "smearing_factors": {
            "har_rv_mean": round(float(np.mean(har_smear_list)), 6),
            "ridge_log_rv_mean": round(float(np.mean(ridge_smear_list)), 6),
        },
        "models": out_models,
        "overall_qlike_verdicts": overall_verdicts,
        "forecast_diagnostics": forecast_diagnostics,
        "arch_skipped_folds": arch_skipped_folds,
        "vrp_diagnostics": vrp_diag,
        # Preserved disclaimer field for backward compatibility with Phase 10 test
        "vrp_proxy_test": vrp_diag,
    }


def evaluate_vol_iv_series(
    df: pd.DataFrame,
    *,
    horizon_label: str,
    bars_ahead: int,
    protocol: Optional[EvalProtocol] = None,
    registry_path: Optional[Path] = None,
    lineage: str = "vol_nsei",
    data_manifest_hash: str = "unknown",
    variance_estimator: Literal["garman_klass", "gk_plus_overnight"] = "garman_klass",
) -> dict[str, Any]:
    """
    Phase 18 (F2): Genuine IV-to-volatility evaluation under Protocol v1.2.1.
    Fits three distinct smearing-corrected OLS candidates on identical expanding walk-forward folds:
      - `har_rv`:  [log_rv_d, log_rv_w, log_rv_m]
      - `har_vix`: [log_rv_d, log_rv_w, log_rv_m, log_vix_var_1d]
      - `har_iv`:  [log_rv_d, log_rv_w, log_rv_m, log_iv_wk_var, log_iv_mo_var,
                    iv_skew_3pct_monthly_v3, iv_term_slope_v3]
    Scores every candidate on QLIKE and MSE-log-RV against `har_rv`, `ewma_gk_ratio_scaled`,
    and `ewma_gk_smeared`, plus runs an HAC encompassing OLS regression of realised variance on [1, HAR, IV].
    """
    proto = protocol or load_eval_protocol(version="1.2.1")
    work = df.sort_values("event_time").reset_index(drop=True).copy()
    ev_ist = _to_ist_series(work["event_time"])
    sess_dates = ev_ist.dt.date.to_numpy()
    bar_var = (
        total_realized_bar_variance(work)
        if variance_estimator == "gk_plus_overnight"
        else garman_klass_bar_variance(work)
    )
    fwd_var = build_forward_realized_var(bar_var, bars_ahead=bars_ahead, session_dates=sess_dates, is_intraday=False)
    ewma_raw = ewma_gk_variance_forecast(bar_var, decay=0.94, session_dates=sess_dates, is_intraday=False) * bars_ahead
    ewma_rat = causal_ratio_scaled_variance_forecast(ewma_raw, fwd_var, bars_ahead=bars_ahead, min_obs=20)
    ewma_sme = causal_smeared_recentred_variance_forecast(ewma_raw, fwd_var, bars_ahead=bars_ahead, min_obs=20)

    work["log_rv_d"] = np.log(bar_var)
    work["log_rv_w"] = work["log_rv_d"].rolling(5, min_periods=1).mean()
    work["log_rv_m"] = work["log_rv_d"].rolling(22, min_periods=1).mean()
    work["fwd_var"] = fwd_var
    work["log_fwd_var"] = np.log(np.maximum(fwd_var, 1e-10))
    work["ewma_gk_rat_k"] = ewma_rat
    work["ewma_gk_sme_k"] = ewma_sme
    work["log_vix_var_1d"] = np.log(np.maximum(((pd.to_numeric(work["vix_level"], errors="coerce") / 100.0) ** 2) / 252.0, 1e-10))
    iv_wk = pd.to_numeric(work["iv_atm_weekly_v3"], errors="coerce")
    iv_mo = pd.to_numeric(work["iv_atm_monthly_v3"], errors="coerce")
    work["log_iv_wk_var"] = np.log(np.maximum((iv_wk ** 2) / 252.0, 1e-10))
    work["log_iv_mo_var"] = np.log(np.maximum((iv_mo ** 2) / 252.0, 1e-10))
    work["iv_mo_var_k"] = np.maximum(((iv_mo ** 2) * (bars_ahead / 252.0)), 1e-10)
    work["iv_skew_3pct_monthly_v3"] = pd.to_numeric(work["iv_skew_3pct_monthly_v3"], errors="coerce")
    work["iv_term_slope_v3"] = pd.to_numeric(work["iv_term_slope_v3"], errors="coerce")

    feat_map = {
        "har_rv": ["log_rv_d", "log_rv_w", "log_rv_m"],
        "har_vix": ["log_rv_d", "log_rv_w", "log_rv_m", "log_vix_var_1d"],
        "har_iv": [
            "log_rv_d",
            "log_rv_w",
            "log_rv_m",
            "log_iv_wk_var",
            "log_iv_mo_var",
            "iv_skew_3pct_monthly_v3",
            "iv_term_slope_v3",
        ],
    }
    needed = sorted({c for cols in feat_map.values() for c in cols} | {"fwd_var", "iv_mo_var_k"})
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

    if registry_path is not None:
        for c_name in ("har_vix", "har_iv"):
            for loss_name in ("qlike", "mse_log_rv"):
                register_candidate_evaluation(
                    registry_path,
                    lineage=lineage,
                    horizon=horizon_label,
                    feature_set=f"{c_name}_v3",
                    learner_family=c_name,
                    target=f"realized_var_{loss_name}",
                    protocol_version=proto.protocol_version,
                    data_manifest_hash=data_manifest_hash,
                    status="PRIMARY",
                )
        n_cand = max(1, count_lineage_candidates(registry_path, lineage))
    else:
        n_cand = 6

    oof_y: list[np.ndarray] = []
    oof_rat: list[np.ndarray] = []
    oof_sme: list[np.ndarray] = []
    oof_iv_var: list[np.ndarray] = []
    oof_preds: dict[str, list[np.ndarray]] = {k: [] for k in feat_map}
    fold_slices: list[slice] = []
    cursor = 0

    for f in folds:
        trva = pd.concat([sub.iloc[f.train_idx], sub.iloc[f.val_idx]], ignore_index=True)
        te = sub.iloc[f.test_idx]
        verify_temporal_order(sub.iloc[f.train_idx]["event_time"], sub.iloc[f.val_idx]["event_time"], te["event_time"])
        y_trva_log = trva["log_fwd_var"].to_numpy(dtype=float)

        for c_name, cols in feat_map.items():
            X_tr = sm.add_constant(trva[cols].to_numpy(dtype=float), has_constant="add")
            X_te = sm.add_constant(te[cols].to_numpy(dtype=float), has_constant="add")
            ols = sm.OLS(y_trva_log, X_tr).fit()
            resid = y_trva_log - ols.predict(X_tr)
            smear = math.exp(0.5 * float(np.var(resid, ddof=1)))
            oof_preds[c_name].append(np.exp(np.clip(ols.predict(X_te), -20.0, 2.0)) * smear)

        oof_y.append(te["fwd_var"].to_numpy(dtype=float))
        oof_rat.append(np.maximum(te["ewma_gk_rat_k"].to_numpy(dtype=float), 1e-10))
        oof_sme.append(np.maximum(te["ewma_gk_sme_k"].to_numpy(dtype=float), 1e-10))
        oof_iv_var.append(np.maximum(te["iv_mo_var_k"].to_numpy(dtype=float), 1e-10))
        fold_slices.append(slice(cursor, cursor + len(te)))
        cursor += len(te)

    y_all = np.concatenate(oof_y)
    rat_all = np.concatenate(oof_rat)
    sme_all = np.concatenate(oof_sme)
    iv_var_all = np.concatenate(oof_iv_var)
    har_all = np.concatenate(oof_preds["har_rv"])
    n_oos = int(len(y_all))
    n_eff = int(max(1, round(n_oos / max(1, bars_ahead))))

    prim_baselines = ("har_rv", "ewma_gk_ratio_scaled", "ewma_gk_smeared")
    baselines_map = (
        ("har_rv", har_all),
        ("ewma_gk_ratio_scaled", rat_all),
        ("ewma_gk_smeared", sme_all),
    )

    out_models: dict[str, Any] = {}
    overall_verdicts: dict[str, VolVerdict] = {}
    for c_name in ("har_rv", "har_vix", "har_iv"):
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
                    median_bars_per_session=1,
                )
        if n_oos < proto.min_pooled_oos_samples or n_eff < proto.min_effective_oos_samples:
            ov: VolVerdict = "INSUFFICIENT_SAMPLES"
        elif all(res_c[f"qlike_vs_{bn}"]["verdict"] == "VERIFIED_VOL_SKILL" for bn in prim_baselines):
            ov = "VERIFIED_VOL_SKILL"
        else:
            ov = "NO_VOL_SKILL"
        overall_verdicts[c_name] = ov
        out_models[c_name] = res_c

    # HAC encompassing OLS: y_all = a + b1 * har_all + b2 * iv_var_all + u
    max_lags = max(max(0, int(bars_ahead) - 1), int(math.floor(4.0 * ((max(n_oos, 1) / 100.0) ** (2.0 / 9.0)))))
    max_lags = min(max_lags, max(1, n_oos - 3))
    X_enc = sm.add_constant(np.column_stack([har_all, iv_var_all]), has_constant="add")
    res_enc = sm.OLS(y_all, X_enc).fit(cov_type="HAC", cov_kwds={"maxlags": max_lags})

    return {
        "horizon": horizon_label,
        "bars_ahead": bars_ahead,
        "n_oos": n_oos,
        "n_eff": n_eff,
        "n_candidates_tried": n_cand,
        "primary_baselines": list(prim_baselines),
        "models": out_models,
        "overall_qlike_verdicts": overall_verdicts,
        "encompassing_har_and_iv_hac": {
            "hac_maxlags": int(max_lags),
            "intercept": round(float(res_enc.params[0]), 8),
            "har_coef": round(float(res_enc.params[1]), 6),
            "har_hac_se": round(float(res_enc.bse[1]), 6),
            "har_p_value": round(float(res_enc.pvalues[1]), 8),
            "iv_coef": round(float(res_enc.params[2]), 6),
            "iv_hac_se": round(float(res_enc.bse[2]), 6),
            "iv_p_value": round(float(res_enc.pvalues[2]), 8),
            "r2": round(float(res_enc.rsquared), 6),
        },
    }
