"""Phase 18 (F2): Per-expiry put-call-parity forward & guard-railed IV/skew/term-slope features (v3)."""

from __future__ import annotations

from datetime import date
import math
from typing import Any, Literal, Optional

import numpy as np
import pandas as pd

from nifty_fno.ml.daily_fno_features_v2 import (
    _max_pain_windowed,
    _pcr_pair,
    invert_black76_iv,
)


def _opt_price_value(row: pd.Series) -> float:
    sp = row.get("settlement_price")
    cl = row.get("close")
    if pd.notna(sp) and float(sp) > 0:
        return float(sp)
    if pd.notna(cl) and float(cl) > 0:
        return float(cl)
    return float("nan")


def infer_per_expiry_forward_pcp(
    opts_exp: pd.DataFrame,
    *,
    t_years: float,
    rate: float = 0.065,
    spot_close: float = float("nan"),
    dividend_yield: float = 0.012,
    min_pair_contracts_traded: int = 1,
    parity_strikes_each_side: int = 2,
    parity_residual_tol_pct: float = 0.005,
) -> tuple[float, str]:
    """
    Infer the exact per-expiry forward price from put-call parity across traded strike pairs:
        F_i = K_i + exp(r * T) * (C_i - P_i)
    centered at K* = argmin |C_i - P_i|, averaged over K* +- `parity_strikes_each_side` adjacent pairs.
    Returns `(nan, "rejected_parity_residual")` if pair dispersion exceeds `parity_residual_tol_pct * ref_spot`.
    Falls back to documented cost-of-carry `S * exp((r - q) * T)` only when no traded pair exists.
    """
    if opts_exp is None or opts_exp.empty or t_years <= 0.0 or not math.isfinite(rate):
        return float("nan"), "invalid_input"

    ce = opts_exp[(opts_exp["option_type"] == "CE") & (opts_exp["contracts_traded"] >= min_pair_contracts_traded)].copy()
    pe = opts_exp[(opts_exp["option_type"] == "PE") & (opts_exp["contracts_traded"] >= min_pair_contracts_traded)].copy()
    if ce.empty or pe.empty:
        if math.isfinite(spot_close) and spot_close > 0.0:
            return float(spot_close * math.exp((rate - dividend_yield) * t_years)), "cost_of_carry_fallback"
        return float("nan"), "no_pairs"

    ce["px"] = np.where(ce["settlement_price"].notna() & (ce["settlement_price"] > 0), ce["settlement_price"], ce["close"])
    pe["px"] = np.where(pe["settlement_price"].notna() & (pe["settlement_price"] > 0), pe["settlement_price"], pe["close"])
    ce = ce[np.isfinite(ce["px"]) & (ce["px"] > 0)][["strike", "px"]].drop_duplicates("strike")
    pe = pe[np.isfinite(pe["px"]) & (pe["px"] > 0)][["strike", "px"]].drop_duplicates("strike")
    pairs = ce.merge(pe, on="strike", suffixes=("_ce", "_pe")).sort_values("strike").reset_index(drop=True)
    if pairs.empty:
        if math.isfinite(spot_close) and spot_close > 0.0:
            return float(spot_close * math.exp((rate - dividend_yield) * t_years)), "cost_of_carry_fallback"
        return float("nan"), "no_pairs"

    abs_diff = np.abs(pairs["px_ce"].to_numpy(dtype=float) - pairs["px_pe"].to_numpy(dtype=float))
    star_idx = int(np.argmin(abs_diff))
    lo = max(0, star_idx - int(parity_strikes_each_side))
    hi = min(len(pairs), star_idx + int(parity_strikes_each_side) + 1)
    win = pairs.iloc[lo:hi]

    k_arr = win["strike"].to_numpy(dtype=float)
    f_arr = k_arr + math.exp(rate * t_years) * (win["px_ce"].to_numpy(dtype=float) - win["px_pe"].to_numpy(dtype=float))
    ref = float(spot_close) if (math.isfinite(spot_close) and spot_close > 0.0) else float(np.median(f_arr))
    if len(f_arr) >= 2 and (float(np.max(f_arr)) - float(np.min(f_arr))) > parity_residual_tol_pct * ref:
        return float("nan"), "rejected_parity_residual"
    f_est = float(np.mean(f_arr))
    if not math.isfinite(f_est) or f_est <= 0.0:
        return float("nan"), "rejected_parity_residual"
    return f_est, "pcp"


def _atm_iv_v3(
    opts_exp: pd.DataFrame,
    *,
    forward: float,
    t_years: float,
    rate: float,
    min_tick: float,
    min_iv_option_price_inr: float,
) -> float:
    if opts_exp.empty or not math.isfinite(forward) or forward <= 0.0:
        return float("nan")
    strikes = opts_exp["strike"].dropna().astype(float).unique()
    if len(strikes) == 0:
        return float("nan")
    atm_k = float(strikes[int(np.argmin(np.abs(strikes - forward)))])
    ivs: list[float] = []
    min_px = max(float(min_tick), float(min_iv_option_price_inr))
    for opt_t in ("CE", "PE"):
        row = opts_exp[(opts_exp["strike"] == atm_k) & (opts_exp["option_type"] == opt_t)]
        if row.empty:
            continue
        px = _opt_price_value(row.iloc[0])
        if not math.isfinite(px) or px < min_px:
            continue
        iv = invert_black76_iv(
            price=px,
            forward=forward,
            strike=atm_k,
            t_years=t_years,
            rate=rate,
            option_type=opt_t,  # type: ignore[arg-type]
            min_tick=min_px,
        )
        if math.isfinite(iv):
            ivs.append(iv)
    return float(np.mean(ivs)) if ivs else float("nan")


def _skew_v3(
    opts_exp: pd.DataFrame,
    *,
    forward: float,
    t_years: float,
    rate: float,
    skew_otm_pct: float,
    min_tick: float,
    min_iv_option_price_inr: float,
) -> float:
    if opts_exp.empty or not math.isfinite(forward) or forward <= 0.0:
        return float("nan")
    pe_rows = opts_exp[opts_exp["option_type"] == "PE"]
    ce_rows = opts_exp[opts_exp["option_type"] == "CE"]
    if pe_rows.empty or ce_rows.empty:
        return float("nan")
    target_pe_k = forward * (1.0 - skew_otm_pct)
    target_ce_k = forward * (1.0 + skew_otm_pct)
    pe_ks = pe_rows["strike"].to_numpy(dtype=float)
    ce_ks = ce_rows["strike"].to_numpy(dtype=float)
    pe_k = float(pe_ks[int(np.argmin(np.abs(pe_ks - target_pe_k)))])
    ce_k = float(ce_ks[int(np.argmin(np.abs(ce_ks - target_ce_k)))])
    pr = pe_rows[pe_rows["strike"] == pe_k].iloc[0]
    cr = ce_rows[ce_rows["strike"] == ce_k].iloc[0]
    pe_px = _opt_price_value(pr)
    ce_px = _opt_price_value(cr)
    min_px = max(float(min_tick), float(min_iv_option_price_inr))
    if not (math.isfinite(pe_px) and math.isfinite(ce_px) and pe_px >= min_px and ce_px >= min_px):
        return float("nan")
    iv_pe = invert_black76_iv(price=pe_px, forward=forward, strike=pe_k, t_years=t_years, rate=rate, option_type="PE", min_tick=min_px)
    iv_ce = invert_black76_iv(price=ce_px, forward=forward, strike=ce_k, t_years=t_years, rate=rate, option_type="CE", min_tick=min_px)
    if math.isfinite(iv_pe) and math.isfinite(iv_ce):
        return float(iv_pe - iv_ce)
    return float("nan")


def aggregate_fo_bhavcopy_daily_v3(
    fo_df: pd.DataFrame,
    *,
    spot_close_by_date: dict[date, float],
    risk_free_rate: float = 0.065,
    dividend_yield: float = 0.012,
    max_pain_window_pct: float = 0.10,
    atm_pcr_strikes_each_side: int = 5,
    strike_step: float = 50.0,
    skew_otm_pct: float = 0.03,
    min_tick: float = 0.05,
    min_iv_option_price_inr: float = 0.50,
    min_pair_contracts_traded: int = 1,
    parity_strikes_each_side: int = 2,
    parity_residual_tol_pct: float = 0.005,
) -> pd.DataFrame:
    """Build v3 daily F&O + per-expiry put-call-parity IV surface features (F2 fix)."""
    if fo_df is None or fo_df.empty:
        return pd.DataFrame(columns=["trade_date"])

    work = fo_df.copy()
    work["trade_date"] = pd.to_datetime(work["trade_date"]).dt.date
    work["expiry_date"] = pd.to_datetime(work["expiry_date"]).dt.date
    for col in ("strike", "close", "settlement_price", "prev_close", "open_interest", "change_in_oi", "contracts_traded"):
        work[col] = pd.to_numeric(work[col], errors="coerce") if col in work.columns else np.nan

    prev_fut_close_by_exp: dict[date, float] = {}
    prev_near_fut_exp: Optional[date] = None
    out_rows: list[dict[str, Any]] = []

    for td, grp in work.groupby("trade_date", sort=True):
        spot_px = float(spot_close_by_date.get(td, float("nan")))
        futs_all = grp[grp["instrument_type"] == "FUTIDX"].sort_values("expiry_date")
        futs_active = futs_all[futs_all["expiry_date"] > td].sort_values("expiry_date")

        fut_basis = fut_ret_same = fut_oi_chg_v2 = fut_buildup_v2 = fut_cal_spread = float("nan")
        fut_roll_flag = 0.0
        if not futs_active.empty:
            near = futs_active.iloc[0]
            near_exp = near["expiry_date"]
            near_close = float(near["close"])
            near_oi = float(near["open_interest"]) if pd.notna(near["open_interest"]) else float("nan")
            near_oi_chg = float(near["change_in_oi"]) if pd.notna(near["change_in_oi"]) else float("nan")
            if prev_near_fut_exp is not None and near_exp != prev_near_fut_exp:
                fut_roll_flag = 1.0
            if math.isfinite(near_close) and math.isfinite(spot_px) and spot_px > 0:
                fut_basis = (near_close - spot_px) / spot_px * 100.0
            prev_c = float(near["prev_close"]) if (pd.notna(near["prev_close"]) and float(near["prev_close"]) > 0) else prev_fut_close_by_exp.get(near_exp, float("nan"))
            if math.isfinite(near_close) and math.isfinite(prev_c) and prev_c > 0:
                fut_ret_same = (near_close / prev_c - 1.0) * 100.0
            if math.isfinite(near_oi) and math.isfinite(near_oi_chg) and (near_oi - near_oi_chg) > 0:
                fut_oi_chg_v2 = (near_oi_chg / (near_oi - near_oi_chg)) * 100.0
            if math.isfinite(fut_ret_same) and math.isfinite(near_oi_chg):
                fut_buildup_v2 = float(np.sign(fut_ret_same) * np.sign(near_oi_chg))
            if len(futs_active) >= 2:
                next_c = float(futs_active.iloc[1]["close"])
                if math.isfinite(next_c) and math.isfinite(near_close) and near_close > 0:
                    fut_cal_spread = (next_c - near_close) / near_close * 100.0
            prev_near_fut_exp = near_exp

        opts_active = grp[(grp["instrument_type"] == "OPTIDX") & (grp["expiry_date"] > td)]
        opt_exps = sorted(opts_active["expiry_date"].unique().tolist())
        fut_exps = sorted(futs_active["expiry_date"].unique().tolist())

        pcr_oi_wk = pcr_vol_wk = pcr_oi_mo = pcr_vol_mo = pcr_oi_atm_wk = float("nan")
        mp_dist_wk = mp_dist_mo = float("nan")
        iv_atm_wk = iv_atm_mo = iv_skew_wk = iv_skew_mo = iv_term = float("nan")
        fwd_wk_src = fwd_mo_src = "missing"
        fwd_wk_val = fwd_mo_val = float("nan")

        if opt_exps:
            wk_exp = opt_exps[0]
            mo_exp = next((e for e in fut_exps if e in opt_exps), opt_exps[-1])
            opts_wk = opts_active[opts_active["expiry_date"] == wk_exp]
            opts_mo = opts_active[opts_active["expiry_date"] == mo_exp]

            pcr_oi_wk, pcr_vol_wk = _pcr_pair(opts_wk)
            pcr_oi_mo, pcr_vol_mo = _pcr_pair(opts_mo)
            if math.isfinite(spot_px) and spot_px > 0:
                atm_center = round(spot_px / strike_step) * strike_step
                half_win = atm_pcr_strikes_each_side * strike_step
                atm_sub = opts_wk[(opts_wk["strike"] >= atm_center - half_win) & (opts_wk["strike"] <= atm_center + half_win)]
                pcr_oi_atm_wk, _ = _pcr_pair(atm_sub)
                mp_wk = _max_pain_windowed(opts_wk, spot_px=spot_px, window_pct=max_pain_window_pct)
                mp_mo = _max_pain_windowed(opts_mo, spot_px=spot_px, window_pct=max_pain_window_pct)
                if math.isfinite(mp_wk):
                    mp_dist_wk = (mp_wk - spot_px) / spot_px * 100.0
                if math.isfinite(mp_mo):
                    mp_dist_mo = (mp_mo - spot_px) / spot_px * 100.0

            t_wk = max(1, (wk_exp - td).days) / 365.0
            t_mo = max(1, (mo_exp - td).days) / 365.0
            fwd_wk_val, fwd_wk_src = infer_per_expiry_forward_pcp(
                opts_wk,
                t_years=t_wk,
                rate=risk_free_rate,
                spot_close=spot_px,
                dividend_yield=dividend_yield,
                min_pair_contracts_traded=min_pair_contracts_traded,
                parity_strikes_each_side=parity_strikes_each_side,
                parity_residual_tol_pct=parity_residual_tol_pct,
            )
            fwd_mo_val, fwd_mo_src = infer_per_expiry_forward_pcp(
                opts_mo,
                t_years=t_mo,
                rate=risk_free_rate,
                spot_close=spot_px,
                dividend_yield=dividend_yield,
                min_pair_contracts_traded=min_pair_contracts_traded,
                parity_strikes_each_side=parity_strikes_each_side,
                parity_residual_tol_pct=parity_residual_tol_pct,
            )

            iv_atm_wk = _atm_iv_v3(opts_wk, forward=fwd_wk_val, t_years=t_wk, rate=risk_free_rate, min_tick=min_tick, min_iv_option_price_inr=min_iv_option_price_inr)
            iv_atm_mo = _atm_iv_v3(opts_mo, forward=fwd_mo_val, t_years=t_mo, rate=risk_free_rate, min_tick=min_tick, min_iv_option_price_inr=min_iv_option_price_inr)
            iv_skew_wk = _skew_v3(opts_wk, forward=fwd_wk_val, t_years=t_wk, rate=risk_free_rate, skew_otm_pct=skew_otm_pct, min_tick=min_tick, min_iv_option_price_inr=min_iv_option_price_inr)
            iv_skew_mo = _skew_v3(opts_mo, forward=fwd_mo_val, t_years=t_mo, rate=risk_free_rate, skew_otm_pct=skew_otm_pct, min_tick=min_tick, min_iv_option_price_inr=min_iv_option_price_inr)
            if math.isfinite(iv_atm_mo) and math.isfinite(iv_atm_wk):
                iv_term = iv_atm_mo - iv_atm_wk

        for row_f in futs_all.itertuples(index=False):
            fc = getattr(row_f, "close", float("nan"))
            if pd.notna(fc) and float(fc) > 0:
                prev_fut_close_by_exp[row_f.expiry_date] = float(fc)

        out_rows.append(
            {
                "trade_date": td,
                "fut_basis_pct": fut_basis,
                "fut_ret_same_contract_pct": fut_ret_same,
                "fut_oi_chg_pct_v2": fut_oi_chg_v2,
                "fut_buildup_code_v2": fut_buildup_v2,
                "fut_roll_flag": fut_roll_flag,
                "fut_calendar_spread_pct": fut_cal_spread,
                "pcr_oi_weekly": pcr_oi_wk,
                "pcr_vol_weekly": pcr_vol_wk,
                "pcr_oi_monthly": pcr_oi_mo,
                "pcr_vol_monthly": pcr_vol_mo,
                "pcr_oi_atm_win_weekly": pcr_oi_atm_wk,
                "max_pain_dist_pct_weekly": mp_dist_wk,
                "max_pain_dist_pct_monthly": mp_dist_mo,
                "fwd_pcp_weekly_v3": fwd_wk_val,
                "fwd_pcp_monthly_v3": fwd_mo_val,
                "fwd_source_weekly_v3": fwd_wk_src,
                "fwd_source_monthly_v3": fwd_mo_src,
                "iv_atm_weekly_v3": iv_atm_wk,
                "iv_atm_monthly_v3": iv_atm_mo,
                "iv_skew_3pct_weekly_v3": iv_skew_wk,
                "iv_skew_3pct_monthly_v3": iv_skew_mo,
                "iv_term_slope_v3": iv_term,
            }
        )

    return pd.DataFrame(out_rows)
