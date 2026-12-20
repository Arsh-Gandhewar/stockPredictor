"""Phase 14 (S2): Per-expiry PCR/max-pain, roll-aware futures & Black-76 settlement IV surface features."""

from __future__ import annotations

from datetime import date
import math
from typing import Any, Literal, Optional

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from nifty_fno.analytics.greeks_pricing import black76_greeks


def invert_black76_iv(
    *,
    price: float,
    forward: float,
    strike: float,
    t_years: float,
    rate: float = 0.065,
    option_type: Literal["CE", "PE"],
    min_tick: float = 0.05,
) -> float:
    """
    Invert European Black-76 implied volatility from daily settlement price via Brent's method.
    Returns NaN when inputs are invalid, below `min_tick`, violating no-arbitrage bounds, or non-convergent.
    """
    if not all(math.isfinite(x) for x in (price, forward, strike, t_years, rate)):
        return float("nan")
    if price < min_tick or forward <= 0.0 or strike <= 0.0 or t_years <= 1.0 / (365.0 * 24.0):
        return float("nan")
    disc = math.exp(-rate * t_years)
    intrinsic = disc * max(0.0, (forward - strike) if option_type == "CE" else (strike - forward))
    upper = disc * (forward if option_type == "CE" else strike)
    if price <= intrinsic + 1e-6 or price >= upper - 1e-6:
        return float("nan")

    def _obj(sigma: float) -> float:
        return black76_greeks(
            futures_price=forward,
            strike=strike,
            t_years=t_years,
            rate=rate,
            sigma=sigma,
            option_type=option_type,
        ).theoretical_price - price

    try:
        lo_val = _obj(1e-4)
        hi_val = _obj(4.0)
        if lo_val * hi_val > 0.0:
            return float("nan")
        return float(brentq(_obj, 1e-4, 4.0, xtol=1e-5, maxiter=80))
    except Exception:
        return float("nan")


def _max_pain_windowed(
    opts_exp: pd.DataFrame,
    *,
    spot_px: float,
    window_pct: float = 0.10,
) -> float:
    if opts_exp.empty or not math.isfinite(spot_px) or spot_px <= 0.0:
        return float("nan")
    lo_k = spot_px * (1.0 - window_pct)
    hi_k = spot_px * (1.0 + window_pct)
    sub = opts_exp[(opts_exp["strike"] >= lo_k) & (opts_exp["strike"] <= hi_k)]
    if sub.empty:
        return float("nan")
    strikes = np.sort(sub["strike"].dropna().astype(float).unique())
    if len(strikes) == 0:
        return float("nan")
    ce = sub[sub["option_type"] == "CE"]
    pe = sub[sub["option_type"] == "PE"]
    ce_k = ce["strike"].to_numpy(dtype=float) if not ce.empty else np.empty(0)
    ce_oi = ce["open_interest"].to_numpy(dtype=float) if not ce.empty else np.empty(0)
    pe_k = pe["strike"].to_numpy(dtype=float) if not pe.empty else np.empty(0)
    pe_oi = pe["open_interest"].to_numpy(dtype=float) if not pe.empty else np.empty(0)

    # Vectorized payout matrix across candidate strikes inside window
    ce_loss = (np.maximum(strikes[:, None] - ce_k[None, :], 0.0) * ce_oi[None, :]).sum(axis=1) if len(ce_k) else np.zeros(len(strikes))
    pe_loss = (np.maximum(pe_k[None, :] - strikes[:, None], 0.0) * pe_oi[None, :]).sum(axis=1) if len(pe_k) else np.zeros(len(strikes))
    return float(strikes[int(np.argmin(ce_loss + pe_loss))])


def _atm_iv_for_expiry(
    opts_exp: pd.DataFrame,
    *,
    forward: float,
    t_years: float,
    rate: float,
    min_tick: float,
) -> float:
    if opts_exp.empty or not math.isfinite(forward) or forward <= 0.0:
        return float("nan")
    strikes = opts_exp["strike"].dropna().astype(float).unique()
    if len(strikes) == 0:
        return float("nan")
    atm_k = float(strikes[int(np.argmin(np.abs(strikes - forward)))])
    ivs: list[float] = []
    for opt_t in ("CE", "PE"):
        row = opts_exp[(opts_exp["strike"] == atm_k) & (opts_exp["option_type"] == opt_t)]
        if row.empty:
            continue
        px = float(row["settlement_price"].iloc[0]) if pd.notna(row["settlement_price"].iloc[0]) else float(row["close"].iloc[0])
        iv = invert_black76_iv(
            price=px,
            forward=forward,
            strike=atm_k,
            t_years=t_years,
            rate=rate,
            option_type=opt_t,  # type: ignore[arg-type]
            min_tick=min_tick,
        )
        if math.isfinite(iv):
            ivs.append(iv)
    return float(np.mean(ivs)) if ivs else float("nan")


def _skew_for_expiry(
    opts_exp: pd.DataFrame,
    *,
    forward: float,
    t_years: float,
    rate: float,
    skew_otm_pct: float,
    min_tick: float,
) -> float:
    if opts_exp.empty or not math.isfinite(forward) or forward <= 0.0:
        return float("nan")
    pe_rows = opts_exp[opts_exp["option_type"] == "PE"]
    ce_rows = opts_exp[opts_exp["option_type"] == "CE"]
    if pe_rows.empty or ce_rows.empty:
        return float("nan")
    target_pe_k = forward * (1.0 - skew_otm_pct)
    target_ce_k = forward * (1.0 + skew_otm_pct)
    pe_k = float(pe_rows["strike"].to_numpy(dtype=float)[int(np.argmin(np.abs(pe_rows["strike"].to_numpy(dtype=float) - target_pe_k)))])
    ce_k = float(ce_rows["strike"].to_numpy(dtype=float)[int(np.argmin(np.abs(ce_rows["strike"].to_numpy(dtype=float) - target_ce_k)))])
    pr = pe_rows[pe_rows["strike"] == pe_k].iloc[0]
    cr = ce_rows[ce_rows["strike"] == ce_k].iloc[0]
    pe_px = float(pr["settlement_price"]) if pd.notna(pr["settlement_price"]) else float(pr["close"])
    ce_px = float(cr["settlement_price"]) if pd.notna(cr["settlement_price"]) else float(cr["close"])
    iv_pe = invert_black76_iv(price=pe_px, forward=forward, strike=pe_k, t_years=t_years, rate=rate, option_type="PE", min_tick=min_tick)
    iv_ce = invert_black76_iv(price=ce_px, forward=forward, strike=ce_k, t_years=t_years, rate=rate, option_type="CE", min_tick=min_tick)
    if math.isfinite(iv_pe) and math.isfinite(iv_ce):
        return float(iv_pe - iv_ce)
    return float("nan")


def _pcr_pair(df_sub: pd.DataFrame) -> tuple[float, float]:
    ce = df_sub[df_sub["option_type"] == "CE"]
    pe = df_sub[df_sub["option_type"] == "PE"]
    ce_oi = float(ce["open_interest"].sum()) if not ce.empty else 0.0
    pe_oi = float(pe["open_interest"].sum()) if not pe.empty else 0.0
    ce_vol = float(ce["contracts_traded"].sum()) if not ce.empty else 0.0
    pe_vol = float(pe["contracts_traded"].sum()) if not pe.empty else 0.0
    pcr_oi = (pe_oi / ce_oi) if ce_oi > 0 else float("nan")
    pcr_vol = (pe_vol / ce_vol) if ce_vol > 0 else float("nan")
    return pcr_oi, pcr_vol


def aggregate_fo_bhavcopy_daily_v2(
    fo_df: pd.DataFrame,
    *,
    spot_close_by_date: dict[date, float],
    risk_free_rate: float = 0.065,
    max_pain_window_pct: float = 0.10,
    atm_pcr_strikes_each_side: int = 5,
    strike_step: float = 50.0,
    skew_otm_pct: float = 0.03,
    min_tick: float = 0.05,
) -> pd.DataFrame:
    """
    Phase 14 rebuild of daily NIFTY F&O microstructure & settlement IV features:
    - Excludes expiring contracts (`expiry_date > trade_date`) for all "nearest" selections.
    - Roll-aware same-contract futures return (`prev_close` else prior day's same-expiry `close`).
    - Exact OI change %: `chg / (oi - chg) * 100`.
    - Per-expiry weekly & monthly PCR (OI & volume), ATM-window PCR (+-5 strikes), windowed max pain (+-10%).
    - Black-76 settle IV: ATM weekly/monthly, +-3% skew, and term slope.
    - Also retains `*_legacy` pooled columns solely for explicit S2 ablation.
    """
    if fo_df is None or fo_df.empty:
        return pd.DataFrame(columns=["trade_date"])

    work = fo_df.copy()
    work["trade_date"] = pd.to_datetime(work["trade_date"]).dt.date
    work["expiry_date"] = pd.to_datetime(work["expiry_date"]).dt.date
    for col in ("strike", "close", "settlement_price", "prev_close", "open_interest", "change_in_oi", "contracts_traded"):
        if col in work.columns:
            work[col] = pd.to_numeric(work[col], errors="coerce")
        else:
            work[col] = np.nan

    prev_fut_close_by_exp: dict[date, float] = {}
    prev_near_fut_exp: Optional[date] = None
    prev_leg_oi: float = float("nan")
    prev_leg_close: float = float("nan")
    out_rows: list[dict[str, Any]] = []

    for td, grp in work.groupby("trade_date", sort=True):
        spot_px = float(spot_close_by_date.get(td, float("nan")))

        # Futures: active contracts strictly > trade_date
        futs_all = grp[grp["instrument_type"] == "FUTIDX"].sort_values("expiry_date")
        futs_active = futs_all[futs_all["expiry_date"] > td].sort_values("expiry_date")

        # Legacy futures (for S2 ablation only)
        leg_fut_close = float(futs_all.iloc[0]["close"]) if not futs_all.empty else float("nan")
        leg_fut_oi = float(futs_all.iloc[0]["open_interest"]) if not futs_all.empty else float("nan")
        leg_fut_oi_chg = float(futs_all.iloc[0]["change_in_oi"]) if not futs_all.empty else float("nan")
        leg_basis = ((leg_fut_close - spot_px) / spot_px * 100.0) if (math.isfinite(leg_fut_close) and math.isfinite(spot_px) and spot_px > 0) else float("nan")
        leg_oi_pct = (leg_fut_oi_chg / max(prev_leg_oi, 1.0) * 100.0) if (math.isfinite(leg_fut_oi_chg) and math.isfinite(prev_leg_oi)) else float("nan")
        leg_fut_ret = ((leg_fut_close / prev_leg_close) - 1.0) if (math.isfinite(leg_fut_close) and math.isfinite(prev_leg_close) and prev_leg_close > 0) else float("nan")
        leg_buildup = float(np.sign(leg_fut_ret) * np.sign(leg_fut_oi_chg)) if (math.isfinite(leg_fut_ret) and math.isfinite(leg_fut_oi_chg)) else float("nan")
        prev_leg_oi = leg_fut_oi
        prev_leg_close = leg_fut_close

        fut_basis = float("nan")
        fut_ret_same = float("nan")
        fut_oi_chg_v2 = float("nan")
        fut_buildup_v2 = float("nan")
        fut_roll_flag = 0.0
        fut_cal_spread = float("nan")
        near_fut_exp: Optional[date] = None
        near_fut_close = float("nan")

        if not futs_active.empty:
            near = futs_active.iloc[0]
            near_fut_exp = near["expiry_date"]
            near_fut_close = float(near["close"])
            near_oi = float(near["open_interest"]) if pd.notna(near["open_interest"]) else float("nan")
            near_oi_chg = float(near["change_in_oi"]) if pd.notna(near["change_in_oi"]) else float("nan")
            if prev_near_fut_exp is not None and near_fut_exp != prev_near_fut_exp:
                fut_roll_flag = 1.0
            if math.isfinite(near_fut_close) and math.isfinite(spot_px) and spot_px > 0:
                fut_basis = (near_fut_close - spot_px) / spot_px * 100.0

            prev_c = float(near["prev_close"]) if (pd.notna(near["prev_close"]) and float(near["prev_close"]) > 0) else prev_fut_close_by_exp.get(near_fut_exp, float("nan"))
            if math.isfinite(near_fut_close) and math.isfinite(prev_c) and prev_c > 0:
                fut_ret_same = (near_fut_close / prev_c - 1.0) * 100.0
            if math.isfinite(near_oi) and math.isfinite(near_oi_chg):
                base_oi = near_oi - near_oi_chg
                if base_oi > 0:
                    fut_oi_chg_v2 = (near_oi_chg / base_oi) * 100.0
            if math.isfinite(fut_ret_same) and math.isfinite(near_oi_chg):
                fut_buildup_v2 = float(np.sign(fut_ret_same) * np.sign(near_oi_chg))
            if len(futs_active) >= 2:
                next_close = float(futs_active.iloc[1]["close"])
                if math.isfinite(next_close) and math.isfinite(near_fut_close) and near_fut_close > 0:
                    fut_cal_spread = (next_close - near_fut_close) / near_fut_close * 100.0
            prev_near_fut_exp = near_fut_exp

        # Options: legacy pooled (for S2 ablation only)
        opts_all = grp[grp["instrument_type"] == "OPTIDX"]
        leg_pcr_oi, leg_pcr_vol = _pcr_pair(opts_all)
        leg_mp = _max_pain_windowed(opts_all, spot_px=spot_px, window_pct=0.50)
        leg_mp_dist = ((leg_mp - spot_px) / spot_px * 100.0) if (math.isfinite(leg_mp) and math.isfinite(spot_px) and spot_px > 0) else float("nan")

        # Options: strictly active expiries (> trade_date)
        opts_active = opts_all[opts_all["expiry_date"] > td]
        opt_exps = sorted(opts_active["expiry_date"].unique().tolist())
        fut_exps = sorted(futs_active["expiry_date"].unique().tolist())

        pcr_oi_wk = pcr_vol_wk = pcr_oi_mo = pcr_vol_mo = pcr_oi_atm_wk = float("nan")
        mp_dist_wk = mp_dist_mo = float("nan")
        iv_atm_wk = iv_atm_mo = iv_skew_3 = iv_term = float("nan")

        if opt_exps:
            wk_exp = opt_exps[0]
            # Nearest monthly expiry matches active nearest monthly futures expiry if present in options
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

            fwd_wk = near_fut_close if math.isfinite(near_fut_close) else spot_px
            # Match monthly future close if available for exact forward price
            mo_fut_row = futs_active[futs_active["expiry_date"] == mo_exp]
            fwd_mo = float(mo_fut_row.iloc[0]["close"]) if not mo_fut_row.empty else fwd_wk
            t_wk = max(1, (wk_exp - td).days) / 365.0
            t_mo = max(1, (mo_exp - td).days) / 365.0

            iv_atm_wk = _atm_iv_for_expiry(opts_wk, forward=fwd_wk, t_years=t_wk, rate=risk_free_rate, min_tick=min_tick)
            iv_atm_mo = _atm_iv_for_expiry(opts_mo, forward=fwd_mo, t_years=t_mo, rate=risk_free_rate, min_tick=min_tick)
            iv_skew_3 = _skew_for_expiry(opts_mo, forward=fwd_mo, t_years=t_mo, rate=risk_free_rate, skew_otm_pct=skew_otm_pct, min_tick=min_tick)
            if math.isfinite(iv_atm_mo) and math.isfinite(iv_atm_wk):
                iv_term = iv_atm_mo - iv_atm_wk

        # Store today's futures closes keyed by expiry for tomorrow's legacy fallback
        for _, f_row in futs_all.iterrows():
            fc_val = float(f_row["close"]) if pd.notna(f_row["close"]) else float("nan")
            if math.isfinite(fc_val) and fc_val > 0:
                prev_fut_close_by_exp[f_row["expiry_date"]] = fc_val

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
                "iv_atm_weekly": iv_atm_wk,
                "iv_atm_monthly": iv_atm_mo,
                "iv_skew_3pct": iv_skew_3,
                "iv_term_slope": iv_term,
                # Legacy ablation columns
                "fut_basis_pct_legacy": leg_basis,
                "fut_oi_chg_pct_legacy": leg_oi_pct,
                "fut_buildup_code_legacy": leg_buildup,
                "pcr_oi_legacy": leg_pcr_oi,
                "pcr_volume_legacy": leg_pcr_vol,
                "max_pain_dist_pct_legacy": leg_mp_dist,
            }
        )
    return pd.DataFrame(out_rows)
