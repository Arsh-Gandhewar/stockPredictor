"""Options Chain Analysis Engine combining OI, price, underlying move, volume, skew & term structure."""

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Literal, Optional

from nifty_fno.models.market_records import OptionChainMinuteRecord
from nifty_fno.models.time_contracts import assert_no_lookahead, ensure_ist


PositioningRegime = Literal[
    "LONG_BUILDUP",
    "SHORT_BUILDUP",
    "SHORT_COVERING",
    "LONG_UNWINDING",
    "NEUTRAL",
]


@dataclass(frozen=True)
class StrikePositioningSummary:
    strike: float
    ce_oi: int
    pe_oi: int
    ce_oi_change: int
    pe_oi_change: int
    ce_volume: int
    pe_volume: int
    ce_iv: Optional[float]
    pe_iv: Optional[float]
    ce_buildup_regime: PositioningRegime
    pe_buildup_regime: PositioningRegime
    volume_anomaly_flag: bool


@dataclass(frozen=True)
class OptionChainAnalytics:
    as_of_ist: datetime
    expiry_date: date
    spot_price: Optional[float]
    futures_price: Optional[float]
    futures_basis: Optional[float]
    futures_basis_pct: Optional[float]
    atm_strike: Optional[float]
    atm_straddle_premium: Optional[float]
    atm_straddle_pct: Optional[float]
    atm_iv: Optional[float]
    total_ce_oi: int
    total_pe_oi: int
    total_ce_oi_change: int
    total_pe_oi_change: int
    pcr_oi: Optional[float]
    pcr_volume: Optional[float]
    pcr_oi_change: Optional[float]
    max_pain_strike: Optional[float]
    top_call_resistance_strike: Optional[float]
    top_put_support_strike: Optional[float]
    iv_skew_otm: Optional[float]
    iv_term_structure_slope: Optional[float]
    net_delta_oi_proxy: float
    net_gamma_oi_proxy: float
    positioning_regime_summary: PositioningRegime
    volume_anomaly_strikes: list[float] = field(default_factory=list)
    strike_ladder: list[StrikePositioningSummary] = field(default_factory=list)


def _classify_price_oi_interaction(
    *,
    option_price_change: float,
    oi_change: int,
    underlying_return: float,
    volume: int,
) -> PositioningRegime:
    """Classify positioning strictly from joint price + OI + underlying + volume, never OI alone."""
    if oi_change == 0 or volume <= 0:
        return "NEUTRAL"
    if oi_change > 0 and option_price_change > 0:
        return "LONG_BUILDUP"
    if oi_change > 0 and option_price_change <= 0:
        return "SHORT_BUILDUP"
    if oi_change < 0 and option_price_change >= 0 and underlying_return != 0.0:
        return "SHORT_COVERING"
    if oi_change < 0 and option_price_change < 0:
        return "LONG_UNWINDING"
    return "NEUTRAL"


def analyze_option_chain(
    chain: list[OptionChainMinuteRecord],
    *,
    as_of_ist: datetime,
    strike_step: int = 50,
    prev_chain: Optional[list[OptionChainMinuteRecord]] = None,
    next_expiry_chain: Optional[list[OptionChainMinuteRecord]] = None,
    underlying_return: float = 0.0,
) -> OptionChainAnalytics:
    """Compute structured option-chain analytics ensuring strict known_at <= as_of_ist."""
    ref_ist = ensure_ist(as_of_ist)
    assert_no_lookahead(chain, ref_ist)
    if prev_chain:
        assert_no_lookahead(prev_chain, ref_ist)
    if next_expiry_chain:
        assert_no_lookahead(next_expiry_chain, ref_ist)

    if not chain:
        raise ValueError("Cannot analyze an empty option chain")

    expiry_date = chain[0].expiry_date
    spot_vals = [r.spot_price for r in chain if r.spot_price is not None]
    fut_vals = [r.futures_price for r in chain if r.futures_price is not None]
    spot = float(spot_vals[0]) if spot_vals else None
    fut = float(fut_vals[0]) if fut_vals else None
    basis = (fut - spot) if (fut is not None and spot is not None) else None
    basis_pct = (basis / spot) if (basis is not None and spot) else None

    by_strike: dict[float, dict[str, OptionChainMinuteRecord]] = {}
    for row in chain:
        by_strike.setdefault(row.strike, {})[row.option_type] = row

    prev_map: dict[tuple[float, str], OptionChainMinuteRecord] = {
        (r.strike, r.option_type): r for r in (prev_chain or [])
    }

    strikes_sorted = sorted(by_strike.keys())
    anchor_px = fut if fut is not None else spot
    atm_strike = (
        float(round(anchor_px / strike_step) * strike_step)
        if anchor_px is not None
        else strikes_sorted[len(strikes_sorted) // 2]
    )
    if atm_strike not in by_strike:
        atm_strike = min(strikes_sorted, key=lambda k: abs(k - atm_strike))

    atm_pair = by_strike.get(atm_strike, {})
    ce_atm = atm_pair.get("CE")
    pe_atm = atm_pair.get("PE")
    atm_straddle = (
        float(ce_atm.ltp + pe_atm.ltp)
        if (ce_atm and pe_atm and ce_atm.ltp is not None and pe_atm.ltp is not None)
        else None
    )
    atm_straddle_pct = (atm_straddle / anchor_px) if (atm_straddle is not None and anchor_px) else None
    ivs_atm = [x.iv for x in (ce_atm, pe_atm) if x and x.iv is not None]
    atm_iv = float(sum(ivs_atm) / len(ivs_atm)) if ivs_atm else None

    total_ce_oi = sum(r.open_interest or 0 for r in chain if r.option_type == "CE")
    total_pe_oi = sum(r.open_interest or 0 for r in chain if r.option_type == "PE")
    total_ce_doi = sum(r.oi_change or 0 for r in chain if r.option_type == "CE")
    total_pe_doi = sum(r.oi_change or 0 for r in chain if r.option_type == "PE")
    total_ce_vol = sum(r.volume or 0 for r in chain if r.option_type == "CE")
    total_pe_vol = sum(r.volume or 0 for r in chain if r.option_type == "PE")

    pcr_oi = (total_pe_oi / total_ce_oi) if total_ce_oi > 0 else None
    pcr_vol = (total_pe_vol / total_ce_vol) if total_ce_vol > 0 else None
    pcr_doi = (total_pe_doi / total_ce_doi) if total_ce_doi != 0 else None

    ce_rows = [r for r in chain if r.option_type == "CE" and (r.open_interest or 0) > 0]
    pe_rows = [r for r in chain if r.option_type == "PE" and (r.open_interest or 0) > 0]
    top_call_res = max(ce_rows, key=lambda r: r.open_interest or 0).strike if ce_rows else None
    top_put_sup = max(pe_rows, key=lambda r: r.open_interest or 0).strike if pe_rows else None

    # Max Pain calculation across chain strikes
    max_pain = None
    if ce_rows or pe_rows:
        best_payout = None
        for settle in strikes_sorted:
            payout = 0.0
            for r in chain:
                oi = float(r.open_interest or 0)
                if oi <= 0:
                    continue
                if r.option_type == "CE":
                    payout += max(0.0, settle - r.strike) * oi
                else:
                    payout += max(0.0, r.strike - settle) * oi
            if best_payout is None or payout < best_payout:
                best_payout = payout
                max_pain = settle

    # OTM Skew: Put IV (ATM - 2 steps) minus Call IV (ATM + 2 steps)
    otm_pe = by_strike.get(atm_strike - 2 * strike_step, {}).get("PE")
    otm_ce = by_strike.get(atm_strike + 2 * strike_step, {}).get("CE")
    iv_skew = (
        float(otm_pe.iv - otm_ce.iv)
        if (otm_pe and otm_ce and otm_pe.iv is not None and otm_ce.iv is not None)
        else None
    )

    # Term Structure Slope: Next Expiry ATM IV - Current Expiry ATM IV
    iv_term_slope = None
    if next_expiry_chain and atm_iv is not None:
        next_atm = [
            r.iv
            for r in next_expiry_chain
            if abs(r.strike - atm_strike) <= strike_step and r.iv is not None
        ]
        if next_atm:
            iv_term_slope = float((sum(next_atm) / len(next_atm)) - atm_iv)

    vols = [float(r.volume or 0) for r in chain if (r.volume or 0) > 0]
    avg_vol = (sum(vols) / len(vols)) if vols else 0.0

    net_delta_oi = 0.0
    net_gamma_oi = 0.0
    ladder: list[StrikePositioningSummary] = []
    anomaly_strikes: list[float] = []
    regime_votes: dict[PositioningRegime, int] = {
        "LONG_BUILDUP": 0,
        "SHORT_BUILDUP": 0,
        "SHORT_COVERING": 0,
        "LONG_UNWINDING": 0,
        "NEUTRAL": 0,
    }

    for k in strikes_sorted:
        pair = by_strike[k]
        ce = pair.get("CE")
        pe = pair.get("PE")
        ce_vol = ce.volume or 0 if ce else 0
        pe_vol = pe.volume or 0 if pe else 0

        if ce and ce.delta is not None and ce.open_interest is not None:
            net_delta_oi += ce.delta * ce.open_interest * ce.lot_size
        if pe and pe.delta is not None and pe.open_interest is not None:
            net_delta_oi += pe.delta * pe.open_interest * pe.lot_size
        if ce and ce.gamma is not None and ce.open_interest is not None:
            net_gamma_oi += ce.gamma * ce.open_interest * ce.lot_size
        if pe and pe.gamma is not None and pe.open_interest is not None:
            net_gamma_oi -= pe.gamma * pe.open_interest * pe.lot_size

        ce_prev = prev_map.get((k, "CE"))
        pe_prev = prev_map.get((k, "PE"))
        ce_d_px = (
            (ce.ltp - ce_prev.ltp)
            if (ce and ce_prev and ce.ltp is not None and ce_prev.ltp is not None)
            else 0.0
        )
        pe_d_px = (
            (pe.ltp - pe_prev.ltp)
            if (pe and pe_prev and pe.ltp is not None and pe_prev.ltp is not None)
            else 0.0
        )

        ce_reg = _classify_price_oi_interaction(
            option_price_change=ce_d_px,
            oi_change=(ce.oi_change or 0) if ce else 0,
            underlying_return=underlying_return,
            volume=ce_vol,
        )
        pe_reg = _classify_price_oi_interaction(
            option_price_change=pe_d_px,
            oi_change=(pe.oi_change or 0) if pe else 0,
            underlying_return=underlying_return,
            volume=pe_vol,
        )
        regime_votes[ce_reg] += 1
        regime_votes[pe_reg] += 1

        vol_anom = avg_vol > 0 and (ce_vol > 2.5 * avg_vol or pe_vol > 2.5 * avg_vol)
        if vol_anom:
            anomaly_strikes.append(k)

        ladder.append(
            StrikePositioningSummary(
                strike=k,
                ce_oi=(ce.open_interest or 0) if ce else 0,
                pe_oi=(pe.open_interest or 0) if pe else 0,
                ce_oi_change=(ce.oi_change or 0) if ce else 0,
                pe_oi_change=(pe.oi_change or 0) if pe else 0,
                ce_volume=ce_vol,
                pe_volume=pe_vol,
                ce_iv=ce.iv if ce else None,
                pe_iv=pe.iv if pe else None,
                ce_buildup_regime=ce_reg,
                pe_buildup_regime=pe_reg,
                volume_anomaly_flag=vol_anom,
            )
        )

    non_neutral = [(k, v) for k, v in regime_votes.items() if k != "NEUTRAL" and v > 0]
    overall_reg = max(non_neutral, key=lambda x: x[1])[0] if non_neutral else "NEUTRAL"

    return OptionChainAnalytics(
        as_of_ist=ref_ist,
        expiry_date=expiry_date,
        spot_price=spot,
        futures_price=fut,
        futures_basis=round(basis, 2) if basis is not None else None,
        futures_basis_pct=round(basis_pct, 5) if basis_pct is not None else None,
        atm_strike=atm_strike,
        atm_straddle_premium=round(atm_straddle, 2) if atm_straddle is not None else None,
        atm_straddle_pct=round(atm_straddle_pct, 5) if atm_straddle_pct is not None else None,
        atm_iv=round(atm_iv, 5) if atm_iv is not None else None,
        total_ce_oi=total_ce_oi,
        total_pe_oi=total_pe_oi,
        total_ce_oi_change=total_ce_doi,
        total_pe_oi_change=total_pe_doi,
        pcr_oi=round(pcr_oi, 4) if pcr_oi is not None else None,
        pcr_volume=round(pcr_vol, 4) if pcr_vol is not None else None,
        pcr_oi_change=round(pcr_doi, 4) if pcr_doi is not None else None,
        max_pain_strike=max_pain,
        top_call_resistance_strike=top_call_res,
        top_put_support_strike=top_put_sup,
        iv_skew_otm=round(iv_skew, 5) if iv_skew is not None else None,
        iv_term_structure_slope=round(iv_term_slope, 5) if iv_term_slope is not None else None,
        net_delta_oi_proxy=round(net_delta_oi, 2),
        net_gamma_oi_proxy=round(net_gamma_oi, 2),
        positioning_regime_summary=overall_reg,
        volume_anomaly_strikes=anomaly_strikes,
        strike_ladder=ladder,
    )
