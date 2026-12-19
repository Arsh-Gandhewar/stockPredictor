"""Point-in-time NIFTY 50 breadth, heavyweight contribution, and sector attribution."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, Optional


BreadthStatus = Literal["AVAILABLE", "DEGRADED", "UNAVAILABLE"]


@dataclass(frozen=True)
class ConstituentTickInput:
    symbol: str
    sector: Optional[str]
    return_pct: float
    weight_pct: Optional[float]
    above_ema20: Optional[bool]
    above_vwap: Optional[bool]
    known_at: datetime


@dataclass(frozen=True)
class BreadthMetrics:
    as_of_ist: datetime
    advancing: int
    declining: int
    unchanged: int
    ad_ratio: Optional[float]
    pct_above_ema20: Optional[float]
    pct_above_vwap: Optional[float]
    weighted_return_contribution_pct: Optional[float]
    sector_returns_pct: dict[str, float] = field(default_factory=dict)
    heavyweight_contributions_pct: dict[str, float] = field(default_factory=dict)
    status: BreadthStatus = "UNAVAILABLE"
    coverage_count: int = 0
    expected_count: int = 50


def compute_market_breadth(
    constituents: list[ConstituentTickInput],
    *,
    as_of_ist: datetime,
    expected_count: int = 50,
    max_age_sec: Optional[float] = None,
) -> BreadthMetrics:
    """Compute advancing/declining breadth, sector performance, and heavyweight index pull with freshness status."""
    valid = []
    for c in constituents:
        if c.known_at > as_of_ist:
            continue
        if max_age_sec is not None and (as_of_ist - c.known_at).total_seconds() > max_age_sec:
            continue
        valid.append(c)

    if not valid:
        return BreadthMetrics(
            as_of_ist=as_of_ist,
            advancing=0,
            declining=0,
            unchanged=0,
            ad_ratio=None,
            pct_above_ema20=None,
            pct_above_vwap=None,
            weighted_return_contribution_pct=None,
            status="UNAVAILABLE",
            coverage_count=0,
            expected_count=expected_count,
        )

    adv = sum(1 for c in valid if c.return_pct > 1e-6)
    dec = sum(1 for c in valid if c.return_pct < -1e-6)
    unch = len(valid) - adv - dec
    ad_ratio = (adv / dec) if dec > 0 else (float(adv) if adv > 0 else None)

    ema_vals = [1.0 if c.above_ema20 else 0.0 for c in valid if c.above_ema20 is not None]
    vwap_vals = [1.0 if c.above_vwap else 0.0 for c in valid if c.above_vwap is not None]
    pct_ema20 = (sum(ema_vals) / len(ema_vals)) if ema_vals else None
    pct_vwap = (sum(vwap_vals) / len(vwap_vals)) if vwap_vals else None

    weighted_sum = 0.0
    total_w = 0.0
    hw_contrib: dict[str, float] = {}
    sector_buckets: dict[str, list[float]] = {}
    for c in valid:
        if c.sector:
            sector_buckets.setdefault(c.sector, []).append(c.return_pct)
        if c.weight_pct is not None:
            contrib = (c.weight_pct / 100.0) * c.return_pct
            weighted_sum += contrib
            total_w += c.weight_pct
            hw_contrib[c.symbol] = round(contrib, 5)

    sector_avg = {
        sec: round(sum(vals) / len(vals), 5) for sec, vals in sector_buckets.items() if vals
    }
    status: BreadthStatus = "AVAILABLE" if len(valid) >= max(40, int(expected_count * 0.8)) else "DEGRADED"

    return BreadthMetrics(
        as_of_ist=as_of_ist,
        advancing=adv,
        declining=dec,
        unchanged=unch,
        ad_ratio=round(ad_ratio, 4) if ad_ratio is not None else None,
        pct_above_ema20=round(pct_ema20, 4) if pct_ema20 is not None else None,
        pct_above_vwap=round(pct_vwap, 4) if pct_vwap is not None else None,
        weighted_return_contribution_pct=round(weighted_sum, 5) if total_w > 0 else None,
        sector_returns_pct=sector_avg,
        heavyweight_contributions_pct=hw_contrib,
        status=status,
        coverage_count=len(valid),
        expected_count=expected_count,
    )
