"""Configurable options contract selector evaluating Delta, spread, liquidity, and DTE."""

from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Optional

from nifty_fno.analytics.greeks_pricing import compute_dte_years
from nifty_fno.models.market_records import OptionChainMinuteRecord


@dataclass(frozen=True)
class ContractSelectionConfig:
    min_abs_delta: float = 0.30
    max_abs_delta: float = 0.65
    min_open_interest: int = 10000
    min_volume: int = 1000
    max_spread_pct: float = 0.03
    min_premium: float = 15.0
    min_dte_days: float = 0.2


@dataclass(frozen=True)
class SelectedContract:
    symbol: str
    option_type: Literal["CE", "PE"]
    strike: float
    expiry_date: str
    lot_size: int
    ltp: float
    bid: float
    ask: float
    spread_pct: float
    delta: float
    gamma: float
    theta_daily: float
    vega_1pct: float
    iv: float
    open_interest: int
    volume: int
    dte_days: float
    score: float


def select_option_contract(
    *,
    chain: list[OptionChainMinuteRecord],
    option_type: Literal["CE", "PE"],
    as_of_ist: datetime,
    config: ContractSelectionConfig | None = None,
) -> tuple[Optional[SelectedContract], list[str]]:
    """Select the highest-scoring liquid option contract matching Delta, spread, and DTE filters."""
    cfg = config or ContractSelectionConfig()
    rejection_reasons: list[str] = []
    candidates: list[SelectedContract] = []

    for row in chain:
        if row.option_type != option_type:
            continue
        if row.ltp is None or row.ltp < cfg.min_premium:
            continue
        bid = row.bid if row.bid is not None else round(row.ltp * 0.996, 2)
        ask = row.ask if row.ask is not None else round(row.ltp * 1.004, 2)
        if ask <= 0 or bid <= 0 or ask < bid:
            rejection_reasons.append(f"{int(row.strike)}{option_type}: invalid bid/ask")
            continue
        spread_pct = (ask - bid) / ask
        if spread_pct > cfg.max_spread_pct:
            rejection_reasons.append(f"{int(row.strike)}{option_type}: spread {spread_pct:.2%} > cap")
            continue
        oi = row.open_interest or 0
        vol = row.volume or 0
        if oi < cfg.min_open_interest or vol < cfg.min_volume:
            rejection_reasons.append(f"{int(row.strike)}{option_type}: insufficient OI/volume")
            continue
        if row.delta is None:
            rejection_reasons.append(f"{int(row.strike)}{option_type}: missing delta")
            continue
        abs_d = abs(row.delta)
        if not (cfg.min_abs_delta <= abs_d <= cfg.max_abs_delta):
            continue
        dte_days, _ = compute_dte_years(as_of_ist, row.expiry_date)
        if dte_days < cfg.min_dte_days:
            rejection_reasons.append(f"{int(row.strike)}{option_type}: DTE {dte_days:.2f} < min")
            continue

        # Favor tight spread, target ~0.48 delta balance, and deep volume/OI
        delta_score = 1.0 - abs(abs_d - 0.48)
        spread_score = max(0.0, 1.0 - (spread_pct / cfg.max_spread_pct))
        liq_score = min(1.0, (vol / max(cfg.min_volume * 10, 1)) * 0.5 + (oi / max(cfg.min_open_interest * 10, 1)) * 0.5)
        total_score = 0.45 * spread_score + 0.35 * delta_score + 0.20 * liq_score

        candidates.append(
            SelectedContract(
                symbol=f"{row.underlying}-{row.expiry_date.strftime('%d%b%y').upper()}-{int(row.strike)}-{option_type}",
                option_type=option_type,
                strike=row.strike,
                expiry_date=row.expiry_date.isoformat(),
                lot_size=row.lot_size,
                ltp=row.ltp,
                bid=bid,
                ask=ask,
                spread_pct=round(spread_pct, 5),
                delta=row.delta,
                gamma=row.gamma or 0.0,
                theta_daily=row.theta or 0.0,
                vega_1pct=row.vega or 0.0,
                iv=row.iv or 0.14,
                open_interest=oi,
                volume=vol,
                dte_days=round(dte_days, 3),
                score=round(total_score, 4),
            )
        )

    if not candidates:
        return None, (rejection_reasons[:5] or [f"No {option_type} contract satisfied delta/liquidity rules"])
    best = max(candidates, key=lambda c: c.score)
    return best, []
