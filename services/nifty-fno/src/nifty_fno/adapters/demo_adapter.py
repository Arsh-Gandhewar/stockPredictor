"""Explicitly labelled DEMO MODE adapter (strictly tagged `is_demo=True`, never presented as live)."""

from datetime import date, datetime
import math
from typing import Optional
import numpy as np
from scipy.stats import norm

from nifty_fno.adapters.base import MarketDataAdapter
from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.models.market_records import (
    FuturesTickRecord,
    GlobalCueRecord,
    IndiaVixRecord,
    OptionChainMinuteRecord,
)
from nifty_fno.models.time_contracts import IST, ensure_ist


def _black76_demo_price(fut: float, strike: float, t_yr: float, r: float, sigma: float, opt_type: str) -> tuple[float, float, float, float, float]:
    t_eff = max(t_yr, 1.0 / (252.0 * 375.0))
    sqrt_t = math.sqrt(t_eff)
    disc = math.exp(-r * t_eff)
    d1 = (math.log(fut / strike) + 0.5 * sigma * sigma * t_eff) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    pdf = float(norm.pdf(d1))
    if opt_type == "CE":
        px = disc * (fut * float(norm.cdf(d1)) - strike * float(norm.cdf(d2)))
        delta = disc * float(norm.cdf(d1))
    else:
        px = disc * (strike * float(norm.cdf(-d2)) - fut * float(norm.cdf(-d1)))
        delta = -disc * float(norm.cdf(-d1))
    gamma = disc * pdf / (fut * sigma * sqrt_t)
    vega = disc * fut * pdf * sqrt_t * 0.01
    theta = (-(disc * fut * pdf * sigma) / (2.0 * sqrt_t)) / 365.0
    return max(0.05, round(px, 2)), round(delta, 4), round(gamma, 6), round(theta, 4), round(vega, 4)


class DemoMarketDataAdapter(MarketDataAdapter):
    """Deterministic DEMO MODE generator for offline development; all rows tagged DEMO_MODE_SYNTHETIC."""

    def __init__(self, rules: DatedRuleResolver, seed: int = 42, base_spot: float = 24820.0) -> None:
        self.rules = rules
        self._rng = np.random.default_rng(seed)
        self._step = 0
        self._spot = base_spot
        self._vix = 13.6

    @property
    def adapter_name(self) -> str:
        return "demo_mode"

    def step_tick(self, as_of: Optional[datetime] = None) -> datetime:
        self._step += 1
        shock = float(self._rng.normal(0.0, 4.5))
        self._spot = round(self._spot + shock, 2)
        self._vix = round(float(np.clip(self._vix + self._rng.normal(0.0, 0.04), 10.5, 28.0)), 2)
        return ensure_ist(as_of) if as_of else datetime.now(tz=IST)

    def fetch_futures_quote(self, expiry_date: date, as_of: Optional[datetime] = None) -> FuturesTickRecord:
        ts = ensure_ist(as_of) if as_of else datetime.now(tz=IST)
        basis = 48.0 + 0.02 * (expiry_date - ts.date()).days
        fut = round(self._spot + basis, 2)
        return FuturesTickRecord(
            event_time=ts,
            known_at=ts,
            underlying="NIFTY",
            trading_symbol=f"DEMO-NIFTY-{expiry_date.strftime('%d%b%y').upper()}-FUT",
            expiry_date=expiry_date,
            ltp=fut,
            open=round(fut - 12.0, 2),
            high=round(fut + 18.0, 2),
            low=round(fut - 22.0, 2),
            close=fut,
            volume=15000 + self._step * 250,
            open_interest=11200000 + self._step * 1500,
            spot_price=self._spot,
            india_vix=self._vix,
            source="DEMO_MODE_SYNTHETIC",
        )

    def fetch_option_chain(
        self,
        expiry_date: date,
        as_of: Optional[datetime] = None,
    ) -> list[OptionChainMinuteRecord]:
        ts = ensure_ist(as_of) if as_of else datetime.now(tz=IST)
        lot_rule = self.rules.get_lot_size_rule(expiry_date)
        step = lot_rule.strike_step
        atm = round(self._spot / step) * step
        fut = self._spot + 48.0
        dte_days = max(1, (expiry_date - ts.date()).days)
        t_yr = dte_days / 365.0
        r = 0.065

        records: list[OptionChainMinuteRecord] = []
        for offset in range(-8, 9):
            strike = float(atm + offset * step)
            moneyness = (strike - fut) / fut
            iv_smile = max(0.08, (self._vix / 100.0) - 0.18 * moneyness + 0.85 * (moneyness ** 2))
            for opt_type in ("CE", "PE"):
                ltp, delta, gamma, theta, vega = _black76_demo_price(fut, strike, t_yr, r, iv_smile, opt_type)
                spread = max(0.10, round(ltp * 0.004, 2))
                oi_base = int(max(350000, 5200000 * math.exp(-0.000003 * ((strike - atm) ** 2))))
                records.append(
                    OptionChainMinuteRecord(
                        event_time=ts,
                        known_at=ts,
                        underlying="NIFTY",
                        expiry_date=expiry_date,
                        strike=strike,
                        option_type=opt_type,  # type: ignore[arg-type]
                        ltp=ltp,
                        bid=max(0.05, round(ltp - spread / 2.0, 2)),
                        ask=round(ltp + spread / 2.0, 2),
                        volume=int(oi_base * 0.03),
                        open_interest=oi_base,
                        oi_change=int((offset % 3 - 1) * 45000 + self._step * 500),
                        iv=round(iv_smile, 4),
                        delta=delta,
                        gamma=gamma,
                        theta=theta,
                        vega=vega,
                        spot_price=self._spot,
                        futures_price=round(fut, 2),
                        lot_size=lot_rule.lot_size,
                        source="DEMO_MODE_SYNTHETIC",
                    )
                )
        return records

    def fetch_vix(self, as_of: Optional[datetime] = None) -> Optional[IndiaVixRecord]:
        ts = ensure_ist(as_of) if as_of else datetime.now(tz=IST)
        return IndiaVixRecord(
            event_time=ts,
            known_at=ts,
            trade_date=ts.date(),
            open=13.5,
            high=max(13.5, self._vix + 0.1),
            low=min(13.5, self._vix - 0.1),
            close=self._vix,
            prev_close=13.45,
            source="DEMO_MODE_SYNTHETIC",
        )

    def check_gift_nifty(self, as_of: Optional[datetime] = None) -> GlobalCueRecord:
        ts = ensure_ist(as_of) if as_of else datetime.now(tz=IST)
        return GlobalCueRecord(
            event_time=ts,
            known_at=ts,
            symbol="GIFTNIFTY",
            asset_class="gift_nifty",
            status="DEGRADED",
            close=round(self._spot + 42.0, 2),
            prev_close=round(self._spot + 12.0, 2),
            source="DEMO_MODE_SYNTHETIC",
            unavailable_reason="DEMO_MODE synthetic quote only",
        )
