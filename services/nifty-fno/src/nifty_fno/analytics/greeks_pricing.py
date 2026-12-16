"""European BSM & Black-76 option pricing, Brent IV solver, Greeks, and scenario matrices."""

from dataclasses import dataclass
from datetime import date, datetime
import math
from typing import Literal, Optional
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from nifty_fno.models.time_contracts import IST, combine_ist, ensure_ist


PricingModelKind = Literal["black76", "bsm"]


@dataclass(frozen=True)
class OptionGreeksResult:
    model: PricingModelKind
    option_type: Literal["CE", "PE"]
    theoretical_price: float
    delta: float
    gamma: float
    theta_daily: float
    vega_1pct: float
    rho_1pct: float
    moneyness_ratio: float
    log_moneyness: float
    moneyness_label: Literal["ITM", "ATM", "OTM"]
    dte_days: float


@dataclass(frozen=True)
class ScenarioPoint:
    spot_shift_pct: float
    iv_shift_abs: float
    hours_elapsed: float
    projected_underlying: float
    projected_iv: float
    projected_price: float
    pnl_per_unit: float
    pnl_pct: float


def compute_dte_years(
    as_of_ist: datetime,
    expiry_date: date,
    *,
    expiry_close_ist: str = "15:30:00",
) -> tuple[float, float]:
    """Return exact (dte_days, time_to_expiry_years) floored at 1 trading minute."""
    now = ensure_ist(as_of_ist)
    exp_dt = combine_ist(expiry_date, expiry_close_ist)
    remaining_sec = max(60.0, (exp_dt - now).total_seconds())
    dte_days = remaining_sec / 86400.0
    t_years = remaining_sec / (365.0 * 86400.0)
    return dte_days, t_years


def _classify_moneyness(forward_or_spot: float, strike: float, opt_type: Literal["CE", "PE"]) -> Literal["ITM", "ATM", "OTM"]:
    if abs(forward_or_spot - strike) / max(forward_or_spot, 1e-9) <= 0.0025:
        return "ATM"
    if opt_type == "CE":
        return "ITM" if forward_or_spot > strike else "OTM"
    return "ITM" if forward_or_spot < strike else "OTM"


def black76_greeks(
    *,
    futures_price: float,
    strike: float,
    t_years: float,
    rate: float,
    sigma: float,
    option_type: Literal["CE", "PE"],
) -> OptionGreeksResult:
    """Compute exact European Black-76 price and analytical Greeks on index futures."""
    if futures_price <= 0 or strike <= 0:
        raise ValueError("Futures price and strike must be positive")
    t_eff = max(t_years, 1.0 / (365.0 * 1440.0))
    sig = max(sigma, 1e-4)
    sqrt_t = math.sqrt(t_eff)
    disc = math.exp(-rate * t_eff)

    d1 = (math.log(futures_price / strike) + 0.5 * sig * sig * t_eff) / (sig * sqrt_t)
    d2 = d1 - sig * sqrt_t
    pdf_d1 = float(norm.pdf(d1))

    if option_type == "CE":
        n_d1 = float(norm.cdf(d1))
        n_d2 = float(norm.cdf(d2))
        price = disc * (futures_price * n_d1 - strike * n_d2)
        delta = disc * n_d1
        theta_ann = -(disc * futures_price * pdf_d1 * sig) / (2.0 * sqrt_t) + rate * disc * (
            futures_price * n_d1 - strike * n_d2
        )
        rho_ann = -t_eff * price
    else:
        n_neg_d1 = float(norm.cdf(-d1))
        n_neg_d2 = float(norm.cdf(-d2))
        price = disc * (strike * n_neg_d2 - futures_price * n_neg_d1)
        delta = -disc * n_neg_d1
        theta_ann = -(disc * futures_price * pdf_d1 * sig) / (2.0 * sqrt_t) + rate * disc * (
            strike * n_neg_d2 - futures_price * n_neg_d1
        )
        rho_ann = -t_eff * price

    gamma = disc * pdf_d1 / (futures_price * sig * sqrt_t)
    vega_1pct = disc * futures_price * pdf_d1 * sqrt_t * 0.01

    return OptionGreeksResult(
        model="black76",
        option_type=option_type,
        theoretical_price=float(price),
        delta=float(delta),
        gamma=float(gamma),
        theta_daily=float(theta_ann / 365.0),
        vega_1pct=float(vega_1pct),
        rho_1pct=float(rho_ann * 0.01),
        moneyness_ratio=float(futures_price / strike),
        log_moneyness=float(math.log(futures_price / strike)),
        moneyness_label=_classify_moneyness(futures_price, strike, option_type),
        dte_days=float(t_eff * 365.0),
    )


def bsm_greeks(
    *,
    spot_price: float,
    strike: float,
    t_years: float,
    rate: float,
    dividend_yield: float,
    sigma: float,
    option_type: Literal["CE", "PE"],
) -> OptionGreeksResult:
    """Compute European Black-Scholes-Merton price and Greeks with continuous dividend carry."""
    if spot_price <= 0 or strike <= 0:
        raise ValueError("Spot price and strike must be positive")
    t_eff = max(t_years, 1.0 / (365.0 * 1440.0))
    sig = max(sigma, 1e-4)
    sqrt_t = math.sqrt(t_eff)
    disc_r = math.exp(-rate * t_eff)
    disc_q = math.exp(-dividend_yield * t_eff)

    d1 = (
        math.log(spot_price / strike) + (rate - dividend_yield + 0.5 * sig * sig) * t_eff
    ) / (sig * sqrt_t)
    d2 = d1 - sig * sqrt_t
    pdf_d1 = float(norm.pdf(d1))

    if option_type == "CE":
        price = spot_price * disc_q * float(norm.cdf(d1)) - strike * disc_r * float(norm.cdf(d2))
        delta = disc_q * float(norm.cdf(d1))
        theta_ann = (
            -(spot_price * disc_q * pdf_d1 * sig) / (2.0 * sqrt_t)
            - rate * strike * disc_r * float(norm.cdf(d2))
            + dividend_yield * spot_price * disc_q * float(norm.cdf(d1))
        )
        rho_ann = strike * t_eff * disc_r * float(norm.cdf(d2))
    else:
        price = strike * disc_r * float(norm.cdf(-d2)) - spot_price * disc_q * float(norm.cdf(-d1))
        delta = -disc_q * float(norm.cdf(-d1))
        theta_ann = (
            -(spot_price * disc_q * pdf_d1 * sig) / (2.0 * sqrt_t)
            + rate * strike * disc_r * float(norm.cdf(-d2))
            - dividend_yield * spot_price * disc_q * float(norm.cdf(-d1))
        )
        rho_ann = -strike * t_eff * disc_r * float(norm.cdf(-d2))

    gamma = disc_q * pdf_d1 / (spot_price * sig * sqrt_t)
    vega_1pct = spot_price * disc_q * pdf_d1 * sqrt_t * 0.01

    return OptionGreeksResult(
        model="bsm",
        option_type=option_type,
        theoretical_price=float(price),
        delta=float(delta),
        gamma=float(gamma),
        theta_daily=float(theta_ann / 365.0),
        vega_1pct=float(vega_1pct),
        rho_1pct=float(rho_ann * 0.01),
        moneyness_ratio=float(spot_price / strike),
        log_moneyness=float(math.log(spot_price / strike)),
        moneyness_label=_classify_moneyness(spot_price, strike, option_type),
        dte_days=float(t_eff * 365.0),
    )


def solve_implied_volatility(
    *,
    market_price: float,
    underlying_price: float,
    strike: float,
    t_years: float,
    rate: float,
    option_type: Literal["CE", "PE"],
    model: PricingModelKind = "black76",
    dividend_yield: float = 0.012,
) -> Optional[float]:
    """Invert European option price for annualized IV using Brent's method with bounds check."""
    if market_price <= 0 or underlying_price <= 0 or strike <= 0 or t_years <= 0:
        return None
    disc_r = math.exp(-rate * t_years)
    if model == "black76":
        intrinsic = disc_r * max(
            0.0, (underlying_price - strike) if option_type == "CE" else (strike - underlying_price)
        )
        upper = disc_r * (underlying_price if option_type == "CE" else strike)
    else:
        disc_q = math.exp(-dividend_yield * t_years)
        intrinsic = max(
            0.0,
            (underlying_price * disc_q - strike * disc_r)
            if option_type == "CE"
            else (strike * disc_r - underlying_price * disc_q),
        )
        upper = underlying_price * disc_q if option_type == "CE" else strike * disc_r

    if market_price <= intrinsic + 1e-6 or market_price >= upper - 1e-6:
        return None

    def obj(sig: float) -> float:
        if model == "black76":
            px = black76_greeks(
                futures_price=underlying_price,
                strike=strike,
                t_years=t_years,
                rate=rate,
                sigma=sig,
                option_type=option_type,
            ).theoretical_price
        else:
            px = bsm_greeks(
                spot_price=underlying_price,
                strike=strike,
                t_years=t_years,
                rate=rate,
                dividend_yield=dividend_yield,
                sigma=sig,
                option_type=option_type,
            ).theoretical_price
        return px - market_price

    try:
        f_low = obj(1e-4)
        f_high = obj(5.0)
        if f_low * f_high > 0:
            return None
        return float(brentq(obj, 1e-4, 5.0, xtol=1e-7, maxiter=100))
    except (ValueError, RuntimeError):
        return None


def compute_option_scenarios(
    *,
    entry_price: float,
    underlying_price: float,
    strike: float,
    t_years: float,
    rate: float,
    base_iv: float,
    option_type: Literal["CE", "PE"],
    spot_shifts_pct: tuple[float, ...] = (-0.02, -0.01, -0.005, 0.0, 0.005, 0.01, 0.02),
    iv_shifts_abs: tuple[float, ...] = (-0.02, 0.0, 0.02),
    hours_elapsed_list: tuple[float, ...] = (0.0, 4.0, 24.0),
    model: PricingModelKind = "black76",
    dividend_yield: float = 0.012,
) -> list[ScenarioPoint]:
    """Generate joint underlying/IV/time-decay option premium scenario matrix."""
    out: list[ScenarioPoint] = []
    for hrs in hours_elapsed_list:
        t_rem = max(1.0 / (365.0 * 1440.0), t_years - hrs / (365.0 * 24.0))
        for iv_d in iv_shifts_abs:
            proj_iv = max(0.03, base_iv + iv_d)
            for s_d in spot_shifts_pct:
                proj_u = underlying_price * (1.0 + s_d)
                if model == "black76":
                    px = black76_greeks(
                        futures_price=proj_u,
                        strike=strike,
                        t_years=t_rem,
                        rate=rate,
                        sigma=proj_iv,
                        option_type=option_type,
                    ).theoretical_price
                else:
                    px = bsm_greeks(
                        spot_price=proj_u,
                        strike=strike,
                        t_years=t_rem,
                        rate=rate,
                        dividend_yield=dividend_yield,
                        sigma=proj_iv,
                        option_type=option_type,
                    ).theoretical_price
                pnl = px - entry_price
                out.append(
                    ScenarioPoint(
                        spot_shift_pct=s_d,
                        iv_shift_abs=iv_d,
                        hours_elapsed=hrs,
                        projected_underlying=round(proj_u, 2),
                        projected_iv=round(proj_iv, 4),
                        projected_price=round(px, 2),
                        pnl_per_unit=round(pnl, 2),
                        pnl_pct=round(pnl / max(entry_price, 1e-6), 4),
                    )
                )
    return out


def benchmark_theoretical_vs_market(
    *,
    market_ltp: float,
    market_bid: Optional[float],
    market_ask: Optional[float],
    theoretical_price: float,
) -> dict[str, Optional[float]]:
    """Quantify model pricing basis relative to live quotes and bid/ask spread."""
    mid = (market_bid + market_ask) / 2.0 if (market_bid is not None and market_ask is not None) else market_ltp
    spread = (market_ask - market_bid) if (market_bid is not None and market_ask is not None) else None
    return {
        "market_mid": round(mid, 2),
        "theoretical_price": round(theoretical_price, 2),
        "theoretical_minus_market": round(theoretical_price - mid, 2),
        "bid_ask_spread": round(spread, 2) if spread is not None else None,
        "rel_mispricing_pct": round((theoretical_price - mid) / max(mid, 1e-6), 4),
    }
