"""Tests for Phase 3 Greeks/Black-76/BSM, technicals, option chain, breadth, and causal features."""

from datetime import date, datetime, timedelta
import math
import numpy as np
import pandas as pd
import pytest

from nifty_fno.analytics import (
    CausalFeatureScaler,
    analyze_option_chain,
    benchmark_theoretical_vs_market,
    black76_greeks,
    bsm_greeks,
    build_feature_vector,
    compute_dte_years,
    compute_feature_drift_psi,
    compute_market_breadth,
    compute_option_scenarios,
    compute_range_volatility_estimators,
    compute_technical_indicators,
    solve_implied_volatility,
    verify_deletion_invariance,
)
from nifty_fno.analytics.breadth import ConstituentTickInput
from nifty_fno.models.market_records import OptionChainMinuteRecord
from nifty_fno.models.time_contracts import IST, LookaheadViolationError


def test_black76_and_bsm_put_call_parity_greeks_and_brent_iv() -> None:
    fut = 24850.0
    spot = 24800.0
    strike = 24800.0
    r = 0.065
    q = 0.012
    sigma = 0.145
    t_yr = 7.0 / 365.0

    ce76 = black76_greeks(futures_price=fut, strike=strike, t_years=t_yr, rate=r, sigma=sigma, option_type="CE")
    pe76 = black76_greeks(futures_price=fut, strike=strike, t_years=t_yr, rate=r, sigma=sigma, option_type="PE")
    disc = math.exp(-r * t_yr)
    # Black-76 Put-Call Parity: C - P = e^{-rT} (F - K)
    assert (ce76.theoretical_price - pe76.theoretical_price) == pytest.approx(disc * (fut - strike), abs=1e-8)
    assert 0.0 < ce76.delta < 1.0 and -1.0 < pe76.delta < 0.0
    assert ce76.gamma == pytest.approx(pe76.gamma, abs=1e-10)
    assert ce76.vega_1pct == pytest.approx(pe76.vega_1pct, abs=1e-10)
    assert ce76.theta_daily < 0.0

    # Brent IV recovery round-trip
    iv_ce = solve_implied_volatility(
        market_price=ce76.theoretical_price,
        underlying_price=fut,
        strike=strike,
        t_years=t_yr,
        rate=r,
        option_type="CE",
        model="black76",
    )
    assert iv_ce == pytest.approx(sigma, abs=1e-6)

    # BSM Put-Call Parity: C - P = S*e^{-qT} - K*e^{-rT}
    ce_bsm = bsm_greeks(spot_price=spot, strike=strike, t_years=t_yr, rate=r, dividend_yield=q, sigma=sigma, option_type="CE")
    pe_bsm = bsm_greeks(spot_price=spot, strike=strike, t_years=t_yr, rate=r, dividend_yield=q, sigma=sigma, option_type="PE")
    assert (ce_bsm.theoretical_price - pe_bsm.theoretical_price) == pytest.approx(
        spot * math.exp(-q * t_yr) - strike * math.exp(-r * t_yr), abs=1e-8
    )

    iv_bsm = solve_implied_volatility(
        market_price=pe_bsm.theoretical_price,
        underlying_price=spot,
        strike=strike,
        t_years=t_yr,
        rate=r,
        dividend_yield=q,
        option_type="PE",
        model="bsm",
    )
    assert iv_bsm == pytest.approx(sigma, abs=1e-6)
    # Intrinsic violation returns None cleanly
    assert (
        solve_implied_volatility(
            market_price=1.0,
            underlying_price=25500.0,
            strike=24000.0,
            t_years=t_yr,
            rate=r,
            option_type="CE",
            model="black76",
        )
        is None
    )

    scenarios = compute_option_scenarios(
        entry_price=ce76.theoretical_price,
        underlying_price=fut,
        strike=strike,
        t_years=t_yr,
        rate=r,
        base_iv=sigma,
        option_type="CE",
    )
    assert len(scenarios) == 7 * 3 * 3
    bench = benchmark_theoretical_vs_market(
        market_ltp=ce76.theoretical_price + 2.0,
        market_bid=ce76.theoretical_price + 1.5,
        market_ask=ce76.theoretical_price + 2.5,
        theoretical_price=ce76.theoretical_price,
    )
    assert bench["bid_ask_spread"] == pytest.approx(1.0)
    dte_days, _ = compute_dte_years(datetime(2026, 12, 16, 9, 15, tzinfo=IST), date(2026, 12, 22))
    assert dte_days > 6.0


def _make_synthetic_ohlcv(n: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    base = datetime(2026, 12, 10, 9, 15, tzinfo=IST)
    rows = []
    px = 24600.0
    for i in range(n):
        day_offset = i // 20
        bar_idx = i % 20
        ev = base + timedelta(days=day_offset, minutes=bar_idx * 5)
        kn = ev + timedelta(seconds=2)
        chg = float(rng.normal(2.0, 12.0))
        op = px
        cl = px + chg
        hi = max(op, cl) + float(abs(rng.normal(4.0, 3.0)))
        lo = min(op, cl) - float(abs(rng.normal(4.0, 3.0)))
        px = cl
        rows.append(
            {
                "event_time": ev,
                "known_at": kn,
                "open": op,
                "high": hi,
                "low": lo,
                "close": cl,
                "volume": 50000 + i * 300,
            }
        )
    return pd.DataFrame(rows)


def test_technicals_and_feature_deletion_invariance() -> None:
    df_full = _make_synthetic_ohlcv(80)
    cutoff = datetime(2026, 12, 12, 9, 55, tzinfo=IST)

    # Compute indicators on FULL history (including future day Dec 13) AND on TRIMMED history (<= cutoff)
    ind_full = compute_technical_indicators(df_full)
    ind_trimmed = compute_technical_indicators(df_full[df_full["known_at"] <= cutoff].copy())

    rv_full = compute_range_volatility_estimators(df_full)
    assert {"rv_cc", "rv_parkinson", "rv_garman_klass", "rv_yang_zhang"} <= set(rv_full.columns)

    # Phase 2 Done-When Proof: deleting future data leaves features bitwise identical!
    assert verify_deletion_invariance(
        decision_time=cutoff,
        horizon="15m",
        candles_full=ind_full,
    )
    f_from_full = build_feature_vector(decision_time=cutoff, horizon="15m", candles_df=ind_full)
    f_from_trimmed = build_feature_vector(decision_time=cutoff, horizon="15m", candles_df=ind_trimmed)
    assert f_from_full.feature_hash == f_from_trimmed.feature_hash
    assert f_from_full.features == f_from_trimmed.features

    scaler = CausalFeatureScaler(["rsi_14", "atr_pct", "dist_vwap"]).fit(ind_full.iloc[:40])
    scaled = scaler.transform_row(f_from_full.features)
    assert set(scaled.keys()) == {"rsi_14", "atr_pct", "dist_vwap"}
    psi = compute_feature_drift_psi(ind_full["rsi_14"].iloc[:40], ind_full["rsi_14"].iloc[40:])
    assert psi >= 0.0


def test_option_chain_analyzer_and_breadth() -> None:
    ts = datetime(2026, 12, 16, 10, 0, tzinfo=IST)
    exp = date(2026, 12, 22)
    next_exp = date(2026, 12, 29)
    chain = [
        OptionChainMinuteRecord(
            event_time=ts, known_at=ts, expiry_date=exp, strike=24700, option_type="PE",
            ltp=65.0, open_interest=300000, oi_change=50000, volume=80000, iv=0.145, delta=-0.30, gamma=0.0008,
            spot_price=24805.0, futures_price=24850.0, lot_size=65, source="synthetic_test",
        ),
        OptionChainMinuteRecord(
            event_time=ts, known_at=ts, expiry_date=exp, strike=24800, option_type="CE",
            ltp=140.0, open_interest=400000, oi_change=40000, volume=100000, iv=0.132, delta=0.52, gamma=0.0011,
            spot_price=24805.0, futures_price=24850.0, lot_size=65, source="synthetic_test",
        ),
        OptionChainMinuteRecord(
            event_time=ts, known_at=ts, expiry_date=exp, strike=24800, option_type="PE",
            ltp=120.0, open_interest=450000, oi_change=60000, volume=110000, iv=0.135, delta=-0.48, gamma=0.0011,
            spot_price=24805.0, futures_price=24850.0, lot_size=65, source="synthetic_test",
        ),
        OptionChainMinuteRecord(
            event_time=ts, known_at=ts, expiry_date=exp, strike=24900, option_type="CE",
            ltp=72.0, open_interest=500000, oi_change=-30000, volume=90000, iv=0.128, delta=0.31, gamma=0.0008,
            spot_price=24805.0, futures_price=24850.0, lot_size=65, source="synthetic_test",
        ),
    ]
    next_chain = [
        OptionChainMinuteRecord(
            event_time=ts, known_at=ts, expiry_date=next_exp, strike=24800, option_type="CE",
            ltp=210.0, iv=0.145, spot_price=24805.0, futures_price=24890.0, lot_size=65, source="synthetic_test",
        )
    ]
    analytics = analyze_option_chain(
        chain, as_of_ist=ts, next_expiry_chain=next_chain, underlying_return=0.002
    )
    assert analytics.atm_strike == 24800.0
    assert analytics.atm_straddle_premium == pytest.approx(260.0)
    assert analytics.futures_basis == pytest.approx(45.0)
    assert analytics.top_call_resistance_strike == 24900.0
    assert analytics.top_put_support_strike == 24800.0
    assert analytics.iv_skew_otm is not None and analytics.iv_skew_otm > 0
    assert analytics.iv_term_structure_slope is not None and analytics.iv_term_structure_slope > 0

    # Lookahead rejection if option chain timestamp > as_of_ist
    with pytest.raises(LookaheadViolationError):
        analyze_option_chain(chain, as_of_ist=ts - timedelta(seconds=5))

    breadth = compute_market_breadth(
        [
            ConstituentTickInput("HDFCBANK", "Financials", 0.8, 11.09, True, True, ts),
            ConstituentTickInput("ICICIBANK", "Financials", 0.4, 9.99, True, True, ts),
            ConstituentTickInput("RELIANCE", "Energy", -0.3, 7.65, False, False, ts),
        ],
        as_of_ist=ts,
    )
    assert breadth.advancing == 2 and breadth.declining == 1
    assert breadth.ad_ratio == pytest.approx(2.0)
    assert breadth.pct_above_ema20 == pytest.approx(2.0 / 3.0, abs=1e-4)
