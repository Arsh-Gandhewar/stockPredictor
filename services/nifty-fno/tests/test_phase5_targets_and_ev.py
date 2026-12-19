"""Phase 5 tests: alternative targets, barrier estimator fail-closed semantics, and true EV math."""

from datetime import date, datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from nifty_fno.analytics.options_chain import analyze_option_chain
from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.ml.model_direction import DirectionForecast
from nifty_fno.ml.model_positioning import PositioningForecast
from nifty_fno.ml.model_premium import BarrierHitEstimate, OptionPremiumPredictor
from nifty_fno.ml.model_regime import RegimeForecast
from nifty_fno.ml.model_volatility import VolatilityForecast
from nifty_fno.ml.targets import (
    build_realized_range_target,
    build_tradeable_move_labels,
    build_triple_barrier_labels,
    estimate_option_breakeven_return,
)
from nifty_fno.models.market_records import OptionChainMinuteRecord
from nifty_fno.models.time_contracts import IST
from nifty_fno.signals import SignalEngine, compute_fno_charges


RULES_DIR = Path(__file__).resolve().parents[1] / "config" / "rules"


def _intraday_two_session_df() -> pd.DataFrame:
    rows = []
    # Session 1: 4 bars
    base1 = datetime(2026, 12, 16, 14, 30, tzinfo=IST)
    prices1 = [
        (24800, 24810, 24790, 24800),
        (24800, 24860, 24750, 24820),  # touches BOTH +0.2% (24849.6) and -0.15% (24762.8) -> SL (-1) wins
        (24820, 24880, 24815, 24870),  # touches UP (+0.2%) only -> +1
        (24870, 24875, 24860, 24865),  # last bar of day -> masked to NaN for intraday
    ]
    for i, (o, h, l, c) in enumerate(prices1):
        ts = base1 + timedelta(minutes=15 * i)
        rows.append({"event_time": ts, "known_at": ts + timedelta(minutes=15), "open": o, "high": h, "low": l, "close": c})
    # Session 2: 2 bars (overnight gap up)
    base2 = datetime(2026, 12, 17, 9, 15, tzinfo=IST)
    for i, (o, h, l, c) in enumerate([(25200, 25220, 25190, 25210), (25210, 25230, 25200, 25220)]):
        ts = base2 + timedelta(minutes=15 * i)
        rows.append({"event_time": ts, "known_at": ts + timedelta(minutes=15), "open": o, "high": h, "low": l, "close": c})
    return pd.DataFrame(rows)


def test_triple_barrier_sl_first_and_session_masking() -> None:
    df = _intraday_two_session_df()
    out = build_triple_barrier_labels(
        df, bars_ahead=1, is_intraday=True, up_barrier_pct=0.002, down_barrier_pct=0.0015
    )
    # Row 0 -> next bar touches both UP & DOWN -> conservative SL (-1) wins
    assert out.loc[0, "tb_label"] == -1.0
    # Row 1 -> next bar touches UP only -> +1
    assert out.loc[1, "tb_label"] == 1.0
    # Row 3 -> crosses IST session boundary -> MUST be NaN
    assert np.isnan(out.loc[3, "tb_label"])


def test_tradeable_move_and_realized_range_session_safe() -> None:
    rules = DatedRuleResolver(RULES_DIR)
    be = estimate_option_breakeven_return(
        as_of_date=date(2026, 12, 16),
        rules=rules,
        underlying_price=24800.0,
        option_premium=140.0,
        abs_delta=0.50,
    )
    # ~Rs 72 round-trip dated charges / 65 qty / 0.5 delta / 24800 spot ~= 8.98e-5 (~2.2 pts)
    assert 0.00005 < be < 0.005

    df = _intraday_two_session_df()
    tm = build_tradeable_move_labels(df, bars_ahead=1, is_intraday=True, breakeven_return_pct=0.001)
    assert tm.loc[1, "tradeable_move"] == 1.0
    assert np.isnan(tm.loc[3, "tradeable_move"])

    rr = build_realized_range_target(df, bars_ahead=1, is_intraday=True)
    assert rr.loc[0, "realized_range_pct"] == pytest.approx((24860 - 24750) / 24800)
    assert np.isnan(rr.loc[3, "realized_range_pct"])


def test_option_premium_predictor_barrier_unavailable_by_default_and_fits_on_paths() -> None:
    pred = OptionPremiumPredictor(min_barrier_samples=30)
    meta0 = pred.get_metadata()
    assert meta0["barrier_estimator_available"] is False
    assert meta0["using_fallback"] is True

    est0 = pred.estimate_barrier_and_quantiles(
        current_premium=140.0,
        forecast_underlying_move_pts=40.0,
        forecast_iv_shift=0.0,
        delta=0.5,
        gamma=0.001,
        theta_daily=-8.0,
        vega_1pct=10.0,
        dte_days=5.0,
        holding_days=0.05,
    )
    assert est0.available is False
    assert est0.p_t1 is None and est0.p_sl is None and est0.p_timeout is None
    assert est0.benchmark_greeks_premium > 140.0

    # Fit on synthetic unit-test option paths to verify classifier + residual quantile plumbing
    rng = np.random.default_rng(7)
    n = 90
    synth = pd.DataFrame(
        {
            "current_premium": rng.uniform(100, 180, n),
            "forecast_underlying_move_pts": rng.normal(0, 60, n),
            "forecast_iv_shift": rng.normal(0, 0.01, n),
            "delta": rng.uniform(0.35, 0.65, n),
            "gamma": rng.uniform(0.0005, 0.002, n),
            "theta_daily": rng.uniform(-14, -4, n),
            "vega_1pct": rng.uniform(6, 14, n),
            "dte_days": rng.uniform(1, 10, n),
            "bid_ask_spread_pct": rng.uniform(0.002, 0.015, n),
            "target_option_return": rng.normal(0.0, 0.12, n),
            "barrier_outcome": rng.choice(["SL", "TIMEOUT", "T1"], size=n),
        }
    )
    pred.fit(synth)
    pred.fit_barrier_model(synth)
    meta1 = pred.get_metadata()
    assert meta1["barrier_estimator_available"] is True
    assert meta1["training_status"] == "FITTED"
    est1 = pred.estimate_barrier_and_quantiles(
        current_premium=140.0,
        forecast_underlying_move_pts=40.0,
        forecast_iv_shift=0.0,
        delta=0.5,
        gamma=0.001,
        theta_daily=-8.0,
        vega_1pct=10.0,
        dte_days=5.0,
        holding_days=0.05,
    )
    assert est1.available is True
    assert est1.p_t1 is not None and est1.p_sl is not None and est1.p_timeout is not None
    assert abs((est1.p_t1 + est1.p_sl + est1.p_timeout) - 1.0) < 0.02
    assert est1.p10_premium is not None and est1.p50_premium is not None and est1.p90_premium is not None
    assert est1.p10_premium <= est1.p50_premium <= est1.p90_premium


def test_signal_engine_ev_uses_statutory_charges_only_without_spread_double_count() -> None:
    rules = DatedRuleResolver(RULES_DIR)
    ts = datetime(2026, 12, 16, 10, 15, tzinfo=IST)
    exp = date(2026, 12, 22)
    chain = [
        OptionChainMinuteRecord(
            event_time=ts,
            known_at=ts,
            expiry_date=exp,
            strike=24800,
            option_type="CE",
            ltp=140.0,
            bid=139.0,
            ask=141.0,  # spread = Rs 2.0
            volume=120000,
            open_interest=350000,
            oi_change=45000,
            iv=0.135,
            delta=0.52,
            gamma=0.0012,
            theta=-9.5,
            vega=11.0,
            spot_price=24810.0,
            futures_price=24850.0,
            lot_size=65,
            source="replay",
        )
    ]
    ana = analyze_option_chain(chain, as_of_ist=ts, underlying_return=0.003)
    eng = SignalEngine(rules=rules)
    est = BarrierHitEstimate(
        available=True,
        p_t1=0.60,
        p_sl=0.25,
        p_timeout=0.15,
        p10_premium=110.0,
        p50_premium=148.0,
        p90_premium=192.0,
        benchmark_greeks_premium=145.0,
        timeout_exit_premium=143.0,
        source="verified_unit_test_fixture",
    )
    sig = eng.generate_signal(
        prediction_id="p-ev",
        decision_time=ts,
        horizon="15m",
        underlying_price=24810.0,
        direction=DirectionForecast("15m", "lightgbm", prob_up=0.66, prob_down=0.14, prob_sideways=0.20, expected_return=0.0045, expected_range_pct=0.008),
        volatility=VolatilityForecast(0.14, 0.142, 0.138, 0.004, 0.008, 0.014, 0.14, "NEUTRAL", 0.15),
        regime=RegimeForecast("BULLISH_TRENDING", 0.74, 0, 0, 0.5, 0.75),
        positioning=PositioningForecast(0.62, "ACCUMULATION", False, 0.8),
        chain=chain,
        chain_analytics=ana,
        model_version="15m-v2",
        feature_hash="abc",
        skill_verdict="VERIFIED_SKILL",
        barrier_estimate=est,
        live_oos_n=260,
        live_oos_bss_ci_low=0.02,
    )
    assert sig.action == "BUY_CE"
    assert sig.expected_value_inr is not None and sig.expected_value_inr > 0
    # Recompute exact statutory charges without slippage bps (no spread double-count)
    c_t1 = compute_fno_charges(as_of_date=ts.date(), rules=rules, instrument_kind="OPTIDX", lots=1, entry_price=141.0, exit_price=sig.target_1 or 141.0, slippage_bps_per_side=0.0, lot_size_override=65)
    c_sl = compute_fno_charges(as_of_date=ts.date(), rules=rules, instrument_kind="OPTIDX", lots=1, entry_price=141.0, exit_price=sig.stop_loss or 141.0, slippage_bps_per_side=0.0, lot_size_override=65)
    c_to = compute_fno_charges(as_of_date=ts.date(), rules=rules, instrument_kind="OPTIDX", lots=1, entry_price=141.0, exit_price=141.0, slippage_bps_per_side=0.0, lot_size_override=65)
    exp_chg = 0.60 * c_t1.total_charges_only_inr + 0.25 * c_sl.total_charges_only_inr + 0.15 * c_to.total_charges_only_inr
    assert sig.estimated_costs_inr == pytest.approx(exp_chg, abs=0.05)

    # Large prob_std_error must pull EV lower bound <= 0 and block the signal
    uncertain = BarrierHitEstimate(
        available=True,
        p_t1=0.60,
        p_sl=0.25,
        p_timeout=0.15,
        p10_premium=110.0,
        p50_premium=148.0,
        p90_premium=192.0,
        benchmark_greeks_premium=145.0,
        timeout_exit_premium=143.0,
        prob_std_error=0.20,
        source="verified_unit_test_fixture",
    )
    sig_unc = eng.generate_signal(
        prediction_id="p-ev-unc",
        decision_time=ts,
        horizon="15m",
        underlying_price=24810.0,
        direction=DirectionForecast("15m", "lightgbm", prob_up=0.66, prob_down=0.14, prob_sideways=0.20, expected_return=0.0045, expected_range_pct=0.008),
        volatility=VolatilityForecast(0.14, 0.142, 0.138, 0.004, 0.008, 0.014, 0.14, "NEUTRAL", 0.15),
        regime=RegimeForecast("BULLISH_TRENDING", 0.74, 0, 0, 0.5, 0.75),
        positioning=PositioningForecast(0.62, "ACCUMULATION", False, 0.8),
        chain=chain,
        chain_analytics=ana,
        model_version="15m-v2",
        feature_hash="abc",
        skill_verdict="VERIFIED_SKILL",
        barrier_estimate=uncertain,
        live_oos_n=260,
        live_oos_bss_ci_low=0.02,
    )
    assert sig_unc.action == "NO_TRADE"
