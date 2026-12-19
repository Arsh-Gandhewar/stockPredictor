"""Tests for Phase 5/6 dated F&O charges, signal generation, paper risk gates, and option backtesting."""

from datetime import date, datetime, timedelta
from pathlib import Path
import pytest

from nifty_fno.analytics.options_chain import analyze_option_chain
from nifty_fno.backtest import HistoricalOptionBar, OptionsBacktestEngine, SimulatedOptionSignal
from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.ml.model_direction import DirectionForecast
from nifty_fno.ml.model_positioning import PositioningForecast
from nifty_fno.ml.model_premium import BarrierHitEstimate
from nifty_fno.ml.model_regime import RegimeForecast
from nifty_fno.ml.model_volatility import VolatilityForecast
from nifty_fno.models.market_records import OptionChainMinuteRecord
from nifty_fno.models.time_contracts import IST
from nifty_fno.paper import PaperTradingLedger, RiskLimitBlockedError, RiskPolicy
from nifty_fno.signals import SignalEngine, compute_fno_charges


RULES_DIR = Path(__file__).resolve().parents[1] / "config" / "rules"


@pytest.fixture
def rules() -> DatedRuleResolver:
    return DatedRuleResolver(RULES_DIR)


def test_hand_calculated_options_and_futures_charges_match_dated_config(rules: DatedRuleResolver) -> None:
    # Hand calculation for 1 lot (65 units) on 2026-12-16:
    # Buy option @ 100.0 -> buy_val = 6500.0
    # Sell option @ 120.0 -> sell_val = 7800.0; total_val = 14300.0
    # Brokerage = 2 * 20 = 40.0
    # STT (0.15% sell premium) = 7800 * 0.0015 = 11.70
    # Exchange Tx (0.03553%) = 14300 * 0.0003553 = 5.08079
    # SEBI (0.0001%) = 14300 * 0.000001 = 0.0143
    # Stamp Duty (0.003% buy) = 6500 * 0.00003 = 0.195
    # GST = 18% * (40.0 + 5.08079 + 0.0143) = 8.1171162
    # Slippage (2 bps/side) = 14300 * 0.0002 = 2.86
    chg = compute_fno_charges(
        as_of_date=date(2026, 12, 16),
        rules=rules,
        instrument_kind="OPTIDX",
        lots=1,
        entry_price=100.0,
        exit_price=120.0,
    )
    assert chg.quantity == 65
    assert chg.stt_inr == pytest.approx(11.70, abs=1e-6)
    assert chg.exchange_tx_inr == pytest.approx(5.08079, abs=1e-6)
    assert chg.sebi_fee_inr == pytest.approx(0.0143, abs=1e-6)
    assert chg.stamp_duty_inr == pytest.approx(0.195, abs=1e-6)
    assert chg.gst_inr == pytest.approx(8.117116, abs=1e-5)
    assert chg.slippage_inr == pytest.approx(2.86, abs=1e-6)
    expected_charges_only = 40.0 + 11.70 + 5.08079 + 0.0143 + 0.195 + 8.1171162
    assert chg.total_charges_only_inr == pytest.approx(expected_charges_only, abs=1e-4)

    # Futures STT on 2026-12-16: 0.05% sell turnover
    fut_chg = compute_fno_charges(
        as_of_date=date(2026, 12, 16),
        rules=rules,
        instrument_kind="FUTIDX",
        lots=1,
        entry_price=24800.0,
        exit_price=24900.0,
    )
    assert fut_chg.stt_inr == pytest.approx(24900.0 * 65 * 0.0005, abs=1e-4)


def test_signal_engine_generates_buy_ce_and_enforces_no_trade_gates(rules: DatedRuleResolver) -> None:
    ts = datetime(2026, 12, 16, 10, 15, tzinfo=IST)
    exp = date(2026, 12, 22)
    chain = [
        OptionChainMinuteRecord(
            event_time=ts, known_at=ts, expiry_date=exp, strike=24800, option_type="CE",
            ltp=140.0, bid=139.5, ask=140.5, volume=120000, open_interest=350000, oi_change=45000,
            iv=0.135, delta=0.52, gamma=0.0012, theta=-9.5, vega=11.0,
            spot_price=24810.0, futures_price=24850.0, lot_size=65, source="replay",
        ),
        OptionChainMinuteRecord(
            event_time=ts, known_at=ts, expiry_date=exp, strike=24800, option_type="PE",
            ltp=122.0, bid=121.5, ask=122.5, volume=100000, open_interest=380000, oi_change=35000,
            iv=0.138, delta=-0.48, gamma=0.0012, theta=-9.0, vega=11.0,
            spot_price=24810.0, futures_price=24850.0, lot_size=65, source="replay",
        ),
    ]
    analytics = analyze_option_chain(chain, as_of_ist=ts, underlying_return=0.003)
    engine = SignalEngine(rules=rules)

    dir_bull = DirectionForecast("15m", "lightgbm", prob_up=0.66, prob_down=0.14, prob_sideways=0.20, expected_return=0.0045, expected_range_pct=0.008)
    vol_fc = VolatilityForecast(0.14, 0.142, 0.138, 0.004, 0.008, 0.014, 0.14, "NEUTRAL", 0.15)
    reg_fc = RegimeForecast("BULLISH_TRENDING", 0.74, 0, 0, 0.5, 0.75)
    pos_fc = PositioningForecast(0.62, "ACCUMULATION", False, 0.8)

    verified_barrier = BarrierHitEstimate(
        available=True,
        p_t1=0.58,
        p_sl=0.27,
        p_timeout=0.15,
        p10_premium=112.0,
        p50_premium=146.0,
        p90_premium=188.0,
        benchmark_greeks_premium=144.0,
        timeout_exit_premium=143.0,
        source="verified_unit_test_fixture",
    )

    sig = engine.generate_signal(
        prediction_id="pred-1",
        decision_time=ts,
        horizon="15m",
        underlying_price=24810.0,
        direction=dir_bull,
        volatility=vol_fc,
        regime=reg_fc,
        positioning=pos_fc,
        chain=chain,
        chain_analytics=analytics,
        model_version="15m-ens-v1",
        feature_hash="abc123",
        skill_verdict="VERIFIED_SKILL",
        barrier_estimate=verified_barrier,
        live_oos_n=260,
        live_oos_bss_ci_low=0.02,
    )
    assert sig.action == "BUY_CE"
    assert sig.entry_high == pytest.approx(140.5)
    assert sig.stop_loss is not None and sig.target_1 is not None and sig.target_2 is not None
    assert sig.stop_loss < sig.entry_high < sig.target_1 < sig.target_2
    assert sig.expected_net_return > 0
    assert sig.expected_value_inr is not None and sig.expected_value_inr > 0
    assert sig.prob_target_before_sl == pytest.approx(0.58)

    # NO_SKILL, missing barrier estimator, negative EV, and operational breakers MUST fail closed to NO_TRADE
    neg_ev_barrier = BarrierHitEstimate(
        available=True,
        p_t1=0.20,
        p_sl=0.65,
        p_timeout=0.15,
        p10_premium=100.0,
        p50_premium=125.0,
        p90_premium=155.0,
        benchmark_greeks_premium=135.0,
        timeout_exit_premium=130.0,
        source="verified_unit_test_fixture",
    )
    for flag_kw in (
        {"data_is_stale": True, "skill_verdict": "VERIFIED_SKILL", "barrier_estimate": verified_barrier, "live_oos_n": 260, "live_oos_bss_ci_low": 0.02},
        {"feed_disconnected": True, "skill_verdict": "VERIFIED_SKILL", "barrier_estimate": verified_barrier, "live_oos_n": 260, "live_oos_bss_ci_low": 0.02},
        {"calibration_degraded": True, "skill_verdict": "VERIFIED_SKILL", "barrier_estimate": verified_barrier, "live_oos_n": 260, "live_oos_bss_ci_low": 0.02},
        {"skill_verdict": "NO_SKILL", "barrier_estimate": verified_barrier, "live_oos_n": 260, "live_oos_bss_ci_low": 0.02},
        {"skill_verdict": "VERIFIED_SKILL", "barrier_estimate": None, "live_oos_n": 260, "live_oos_bss_ci_low": 0.02},
        {"skill_verdict": "VERIFIED_SKILL", "barrier_estimate": neg_ev_barrier, "live_oos_n": 260, "live_oos_bss_ci_low": 0.02},
    ):
        blocked = engine.generate_signal(
            prediction_id="pred-blk",
            decision_time=ts,
            horizon="15m",
            underlying_price=24810.0,
            direction=dir_bull,
            volatility=vol_fc,
            regime=reg_fc,
            positioning=pos_fc,
            chain=chain,
            chain_analytics=analytics,
            model_version="15m-ens-v1",
            feature_hash="abc123",
            **flag_kw,
        )
        assert blocked.action == "NO_TRADE"


def test_paper_ledger_risk_limits_gap_stress_and_kill_switch(rules: DatedRuleResolver) -> None:
    ledger = PaperTradingLedger(
        rules=rules,
        policy=RiskPolicy(
            initial_capital_inr=500000.0,
            max_risk_per_trade_pct=0.015,  # max 7500 risk
            max_capital_per_trade_pct=0.20,
            max_daily_loss_pct=0.03,       # max 15000 daily loss
            max_3pct_gap_loss_pct=0.04,
            max_5pct_gap_loss_pct=0.06,
        ),
    )
    ts = datetime(2026, 12, 16, 10, 0, tzinfo=IST)

    # 1. Valid trade opens within risk & gap stress caps
    pos = ledger.open_paper_trade(
        opened_at=ts,
        instrument="NIFTY-22DEC26-24800-CE",
        instrument_kind="OPTIDX",
        entry_price=140.0,
        stop_loss=112.0,
        target_1=180.0,
        delta=0.52,
        underlying_price=24800.0,
    )
    assert pos.lot_size == 65
    assert pos.lots >= 1

    # 2. Oversized lots fail 5% gap stress check
    with pytest.raises(RiskLimitBlockedError, match="gap stress"):
        ledger.open_paper_trade(
            opened_at=ts,
            instrument="NIFTY-22DEC26-24800-CE",
            instrument_kind="OPTIDX",
            entry_price=140.0,
            stop_loss=112.0,
            target_1=180.0,
            delta=0.52,
            underlying_price=24800.0,
            lots=10,
        )

    # 3. Daily loss limit blocks subsequent trades
    ledger.daily_realized_pnl[ts.date()] = -16000.0
    with pytest.raises(RiskLimitBlockedError, match="Daily loss limit"):
        ledger.open_paper_trade(
            opened_at=ts,
            instrument="NIFTY-22DEC26-24800-CE",
            instrument_kind="OPTIDX",
            entry_price=140.0,
            stop_loss=112.0,
            target_1=180.0,
            delta=0.52,
            underlying_price=24800.0,
        )

    # 4. Kill switch blocks unconditionally
    ledger.daily_realized_pnl[ts.date()] = 0.0
    ledger.activate_kill_switch("Manual calibration breach")
    with pytest.raises(RiskLimitBlockedError, match="Kill switch"):
        ledger.open_paper_trade(
            opened_at=ts,
            instrument="NIFTY-22DEC26-24800-CE",
            instrument_kind="OPTIDX",
            entry_price=140.0,
            stop_loss=112.0,
            target_1=180.0,
            delta=0.52,
            underlying_price=24800.0,
        )


def test_backtest_engine_ask_bid_and_conservative_intrabar_conflict(rules: DatedRuleResolver) -> None:
    engine = OptionsBacktestEngine(rules=rules)
    t0 = datetime(2026, 12, 16, 10, 0, tzinfo=IST)
    exp = date(2026, 12, 22)

    # Trade 1: Winning hit of target_1 at bid, paying ask at entry
    sig_win = SimulatedOptionSignal(
        signal_id="s-win",
        decision_time=t0,
        horizon="15m",
        instrument="NIFTY-22DEC26-24800-CE",
        expiry_date=exp,
        lots=1,
        stop_loss=80.0,
        target_1=130.0,
        max_hold_bars=3,
        regime="BULLISH_TRENDING",
        predicted_dir_prob=0.62,
        bars_after_entry=[
            HistoricalOptionBar(t0 + timedelta(minutes=5), t0 + timedelta(minutes=5), 99.0, 115.0, 95.0, 112.0, 100.0, 116.0, 96.0, 113.0),
            HistoricalOptionBar(t0 + timedelta(minutes=10), t0 + timedelta(minutes=10), 112.0, 134.0, 110.0, 131.0, 113.0, 135.0, 111.0, 132.0),
        ],
    )
    # Trade 2: Same bar hits BOTH stop_loss (75 <= 80) AND target_1 (135 >= 130) -> MUST resolve conservatively to STOP_LOSS
    sig_conflict = SimulatedOptionSignal(
        signal_id="s-conflict",
        decision_time=t0 + timedelta(minutes=30),
        horizon="15m",
        instrument="NIFTY-22DEC26-24800-CE",
        expiry_date=exp,
        lots=1,
        stop_loss=80.0,
        target_1=130.0,
        max_hold_bars=3,
        regime="HIGH_VOLATILITY",
        predicted_dir_prob=0.58,
        bars_after_entry=[
            HistoricalOptionBar(t0 + timedelta(minutes=35), t0 + timedelta(minutes=35), 99.0, 135.0, 75.0, 125.0, 100.0, 136.0, 76.0, 126.0),
        ],
    )

    rep = engine.run([sig_win, sig_conflict])
    assert rep.trades_count == 2
    t_win, t_conf = rep.trades[0], rep.trades[1]
    assert t_win.exit_reason == "TARGET_1"
    assert t_win.entry_price_ask == 100.0 and t_win.exit_price_bid == 130.0
    assert t_win.net_pnl_inr == pytest.approx((130.0 - 100.0) * 65 - t_win.charges_only_inr - t_win.slippage_inr, abs=1e-2)
    assert t_conf.exit_reason == "STOP_LOSS"
    assert t_conf.net_pnl_inr < 0
    assert "post_2026_12_07_cas_vwap" in rep.by_rule_period
