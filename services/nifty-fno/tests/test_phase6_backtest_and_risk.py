"""Phase 6 tests: 4 backtest modes, PIT checks, Sharpe/Sortino/DTE/delta buckets, and hardened paper risk controls."""

from datetime import date, datetime, timedelta
from pathlib import Path
import pytest

from nifty_fno.backtest import HistoricalOptionBar, OptionsBacktestEngine, SimulatedOptionSignal
from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.models.time_contracts import IST
from nifty_fno.paper import PaperTradingLedger, RiskLimitBlockedError, RiskPolicy


RULES_DIR = Path(__file__).resolve().parents[1] / "config" / "rules"


def test_backtest_modes_pit_guard_sharpe_sortino_and_dte_delta_buckets() -> None:
    rules = DatedRuleResolver(RULES_DIR)
    eng = OptionsBacktestEngine(rules=rules, initial_capital_inr=500000.0)
    t0 = datetime(2026, 12, 16, 10, 0, tzinfo=IST)
    exp = date(2026, 12, 22)

    s1 = SimulatedOptionSignal(
        signal_id="s1",
        decision_time=t0,
        horizon="15m",
        instrument="NIFTY-22DEC26-24800-CE",
        expiry_date=exp,
        lots=1,
        stop_loss=80.0,
        target_1=130.0,
        max_hold_bars=2,
        regime="BULLISH_TRENDING",
        predicted_dir_prob=0.60,
        dte_days=4,
        delta=0.48,
        bars_after_entry=[
            HistoricalOptionBar(t0 + timedelta(minutes=5), t0 + timedelta(minutes=5), 99.0, 115.0, 95.0, 112.0, 100.0, 116.0, 96.0, 113.0),
            HistoricalOptionBar(t0 + timedelta(minutes=10), t0 + timedelta(minutes=10), 112.0, 134.0, 110.0, 131.0, 113.0, 135.0, 111.0, 132.0),
        ],
    )
    s2 = SimulatedOptionSignal(
        signal_id="s2",
        decision_time=t0 + timedelta(minutes=20),
        horizon="15m",
        instrument="NIFTY-22DEC26-24900-CE",
        expiry_date=exp,
        lots=1,
        stop_loss=85.0,
        target_1=135.0,
        max_hold_bars=2,
        regime="SIDEWAYS",
        predicted_dir_prob=0.55,
        dte_days=0,
        delta=0.30,
        bars_after_entry=[
            HistoricalOptionBar(t0 + timedelta(minutes=25), t0 + timedelta(minutes=25), 99.0, 102.0, 80.0, 84.0, 100.0, 103.0, 81.0, 85.0),
        ],
    )
    rep = eng.run([s1, s2], mode="HISTORICAL_OPTION_REPLAY")
    assert rep.mode == "HISTORICAL_OPTION_REPLAY"
    assert rep.trades_count == 2
    assert isinstance(rep.sharpe_ratio, float)
    assert isinstance(rep.sortino_ratio, float)
    assert "3_5dte" in rep.by_dte_bucket and "0dte_expiry" in rep.by_dte_bucket
    assert "atm_0.35_0.55" in rep.by_delta_bucket and "otm_lt_0.35" in rep.by_delta_bucket

    # PIT violation: signal known_at > decision_time MUST raise ValueError
    s_bad = SimulatedOptionSignal(
        signal_id="s-pit",
        decision_time=t0,
        known_at=t0 + timedelta(minutes=5),
        horizon="15m",
        instrument="NIFTY-22DEC26-24800-CE",
        expiry_date=exp,
        lots=1,
        stop_loss=80.0,
        target_1=130.0,
        max_hold_bars=1,
        regime="SIDEWAYS",
        predicted_dir_prob=0.55,
        bars_after_entry=s1.bars_after_entry[:1],
    )
    with pytest.raises(ValueError, match="PIT violation"):
        eng.run([s_bad], mode="HISTORICAL_OPTION_REPLAY")


def test_paper_ledger_hardened_risk_controls_cannot_be_overridden_by_expected_return() -> None:
    rules = DatedRuleResolver(RULES_DIR)
    policy = RiskPolicy(
        initial_capital_inr=500000.0,
        max_risk_per_trade_pct=0.015,
        max_capital_per_trade_pct=0.20,
        max_portfolio_exposure_pct=0.30,
        max_correlated_exposure_pct=0.06,  # 30,000 INR cap on correlated direction
        max_spread_pct=0.035,
        max_quote_age_sec=120.0,
        expiry_day_max_lots=2,
        max_drift_psi=0.25,
    )
    ledger = PaperTradingLedger(rules=rules, policy=policy)
    ts = datetime(2026, 12, 16, 10, 0, tzinfo=IST)

    # 1. Calibration circuit breaker blocks even with huge expected_return_hint
    with pytest.raises(RiskLimitBlockedError, match="Calibration circuit breaker"):
        ledger.open_paper_trade(
            opened_at=ts, instrument="NIFTY-22DEC26-24800-CE", instrument_kind="OPTIDX",
            entry_price=100.0, stop_loss=80.0, target_1=140.0, delta=0.5, underlying_price=24800.0,
            lots=1, calibration_degraded=True, expected_return_hint=10.0,
        )

    # 2. Feature drift circuit breaker
    with pytest.raises(RiskLimitBlockedError, match="Feature drift PSI"):
        ledger.open_paper_trade(
            opened_at=ts, instrument="NIFTY-22DEC26-24800-CE", instrument_kind="OPTIDX",
            entry_price=100.0, stop_loss=80.0, target_1=140.0, delta=0.5, underlying_price=24800.0,
            lots=1, feature_drift_psi=0.40, expected_return_hint=10.0,
        )

    # 3. Stale quote circuit breaker
    with pytest.raises(RiskLimitBlockedError, match="Stale quote"):
        ledger.open_paper_trade(
            opened_at=ts, instrument="NIFTY-22DEC26-24800-CE", instrument_kind="OPTIDX",
            entry_price=100.0, stop_loss=80.0, target_1=140.0, delta=0.5, underlying_price=24800.0,
            lots=1, quote_timestamp=ts - timedelta(seconds=300), expected_return_hint=10.0,
        )

    # 4. Spread expansion protection
    with pytest.raises(RiskLimitBlockedError, match="Spread expansion"):
        ledger.open_paper_trade(
            opened_at=ts, instrument="NIFTY-22DEC26-24800-CE", instrument_kind="OPTIDX",
            entry_price=100.0, stop_loss=80.0, target_1=140.0, delta=0.5, underlying_price=24800.0,
            lots=1, bid=90.0, ask=100.0, expected_return_hint=10.0,
        )

    # 5. Expiry-day lot cap
    with pytest.raises(RiskLimitBlockedError, match="Expiry-day lot guardrail"):
        ledger.open_paper_trade(
            opened_at=ts, instrument="NIFTY-22DEC26-24800-CE", instrument_kind="OPTIDX",
            entry_price=100.0, stop_loss=80.0, target_1=140.0, delta=0.5, underlying_price=24800.0,
            lots=3, is_expiry_day=True, expected_return_hint=10.0,
        )

    # 6. Correlated directional exposure cap (max 6% of 500k = 30k)
    p1 = ledger.open_paper_trade(
        opened_at=ts, instrument="NIFTY-22DEC26-24800-CE", instrument_kind="OPTIDX",
        entry_price=120.0, stop_loss=100.0, target_1=160.0, delta=0.5, underlying_price=24800.0,
        lots=2,  # 2 * 65 * 120 = 15,600 <= 30k and <= 20k 3% gap budget
    )
    assert p1.direction_tag == "BULLISH"
    with pytest.raises(RiskLimitBlockedError, match="Correlated BULLISH exposure"):
        ledger.open_paper_trade(
            opened_at=ts, instrument="NIFTY-22DEC26-24850-CE", instrument_kind="OPTIDX",
            entry_price=120.0, stop_loss=100.0, target_1=160.0, delta=0.5, underlying_price=24800.0,
            lots=2,  # total 31,200 > 30k
            expected_return_hint=10.0,
        )
