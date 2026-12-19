"""Phase 11 tests (updated for Phase 11.1 strict metadata, identity & immutability contracts)."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
import sqlite3
import pandas as pd
import pytest

from nifty_fno.analytics.options_chain import analyze_option_chain
from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.ml.model_direction import DirectionForecast
from nifty_fno.ml.model_positioning import PositioningForecast
from nifty_fno.ml.model_premium import BarrierHitEstimate
from nifty_fno.ml.model_regime import RegimeForecast
from nifty_fno.ml.model_volatility import VolatilityForecast
from nifty_fno.models.market_records import OptionChainMinuteRecord
from nifty_fno.models.time_contracts import IST
from nifty_fno.signals import SignalEngine
from nifty_fno.storage.prediction_log import (
    ModelIdentity,
    PredictionLogRecord,
    PredictionLogStore,
)


RULES_DIR = Path(__file__).resolve().parents[1] / "config" / "rules"


def _sample_identity(provenance: str = "LIVE") -> ModelIdentity:
    return ModelIdentity(
        horizon="15m",
        model_version="15m-test-v1",
        artifact_checksum="a" * 64,
        feature_schema_version="short-term-v1",
        data_manifest_hash="m" * 64,
        evaluation_protocol_version="1.1.0",
        data_provenance=provenance,
    )


def _sample_rec(pid: str, dt: datetime, resolves: datetime, p=(0.2, 0.2, 0.6)) -> PredictionLogRecord:
    return PredictionLogRecord(
        prediction_id=pid,
        horizon="15m",
        decision_time=dt,
        reference_event_time=dt,
        reference_known_at=dt,
        model_version="15m-test-v1",
        artifact_checksum="a" * 64,
        feature_schema_version="short-term-v1",
        feature_hash="f" * 16,
        prob_down=p[0],
        prob_sideways=p[1],
        prob_up=p[2],
        spot=25000.0,
        flat_threshold_return=0.001,
        train_clim_down=0.33,
        train_clim_sideways=0.34,
        train_clim_up=0.33,
        evaluation_protocol_version="1.1.0",
        data_manifest_hash="m" * 64,
        data_provenance="LIVE",
        provider="unit_test_feed",
        source_observation_time=dt,
        data_quality_status="OK",
        skill_verdict="NO_SKILL",
        holding_interval="15 minutes",
        resolves_at=resolves,
    )


def test_prediction_log_is_append_only_enforced_by_triggers(tmp_path: Path) -> None:
    store = PredictionLogStore(tmp_path / "pred_log.db")
    t0 = datetime(2026, 12, 16, 10, 0, tzinfo=IST)
    assert store.log_prediction(_sample_rec("p1", t0, t0 + timedelta(minutes=15))) == "INSERTED"

    with pytest.raises(sqlite3.IntegrityError, match="append-only: UPDATE forbidden"):
        with sqlite3.connect(str(tmp_path / "pred_log.db")) as conn:
            conn.execute("UPDATE predictions_log SET prob_up = 0.99 WHERE prediction_id = 'p1'")

    with pytest.raises(sqlite3.IntegrityError, match="append-only: DELETE forbidden"):
        with sqlite3.connect(str(tmp_path / "pred_log.db")) as conn:
            conn.execute("DELETE FROM predictions_log WHERE prediction_id = 'p1'")


def test_resolver_matches_session_aware_labels_and_is_idempotent(tmp_path: Path) -> None:
    store = PredictionLogStore(tmp_path / "res.db")
    t0 = datetime(2026, 12, 16, 15, 0, tzinfo=IST)
    t1 = datetime(2026, 12, 16, 15, 15, tzinfo=IST)  # last bar of session -> crosses into 17th
    t2 = datetime(2026, 12, 17, 9, 15, tzinfo=IST)

    # Bar sequence: t0 -> t1 moves +0.4% (> 0.1% deadband -> UP = +1); t1 -> t2 crosses session boundary!
    bars = pd.DataFrame(
        {
            "event_time": [t0, t1, t2],
            "known_at": [t0, t1, t2],
            "open": [25000.0, 25100.0, 25500.0],
            "high": [25110.0, 25120.0, 25520.0],
            "low": [24990.0, 25080.0, 25480.0],
            "close": [25000.0, 25100.0, 25500.0],
        }
    )
    store.log_prediction(_sample_rec("p-ok", t0, t1))
    store.log_prediction(_sample_rec("p-cross", t1, t2))

    c1 = store.resolve_outcomes({"15m": bars}, as_of=t2 + timedelta(minutes=30))
    assert c1["resolved"] == 1
    assert c1["skipped_session_boundary"] == 1

    # Re-running MUST be idempotent
    c2 = store.resolve_outcomes({"15m": bars}, as_of=t2 + timedelta(minutes=30))
    assert c2["resolved"] == 0
    assert c2["skipped_already_resolved"] == 2

    live = store.compute_live_oos(
        _sample_identity("LIVE"),
        as_of=t2 + timedelta(minutes=30),
        n_boot_override=100,
    )
    assert live["n_live"] == 1
    assert live["status"] == "EVALUATING"
    assert live["live_oos_eligible"] is False  # < 250 live rows


def test_signal_engine_requires_live_oos_250_and_positive_ci() -> None:
    ts = datetime(2026, 12, 16, 10, 15, tzinfo=IST)
    exp = datetime(2026, 12, 22, 15, 30, tzinfo=IST).date()
    chain = [
        OptionChainMinuteRecord(
            event_time=ts, known_at=ts, expiry_date=exp, strike=24800, option_type="CE",
            ltp=140.0, bid=139.5, ask=140.5, volume=120000, open_interest=350000, oi_change=45000,
            iv=0.135, delta=0.52, gamma=0.0012, theta=-9.5, vega=11.0,
            spot_price=24810.0, futures_price=24850.0, lot_size=65, source="replay",
        )
    ]
    ana = analyze_option_chain(chain, as_of_ist=ts, underlying_return=0.003)
    eng = SignalEngine(rules=DatedRuleResolver(RULES_DIR))
    barrier = BarrierHitEstimate(
        available=True, p_t1=0.58, p_sl=0.27, p_timeout=0.15,
        p10_premium=112.0, p50_premium=146.0, p90_premium=188.0,
        benchmark_greeks_premium=144.0, timeout_exit_premium=143.0, source="unit_test",
    )
    common = dict(
        prediction_id="p-live",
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
        barrier_estimate=barrier,
    )
    # Without live_oos >= 250 + CI > 0 -> MUST block
    assert eng.generate_signal(**common).action == "NO_TRADE"
    assert eng.generate_signal(**common, live_oos_n=249, live_oos_bss_ci_low=0.02).action == "NO_TRADE"
    assert eng.generate_signal(**common, live_oos_n=260, live_oos_bss_ci_low=-0.001).action == "NO_TRADE"
    # With both WF VERIFIED_SKILL AND live_oos >= 250 + CI > 0 -> allowed
    assert eng.generate_signal(**common, live_oos_n=260, live_oos_bss_ci_low=0.01).action == "BUY_CE"
