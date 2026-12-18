"""Phase 0 pinned regression tests reproducing verified defects D1-D6 and D8.

Each test is marked ``pytest.mark.xfail(strict=True)`` on the pre-fix codebase so
every defect must actively fail before repair; later phases remove each marker as
they implement the corresponding fix.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
import inspect
import numpy as np
import pandas as pd
import pytest

from nifty_fno.analytics.options_chain import analyze_option_chain
from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.ml.horizons import HORIZON_CONFIGS, build_horizon_dataset
from nifty_fno.ml.model_direction import DirectionForecast
from nifty_fno.ml.model_ensemble import EnsemblePipeline
from nifty_fno.ml.short_term_trainer import train_short_term_horizon
from nifty_fno.ml.model_positioning import PositioningForecast
from nifty_fno.ml.model_regime import RegimeForecast
from nifty_fno.ml.model_volatility import VolatilityForecast
from nifty_fno.models.market_records import OptionChainMinuteRecord
from nifty_fno.models.time_contracts import IST
from nifty_fno.service import PlatformOrchestrator
from nifty_fno.settings import AppSettings
import nifty_fno.signals.engine as signal_engine_mod
from nifty_fno.signals import SignalEngine, select_option_contract


RULES_DIR = Path(__file__).resolve().parents[1] / "config" / "rules"


def _make_noise_df(n: int = 120, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t0 = datetime(2026, 9, 1, 9, 15, tzinfo=IST)
    closes = 25000.0 + np.cumsum(rng.normal(0.0, 20.0, size=n))
    return pd.DataFrame(
        {
            "event_time": [t0 + timedelta(minutes=15 * i) for i in range(n)],
            "known_at": [t0 + timedelta(minutes=15 * i, seconds=1) for i in range(n)],
            "open": closes,
            "high": closes + np.abs(rng.normal(8.0, 3.0, size=n)),
            "low": closes - np.abs(rng.normal(8.0, 3.0, size=n)),
            "close": closes,
            "f1": rng.normal(0.0, 1.0, size=n),
            "f2": rng.normal(0.0, 1.0, size=n),
        }
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="D1: EnsemblePipeline and short_term_trainer promote models fit on pure noise without positive BSS vs climatology",
)
def test_regression_d1_weak_promotion_gate_on_noise() -> None:
    df = _make_noise_df(n=140, seed=7)
    res = EnsemblePipeline(horizon="15m").fit_and_evaluate(
        df,
        feature_cols=["f1", "f2"],
        flat_threshold_return=0.0005,
    )
    assert res.promoted is False, (
        f"Promoted pure-noise model (test_brier={res.test_metrics.brier_score:.4f}, "
        f"baseline_brier={res.baseline_metrics.brier_score:.4f})"
    )

    noise_bars = _make_noise_df(n=300, seed=19)
    st_res = train_short_term_horizon(noise_bars, horizon="15m")
    assert st_res["promoted"] is False, (
        f"short_term_trainer promoted pure noise ({st_res['promotion_reason']})"
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="D2: EnsemblePipeline evaluates single split with purge=2 ignoring HORIZON_CONFIGS[30m].purge_bars",
)
def test_regression_d2_chronological_multi_fold_and_horizon_purge() -> None:
    df = _make_noise_df(n=160, seed=11)
    res = EnsemblePipeline(horizon="30m").fit_and_evaluate(
        df,
        feature_cols=["f1", "f2"],
        flat_threshold_return=0.0008,
    )
    assert getattr(res, "folds_evaluated", 1) >= 5, "EnsemblePipeline must pool >= 5 expanding walk-forward folds"
    src = inspect.getsource(EnsemblePipeline.fit_and_evaluate)
    assert "HORIZON_CONFIGS" in src or "purge_bars" in src


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="D3: service._horizon_bars_ahead and HORIZON_CONFIGS diverge from canonical bar specs and TS HORIZON_SPECS",
)
def test_regression_d3_canonical_horizon_parity() -> None:
    assert not hasattr(PlatformOrchestrator, "_horizon_bars_ahead"), (
        "Legacy diverging service._horizon_bars_ahead still exists"
    )
    assert HORIZON_CONFIGS["15m"].bars_ahead == 1
    assert HORIZON_CONFIGS["60m"].bars_ahead == 1
    assert HORIZON_CONFIGS["7d"].holding_label == "5 trading days (~1 week)"


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="D4: _bootstrap_historical_candles injects seeded synthetic bars even when is_demo=False",
)
def test_regression_d4_no_synthetic_padding_outside_demo(tmp_path: Path) -> None:
    empty_replay = tmp_path / "empty_replay"
    empty_replay.mkdir(parents=True, exist_ok=True)
    settings = AppSettings(
        data_provider="replay",
        demo_mode=False,
        replay_data_dir=empty_replay,
        database_url=f"sqlite:///{(tmp_path / 'd4_test.db').as_posix()}",
        parquet_data_dir=tmp_path / "parquet",
        model_artifacts_dir=tmp_path / "models",
        mlflow_tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
    )
    orch = PlatformOrchestrator(settings)
    assert orch.is_demo is False
    assert len(orch._candles_df) == 0, "Non-demo session must not pad synthetic random-walk candles"
    assert len(orch._dir_models) == 0, "Non-demo empty history must not fit operational horizon models"


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="D5: build_horizon_dataset shifts intraday targets across the 15:30 -> 09:15 IST overnight gap",
)
def test_regression_d5_intraday_labels_do_not_cross_sessions() -> None:
    day1 = [datetime(2026, 12, 15, 9, 15, tzinfo=IST) + timedelta(minutes=15 * i) for i in range(25)]
    day2 = [datetime(2026, 12, 16, 9, 15, tzinfo=IST) + timedelta(minutes=15 * i) for i in range(10)]
    times = day1 + day2
    closes = [25000.0] * len(day1) + [26250.0] * len(day2)  # +5% overnight gap on 2026-12-16
    df = pd.DataFrame(
        {
            "event_time": times,
            "known_at": [t + timedelta(seconds=1) for t in times],
            "open": closes,
            "high": [c + 5.0 for c in closes],
            "low": [c - 5.0 for c in closes],
            "close": closes,
        }
    )
    ds = build_horizon_dataset(df, horizon="15m", bars_ahead_override=1)
    day1_rows = ds[pd.to_datetime(ds["event_time"]).dt.date == date(2026, 12, 15)]
    assert (day1_rows["target_return"].abs() < 0.01).all(), (
        "End-of-day intraday bar leaked next morning's +5% overnight gap into target_return"
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="D6: build_horizon_dataset defaults fixed 0.0012 deadband causing extreme class collapse on daily bars",
)
def test_regression_d6_daily_deadband_scales_without_fixed_0012() -> None:
    # Construct 120 daily sessions: 35% mild days (<= 0.35% move) + 65% directional days (~0.9% move)
    t0 = datetime(2026, 1, 1, 15, 30, tzinfo=IST)
    closes = [24000.0]
    for i in range(1, 120):
        step = 0.0028 if i % 3 == 0 else (0.0095 if i % 2 == 0 else -0.0095)
        closes.append(closes[-1] * (1.0 + step))
    df = pd.DataFrame(
        {
            "event_time": [t0 + timedelta(days=i) for i in range(120)],
            "known_at": [t0 + timedelta(days=i, minutes=5) for i in range(120)],
            "open": closes,
            "high": [c * 1.004 for c in closes],
            "low": [c * 0.996 for c in closes],
            "close": closes,
        }
    )
    ds = build_horizon_dataset(df, horizon="1d")
    flat_frac = float((ds["target_direction"] == 0).mean())
    assert flat_frac >= 0.20, f"Fixed 0.0012 deadband collapsed daily flat class to {flat_frac:.2%}"


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="D8a: SignalEngine emits BUY_CE without horizon skill verification and keeps linear-tilt _barrier_hit_probability",
)
def test_regression_d8a_signal_requires_verified_skill_and_removes_linear_tilt() -> None:
    assert not hasattr(signal_engine_mod, "_barrier_hit_probability"), (
        "Heuristic linear-tilt _barrier_hit_probability must be removed"
    )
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
            bid=139.5,
            ask=140.5,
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
    analytics = analyze_option_chain(chain, as_of_ist=ts, underlying_return=0.003)
    engine = SignalEngine(rules=DatedRuleResolver(RULES_DIR))
    sig = engine.generate_signal(
        prediction_id="pred-d8",
        decision_time=ts,
        horizon="15m",
        underlying_price=24810.0,
        direction=DirectionForecast("15m", "lightgbm", prob_up=0.66, prob_down=0.14, prob_sideways=0.20, expected_return=0.0045, expected_range_pct=0.008),
        volatility=VolatilityForecast(0.14, 0.142, 0.138, 0.004, 0.008, 0.014, 0.14, "NEUTRAL", 0.15),
        regime=RegimeForecast("BULLISH_TRENDING", 0.74, 0, 0, 0.5, 0.75),
        positioning=PositioningForecast(0.62, "ACCUMULATION", False, 0.8),
        chain=chain,
        chain_analytics=analytics,
        model_version="15m-unverified",
        feature_hash="abc123",
    )
    assert sig.action == "NO_TRADE"


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="D8b: select_option_contract fabricates bid=ltp*0.996, ask=ltp*1.004, and iv=0.14 when missing",
)
def test_regression_d8b_no_fabricated_option_quotes_or_iv() -> None:
    ts = datetime(2026, 12, 16, 10, 15, tzinfo=IST)
    exp = date(2026, 12, 22)
    chain = [
        OptionChainMinuteRecord(
            event_time=ts,
            known_at=ts,
            expiry_date=exp,
            strike=24800,
            option_type="CE",
            ltp=150.0,
            bid=None,
            ask=None,
            volume=5000,
            open_interest=50000,
            iv=None,
            delta=0.48,
            lot_size=65,
            source="live",
        )
    ]
    contract, _ = select_option_contract(chain=chain, option_type="CE", as_of_ist=ts)
    assert contract is None, "Contracts missing bid/ask/iv must be rejected, not fabricated"


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="D8c: get_market_overview returns 5 hardcoded constituent observations without real constituent feed",
)
def test_regression_d8c_no_hardcoded_breadth_when_constituents_unavailable(tmp_path: Path) -> None:
    settings = AppSettings(
        data_provider="replay",
        demo_mode=False,
        database_url=f"sqlite:///{(tmp_path / 'd8c_test.db').as_posix()}",
        parquet_data_dir=tmp_path / "parquet",
        model_artifacts_dir=tmp_path / "models",
        mlflow_tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
    )
    orch = PlatformOrchestrator(settings)
    overview = orch.get_market_overview()
    breadth = overview.get("breadth") or {}
    contribs = breadth.get("heavyweight_contributions_pct") or {}
    assert set(contribs.keys()) != {"HDFCBANK", "ICICIBANK", "RELIANCE", "INFY", "LT"}, (
        "Overview must not return the 5 hardcoded constituent placeholder ticks"
    )
