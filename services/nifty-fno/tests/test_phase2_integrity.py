"""Phase 2 tests: Python/TS horizon parity, session-aware labeling, PIT validation, breadth status, and authentic quotes."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
import re
import numpy as np
import pandas as pd

from nifty_fno.analytics.breadth import ConstituentTickInput, compute_market_breadth
from nifty_fno.analytics.pit_validation import validate_ohlcv_pit_frame
from nifty_fno.ml.horizons import HORIZON_CONFIGS, compute_session_aware_forward_labels
from nifty_fno.ml.short_term_trainer import compute_intraday_short_term_features
from nifty_fno.models.market_records import OptionChainMinuteRecord
from nifty_fno.models.time_contracts import IST
from nifty_fno.signals import select_option_contract


REPO_ROOT = Path(__file__).resolve().parents[3]


def test_python_and_typescript_horizon_specs_exact_parity() -> None:
    ts_src = (REPO_ROOT / "apps" / "web" / "src" / "lib" / "fno-quant-models.ts").read_text(encoding="utf-8")
    # Parse entries like: '15m': { horizon: '15m', holdingLabel: '15 minutes', barSource: '15m', barsAhead: 1, ... }
    pattern = re.compile(
        r"(?:'(?P<qh>[^']+)'|(?P<uh>intraday)):\s*\{[^}]*?holdingLabel:\s*'(?P<lbl>[^']+)'[^}]*?barSource:\s*'(?P<src>[^']+)'[^}]*?barsAhead:\s*(?P<k>\d+)",
        re.MULTILINE,
    )
    found = {}
    for m in pattern.finditer(ts_src):
        h = m.group("qh") or m.group("uh")
        found[h] = (m.group("src"), int(m.group("k")), m.group("lbl"))

    assert set(found.keys()) == set(HORIZON_CONFIGS.keys())
    for h, spec in HORIZON_CONFIGS.items():
        ts_src_int, ts_k, ts_lbl = found[h]
        assert spec.bar_interval == ts_src_int, f"{h}: Python interval {spec.bar_interval} != TS {ts_src_int}"
        assert spec.bars_ahead == ts_k, f"{h}: Python bars_ahead {spec.bars_ahead} != TS {ts_k}"
        assert spec.holding_label == ts_lbl, f"{h}: Python label {spec.holding_label!r} != TS {ts_lbl!r}"


def test_session_aware_forward_high_low_excludes_next_session_gap() -> None:
    day1 = [datetime(2026, 12, 15, 14, 45, tzinfo=IST) + timedelta(minutes=15 * i) for i in range(3)]
    day2 = [datetime(2026, 12, 16, 9, 15, tzinfo=IST) + timedelta(minutes=15 * i) for i in range(3)]
    times = day1 + day2
    df = pd.DataFrame(
        {
            "event_time": times,
            "known_at": [t + timedelta(seconds=1) for t in times],
            "open": [25000.0] * 3 + [26500.0] * 3,
            "high": [25010.0] * 3 + [26600.0] * 3,
            "low": [24990.0] * 3 + [26400.0] * 3,
            "close": [25000.0] * 3 + [26500.0] * 3,
        }
    )
    lbl = compute_session_aware_forward_labels(df, bars_ahead=2, is_intraday=True)
    # Only bar 0 (14:45 -> 15:15) stays in Day 1; bars 1 (15:00) & 2 (15:15) must be NaN
    assert pd.notna(lbl.loc[0, "target_return"]) and abs(lbl.loc[0, "target_return"]) < 1e-9
    assert pd.isna(lbl.loc[1, "target_return"]) and pd.isna(lbl.loc[1, "target_range_pct"])
    assert pd.isna(lbl.loc[2, "target_return"]) and pd.isna(lbl.loc[2, "target_range_pct"])


def test_pit_validation_catches_duplicates_ordering_future_and_ohlc() -> None:
    t0 = datetime(2026, 12, 15, 9, 15, tzinfo=IST)
    bad = pd.DataFrame(
        {
            "event_time": [t0, t0, t0 - timedelta(minutes=15)],
            "known_at": [t0 + timedelta(seconds=1), t0 + timedelta(hours=2), t0 - timedelta(minutes=20)],
            "open": [100.0, 100.0, 100.0],
            "high": [99.0, 105.0, 105.0],  # high < open invalid
            "low": [98.0, 95.0, 95.0],
            "close": [100.0, 102.0, 102.0],
        }
    )
    rep = validate_ohlcv_pit_frame(bad, decision_time=t0 + timedelta(minutes=30))
    assert rep.valid is False
    assert rep.duplicates_count == 1
    assert rep.out_of_order_count == 1
    assert rep.future_known_at_count >= 2
    assert rep.invalid_ohlc_count == 1


def test_feature_pipeline_deletion_invariance() -> None:
    rng = np.random.default_rng(42)
    n = 120
    t0 = datetime(2026, 11, 1, 9, 15, tzinfo=IST)
    closes = 25000.0 + np.cumsum(rng.normal(0.0, 12.0, size=n))
    df = pd.DataFrame(
        {
            "event_time": [t0 + timedelta(minutes=15 * i) for i in range(n)],
            "known_at": [t0 + timedelta(minutes=15 * i, seconds=1) for i in range(n)],
            "open": closes,
            "high": closes + np.abs(rng.normal(6.0, 2.0, size=n)),
            "low": closes - np.abs(rng.normal(6.0, 2.0, size=n)),
            "close": closes,
            "volume": np.zeros(n),
        }
    )
    full_f = compute_intraday_short_term_features(df, annual_periods=252 * 25)
    cut_f = compute_intraday_short_term_features(df.iloc[:80].copy(), annual_periods=252 * 25)
    num_cols = [c for c in cut_f.columns if c not in ("event_time", "known_at") and pd.api.types.is_numeric_dtype(cut_f[c])]
    pd.testing.assert_frame_equal(full_f.iloc[:80][num_cols].reset_index(drop=True), cut_f[num_cols].reset_index(drop=True), atol=1e-10)


def test_breadth_status_and_stale_quote_rejection() -> None:
    as_of = datetime(2026, 12, 16, 10, 15, tzinfo=IST)
    empty = compute_market_breadth([], as_of_ist=as_of, expected_count=50)
    assert empty.status == "UNAVAILABLE" and empty.coverage_count == 0

    ticks = [
        ConstituentTickInput(f"S{i}", "IT", 0.5, 2.0, True, True, as_of - timedelta(seconds=10))
        for i in range(10)
    ] + [
        ConstituentTickInput("STALE", "IT", 0.5, 2.0, True, True, as_of - timedelta(hours=2)),
    ]
    deg = compute_market_breadth(ticks, as_of_ist=as_of, expected_count=50, max_age_sec=300.0)
    assert deg.status == "DEGRADED" and deg.coverage_count == 10

    # Stale option quote rejected
    stale_rec = OptionChainMinuteRecord(
        event_time=as_of - timedelta(minutes=15),
        known_at=as_of - timedelta(minutes=15),
        expiry_date=date(2026, 12, 22),
        strike=24800,
        option_type="CE",
        ltp=150.0,
        bid=149.5,
        ask=150.5,
        iv=0.14,
        delta=0.48,
        open_interest=50000,
        volume=5000,
        lot_size=65,
        source="live",
    )
    c, reasons = select_option_contract(chain=[stale_rec], option_type="CE", as_of_ist=as_of)
    assert c is None and any("stale" in r for r in reasons)
