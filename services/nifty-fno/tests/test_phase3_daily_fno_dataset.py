"""Phase 3 tests: PIT daily F&O dataset timing, missingness indicators, Parquet manifest, and feature-set comparison."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
import json
import numpy as np
import pandas as pd

from nifty_fno.calendar_rules import NSEExpiryCalendar
from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.ml.daily_fno_dataset import (
    DAILY_FNO_FEATURES_V1,
    DAILY_FNO_SCHEMA_VERSION,
    build_daily_fno_table,
    compare_daily_feature_sets,
    save_daily_fno_dataset,
)
from nifty_fno.models.time_contracts import combine_ist
from nifty_fno.storage.parquet_store import ParquetArchiveStore


RULES_DIR = Path(__file__).resolve().parents[1] / "config" / "rules"


def _make_daily_spot(n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(17)
    start = date(2026, 1, 2)
    dates = []
    cur = start
    while len(dates) < n:
        if cur.weekday() < 5:
            dates.append(cur)
        cur += timedelta(days=1)
    closes = 24000.0 + np.cumsum(rng.normal(2.0, 120.0, size=n))
    opens = np.roll(closes, 1)
    opens[0] = closes[0]
    return pd.DataFrame(
        {
            "trade_date": dates,
            "event_time": [combine_ist(d, "15:30:00") for d in dates],
            "known_at": [combine_ist(d, "15:30:00") for d in dates],
            "open": opens,
            "high": np.maximum(opens, closes) + 60.0,
            "low": np.minimum(opens, closes) - 60.0,
            "close": closes,
        }
    )


def test_daily_fno_dataset_open_entry_missingness_and_manifest(tmp_path: Path) -> None:
    spot = _make_daily_spot(90)
    assert len(DAILY_FNO_FEATURES_V1) <= 25
    # Leave a deliberate gap > 1 day in F&O/VIX so missingness indicators fire cleanly without ffill > 1
    vix = pd.DataFrame(
        {
            "trade_date": spot["trade_date"].iloc[:40],
            "close": np.linspace(12.0, 18.0, 40),
        }
    )
    rules = DatedRuleResolver(RULES_DIR)
    cal = NSEExpiryCalendar(rules)
    df, manifest = build_daily_fno_table(spot_daily_df=spot, vix_daily_df=vix, rules=rules, calendar=cal)

    assert manifest.schema_version == DAILY_FNO_SCHEMA_VERSION
    assert manifest.row_count == 90
    # Verify exact entry=OPEN[D+1] and target=CLOSE[D+1]/OPEN[D+1]-1
    expected_fwd_1d = (spot.loc[1, "close"] / spot.loc[1, "open"]) - 1.0
    assert abs(df.loc[0, "fwd_ret_1d"] - expected_fwd_1d) < 1e-10
    assert df.loc[0, "entry_open_next"] == spot.loc[1, "open"]
    # Beyond 1-day carry after index 39, VIX must stay NaN (not blindly forward-filled across 50 days)
    assert pd.notna(df.loc[40, "vix_level"])  # ffill(limit=1)
    assert pd.isna(df.loc[41, "vix_level"]) and df.loc[41, "vix_level_missing"] == 1.0
    assert df["pcr_oi"].isna().all() and df["pcr_oi_missing"].eq(1.0).all()

    store = ParquetArchiveStore(tmp_path / "pq")
    manifest_path = save_daily_fno_dataset(df, manifest, store)
    assert manifest_path.exists()
    loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert loaded["row_count"] == 90
    assert "spot_daily" in loaded["source_hashes"]


def test_compare_daily_feature_sets_runs_walk_forward_without_holdout() -> None:
    spot = _make_daily_spot(130)
    vix = pd.DataFrame({"trade_date": spot["trade_date"], "close": np.linspace(12.0, 17.0, 130)})
    rules = DatedRuleResolver(RULES_DIR)
    cal = NSEExpiryCalendar(rules)
    df, _ = build_daily_fno_table(spot_daily_df=spot, vix_daily_df=vix, rules=rules, calendar=cal)
    report = compare_daily_feature_sets(df, horizons=("1d", "3d", "7d"))
    assert report["ts_parity_mode"] == "python_only_return_unavailable_on_ts"
    for h in ("1d", "3d", "7d"):
        assert report["horizons"][h]["python_only"] is True
        comps = report["horizons"][h]["comparisons"]
        # Phase 8 (R5): when no real NSE F&O columns have >=90% coverage, label accurately as price_plus_context
        assert "price_only" in comps and "price_plus_context" in comps and "price_plus_context_plus_patterns" in comps
        assert "price_plus_fno" not in comps
