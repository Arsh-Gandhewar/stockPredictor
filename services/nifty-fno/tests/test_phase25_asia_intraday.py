"""Phase 25 TDD tests (G6b): Strictly causal Asia intraday morning-return features (known <= 09:00 IST)."""

from __future__ import annotations

from datetime import date
import pandas as pd
import pytest

from nifty_fno.ml.market_clock import assert_asia_features_pit_safe, build_asia_intraday_morning_features


def test_asia_intraday_morning_excludes_afternoon_session() -> None:
    nse_days = [date(2026, 12, 18)]
    # Nikkei bars on 2026-12-18 in JST: 09:00, 10:00, 11:00 (morning <= 11:30 JST = 08:00 IST)
    # and 12:30, 13:30, 14:30 (afternoon > 09:00 IST -> MUST BE EXCLUDED!)
    n225_bars = pd.DataFrame(
        {
            "event_time": pd.to_datetime(
                [
                    "2026-12-18 09:00:00+09:00",
                    "2026-12-18 10:00:00+09:00",
                    "2026-12-18 11:00:00+09:00",
                    "2026-12-18 12:30:00+09:00",
                    "2026-12-18 14:30:00+09:00",
                ]
            ),
            "open": [100.0, 101.0, 102.0, 103.0, 120.0],
            "close": [101.0, 102.0, 103.0, 110.0, 130.0],
        }
    )
    df, pit_meta = build_asia_intraday_morning_features(nse_days, {"n225": n225_bars})
    assert_asia_features_pit_safe(pit_meta)
    # Morning return is 103 / 100 - 1 = 0.03 (NOT 130 / 100 - 1 = 0.30!)
    assert df.iloc[0]["n225_morning_ret"] == pytest.approx(0.03, abs=1e-6)
