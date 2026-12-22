"""Phase 21 TDD tests: tz-aware market_clock (TSE 2024-11-05, ASX DST), PIT known_at <= 09:00 IST,
holiday NaN+indicator mapping, and leak canary detection."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVICE_ROOT / "src"))

from nifty_fno.ml.market_clock import (
    assert_asia_features_pit_safe,
    build_asia_feature_frame,
    get_session_times_ist,
    map_foreign_date_to_nse_day,
)
from nifty_fno.models.time_contracts import IST


def test_tse_close_change_2024_11_05_and_asx_dst() -> None:
    # TSE/OSE extended from 15:00 JST (11:30 IST) to 15:30 JST (12:00 IST) effective 2024-11-05
    op_old, cl_old = get_session_times_ist("tse_ose", date(2024, 11, 4))
    op_new, cl_new = get_session_times_ist("tse_ose", date(2024, 11, 5))
    assert (op_old.hour, op_old.minute) == (5, 30)
    assert (cl_old.hour, cl_old.minute) == (11, 30)
    assert (op_new.hour, op_new.minute) == (5, 30)
    assert (cl_new.hour, cl_new.minute) == (12, 0)

    # ASX DST-aware: Jan = AEDT (UTC+11 -> 10:00 local = 04:30 IST), Jul = AEST (UTC+10 -> 10:00 local = 05:30 IST)
    op_jan, _ = get_session_times_ist("asx", date(2025, 1, 15))
    op_jul, _ = get_session_times_ist("asx", date(2025, 7, 15))
    assert (op_jan.hour, op_jan.minute) == (4, 30)
    assert (op_jul.hour, op_jul.minute) == (5, 30)

    # HKEX / SSE 09:30 UTC+8 = 07:00 IST; KRX 09:00 UTC+9 = 05:30 IST
    assert get_session_times_ist("hkex", date(2025, 6, 10))[0].hour == 7
    assert get_session_times_ist("sse", date(2025, 6, 10))[0].hour == 7
    assert get_session_times_ist("krx", date(2025, 6, 10))[0].hour == 5


def test_holiday_nan_indicator_and_nse_closed_roll_forward() -> None:
    nse_days = [date(2024, 11, 4), date(2024, 11, 5), date(2024, 11, 6)]
    # Suppose 2024-11-05 is an NSE holiday in this test list
    nse_days_hol = [date(2024, 11, 4), date(2024, 11, 6)]
    assert map_foreign_date_to_nse_day(date(2024, 11, 5), nse_days_hol) == date(2024, 11, 6)

    # Foreign holiday on 2024-11-05 (row missing for n225) -> NaN + missing=1.0, NEVER forward-filled!
    n225 = pd.DataFrame(
        [
            {"trade_date": date(2024, 11, 1), "open": 38000.0, "close": 38200.0},
            {"trade_date": date(2024, 11, 4), "open": 38300.0, "close": 38500.0},
            {"trade_date": date(2024, 11, 6), "open": 38600.0, "close": 38700.0},
        ]
    )
    frame, pit_meta = build_asia_feature_frame(nse_days, {"n225": n225})
    row_05 = frame[frame["trade_date"] == date(2024, 11, 5)].iloc[0]
    assert np.isnan(row_05["n225_open_gap"])
    assert row_05["n225_open_gap_missing"] == 1.0
    # 2024-11-04 & 2024-11-06 known_at <= 09:00 IST on every NSE target day
    assert_asia_features_pit_safe(pit_meta)


def test_leak_canary_rejects_same_day_nikkei_close() -> None:
    nse_day = date(2024, 11, 5)
    # 2024-11-05 TSE close is 12:00 IST (> 09:00 IST decision cutoff!)
    _, cl_ist = get_session_times_ist("tse_ose", nse_day)
    bad_meta = [
        {
            "feature": "n225_same_day_close_ret_LEAK_CANARY",
            "nse_trade_date": nse_day.isoformat(),
            "known_at": cl_ist.isoformat(),
            "decision_time": datetime(2024, 11, 5, 9, 0, tzinfo=IST).isoformat(),
        }
    ]
    with pytest.raises(ValueError, match="PIT violation"):
        assert_asia_features_pit_safe(bad_meta)
