"""Tests for NSE 2024-2026 holiday calendar and holiday-shifted expiries."""

from datetime import date
from pathlib import Path
import pytest

from nifty_fno.calendar_rules import NSEExpiryCalendar
from nifty_fno.config_loader import DatedRuleResolver


RULES_DIR = Path(__file__).resolve().parents[1] / "config" / "rules"


@pytest.fixture
def calendar() -> NSEExpiryCalendar:
    return NSEExpiryCalendar(DatedRuleResolver(RULES_DIR))


def test_nse_2026_official_holidays_detected(calendar: NSEExpiryCalendar) -> None:
    # Verified official 2026 weekday closures including Jan 15 election and Tuesday festivals.
    for d in (
        date(2026, 1, 15),
        date(2026, 1, 26),
        date(2026, 3, 3),   # Holi (Tuesday)
        date(2026, 3, 26),  # Shri Ram Navami
        date(2026, 3, 31),  # Shri Mahavir Jayanti (Tuesday)
        date(2026, 4, 14),  # Dr. Ambedkar Jayanti (Tuesday)
        date(2026, 6, 26),  # Muharram
        date(2026, 9, 14),  # Ganesh Chaturthi
        date(2026, 10, 20), # Dussehra (Tuesday)
        date(2026, 11, 10), # Diwali-Balipratipada (Tuesday)
        date(2026, 11, 24), # Guru Nanak Jayanti (Tuesday)
    ):
        assert not calendar.is_trading_day(d), f"{d} must be closed per NSE 2026 calendar"


def test_tuesday_expiry_holiday_shifts_earlier(calendar: NSEExpiryCalendar) -> None:
    # March 3, 2026 (Tue Holi) -> Monday March 2, 2026
    assert calendar.get_weekly_expiry(date(2026, 2, 27)) == date(2026, 3, 2)
    # March 31, 2026 (Tue Mahavir Jayanti) -> Monthly & weekly shift to Monday March 30, 2026
    assert calendar.get_monthly_expiry(2026, 3) == date(2026, 3, 30)
    assert calendar.get_weekly_expiry(date(2026, 3, 27)) == date(2026, 3, 30)
    # April 14, 2026 (Tue Ambedkar Jayanti) -> Monday April 13, 2026
    assert calendar.get_weekly_expiry(date(2026, 4, 10)) == date(2026, 4, 13)
    # Oct 20, 2026 (Tue Dussehra) -> Monday Oct 19, 2026
    assert calendar.get_weekly_expiry(date(2026, 10, 16)) == date(2026, 10, 19)
    # Nov 24, 2026 (Tue Guru Nanak Jayanti) -> Monthly expiry shifts to Monday Nov 23, 2026
    assert calendar.get_monthly_expiry(2026, 11) == date(2026, 11, 23)


def test_pre_sept_2025_thursday_expiry_and_holiday_shift(calendar: NSEExpiryCalendar) -> None:
    # April 10, 2025 was Thursday Mahavir Jayanti -> shifted to Wednesday April 9, 2025
    assert calendar.get_weekly_expiry(date(2025, 4, 7)) == date(2025, 4, 9)
    # Regular December 2026 Tuesday expiry
    assert calendar.get_weekly_expiry(date(2026, 12, 16)) == date(2026, 12, 22)
    assert calendar.get_monthly_expiry(2026, 12) == date(2026, 12, 29)


def test_post_dec_7_2026_expected_session_minutes(calendar: NSEExpiryCalendar) -> None:
    exp_day = date(2026, 12, 15)  # Tuesday
    exp_mins = calendar.expected_session_minutes(exp_day, contract_kind="expiring_index")
    non_exp_mins = calendar.expected_session_minutes(exp_day, contract_kind="non_expiring_fno")
    assert len(exp_mins) == 375      # 09:15..15:29
    assert len(non_exp_mins) == 390  # 09:15..15:44
