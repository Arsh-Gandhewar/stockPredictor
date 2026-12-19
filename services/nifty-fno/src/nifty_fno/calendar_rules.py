"""NSE trading calendar and dated weekly/monthly NIFTY expiry resolver."""

import calendar
from datetime import date, datetime, timedelta
from typing import Literal

from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.models.time_contracts import combine_ist, ensure_ist


class NSEExpiryCalendar:
    """Resolves NSE trading sessions, holidays, and holiday-shifted NIFTY expiries from config."""

    def __init__(self, rules: DatedRuleResolver) -> None:
        self.rules = rules

    def is_trading_day(self, d: date) -> bool:
        """True if weekday (Mon-Fri) and not listed as closed in nse_holidays.yaml."""
        if d.weekday() >= 5:
            return False
        holiday = self.rules.holidays.get(d)
        if holiday and holiday.get("trading_closed", True):
            return False
        return True

    def previous_trading_day(self, d: date, inclusive: bool = False) -> date:
        """Step backward to the nearest active NSE trading day."""
        curr = d if inclusive else d - timedelta(days=1)
        while not self.is_trading_day(curr):
            curr -= timedelta(days=1)
        return curr

    def next_trading_day(self, d: date, inclusive: bool = False) -> date:
        """Step forward to the nearest active NSE trading day."""
        curr = d if inclusive else d + timedelta(days=1)
        while not self.is_trading_day(curr):
            curr += timedelta(days=1)
        return curr

    def add_trading_days(self, d: date, n: int) -> date:
        """Advance strictly by `n` active NSE trading sessions (skipping weekends & holidays)."""
        if n < 0:
            raise ValueError(f"n must be >= 0, got {n}")
        curr = d
        remaining = int(n)
        while remaining > 0:
            curr += timedelta(days=1)
            if self.is_trading_day(curr):
                remaining -= 1
        return curr

    def trading_days_between(self, start: date, end: date) -> list[date]:
        """Return ordered trading dates in [start, end]."""
        if start > end:
            return []
        out: list[date] = []
        curr = start
        while curr <= end:
            if self.is_trading_day(curr):
                out.append(curr)
            curr += timedelta(days=1)
        return out

    def _resolve_target_expiry(self, target_day: date) -> date:
        rule = self.rules.get_expiry_rule(target_day)
        if self.is_trading_day(target_day):
            return target_day
        if rule.holiday_shift == "earlier":
            return self.previous_trading_day(target_day, inclusive=False)
        return self.next_trading_day(target_day, inclusive=False)

    def get_weekly_expiry(self, as_of: date | datetime) -> date:
        """Return the active weekly NIFTY expiry date on or after `as_of`."""
        ref = ensure_ist(as_of).date() if isinstance(as_of, datetime) else as_of
        rule = self.rules.get_expiry_rule(ref)
        days_ahead = (rule.weekly_expiry_weekday - ref.weekday()) % 7
        candidate_target = ref + timedelta(days=days_ahead)
        resolved = self._resolve_target_expiry(candidate_target)
        # If holiday shifted this week's expiry before `ref`, advance to next week's cycle.
        if resolved < ref:
            next_week_target = candidate_target + timedelta(days=7)
            resolved = self._resolve_target_expiry(next_week_target)
        return resolved

    def get_monthly_expiry(self, year: int, month: int) -> date:
        """Return the NIFTY monthly expiry date for (year, month) per dated weekday rule."""
        last_dom = calendar.monthrange(year, month)[1]
        last_date = date(year, month, last_dom)
        rule = self.rules.get_expiry_rule(last_date)
        offset = (last_date.weekday() - rule.monthly_expiry_weekday) % 7
        target_weekday_date = last_date - timedelta(days=offset)
        return self._resolve_target_expiry(target_weekday_date)

    def get_active_monthly_expiry(self, as_of: date | datetime) -> date:
        """Return the nearest monthly expiry on or after `as_of`."""
        ref = ensure_ist(as_of).date() if isinstance(as_of, datetime) else as_of
        exp = self.get_monthly_expiry(ref.year, ref.month)
        if exp < ref:
            next_month = ref.month + 1 if ref.month < 12 else 1
            next_year = ref.year if ref.month < 12 else ref.year + 1
            exp = self.get_monthly_expiry(next_year, next_month)
        return exp

    def is_expiry_day(self, d: date) -> bool:
        """True if `d` is a NIFTY weekly or monthly expiry session."""
        return self.is_trading_day(d) and self.get_weekly_expiry(d) == d

    def get_session_window(
        self,
        d: date,
        contract_kind: Literal["expiring_index", "non_expiring_fno", "cash"] = "non_expiring_fno",
    ) -> tuple[datetime, datetime]:
        """Return (session_open_ist, session_close_ist) respecting post-2026-12-07 15:30/15:45 split."""
        sess = self.rules.get_session_rule(d)
        start_dt = combine_ist(d, sess.market_open_ist)
        if contract_kind == "cash":
            close_str = sess.cash_close_ist
        elif contract_kind == "expiring_index":
            close_str = sess.expiring_index_close_ist
        else:
            close_str = sess.non_expiring_fno_close_ist
        return start_dt, combine_ist(d, close_str)

    def expected_session_minutes(
        self,
        d: date,
        contract_kind: Literal["expiring_index", "non_expiring_fno", "cash"] = "non_expiring_fno",
    ) -> list[datetime]:
        """Enumerate 1-minute bucket timestamps in [open, close) for an active trading day."""
        if not self.is_trading_day(d):
            return []
        start_dt, close_dt = self.get_session_window(d, contract_kind=contract_kind)
        minutes: list[datetime] = []
        curr = start_dt
        while curr < close_dt:
            minutes.append(curr)
            curr += timedelta(minutes=1)
        return minutes
