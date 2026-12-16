"""Strict IST timezone and zero-lookahead temporal contracts."""

from datetime import datetime, date, time
from typing import Iterable, Sequence, TypeVar
from zoneinfo import ZoneInfo
from pydantic import BaseModel, ConfigDict, model_validator


IST = ZoneInfo("Asia/Kolkata")
UTC = ZoneInfo("UTC")


class LookaheadViolationError(ValueError):
    """Raised when a feature or query accesses data with known_at > decision_time."""


def ensure_ist(dt: datetime) -> datetime:
    """Ensure a datetime is timezone-aware and normalized to Asia/Kolkata (+05:30)."""
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"Naive datetime rejected by temporal contract: {dt.isoformat()}")
    return dt.astimezone(IST)


def combine_ist(d: date, t_str: str) -> datetime:
    """Combine a date and HH:MM:SS string into an IST-aware datetime."""
    parts = [int(p) for p in t_str.split(":")]
    hh, mm = parts[0], parts[1]
    ss = parts[2] if len(parts) > 2 else 0
    return datetime.combine(d, time(hh, mm, ss), tzinfo=IST)


class TemporalRecord(BaseModel):
    """Base model enforcing timezone-aware IST event_time and known_at."""

    model_config = ConfigDict(frozen=True)

    event_time: datetime
    known_at: datetime

    @model_validator(mode="after")
    def _normalize_timezones(self) -> "TemporalRecord":
        ev = ensure_ist(self.event_time)
        kn = ensure_ist(self.known_at)
        object.__setattr__(self, "event_time", ev)
        object.__setattr__(self, "known_at", kn)
        return self


class PointInTimeRecord(TemporalRecord):
    """Observed market/data record enforcing causal arrival (known_at >= event_time)."""

    @model_validator(mode="after")
    def _validate_temporal_integrity(self) -> "PointInTimeRecord":
        if self.known_at < self.event_time:
            raise ValueError(
                f"known_at ({self.known_at.isoformat()}) cannot precede event_time ({self.event_time.isoformat()})"
            )
        return self


class ScheduledEventBase(TemporalRecord):
    """Pre-scheduled calendar event whose schedule known_at may precede event_time."""


T = TypeVar("T", bound=TemporalRecord)


def filter_known_at(records: Iterable[T], decision_time: datetime) -> list[T]:
    """Return only records strictly available at or before decision_time (known_at <= decision_time)."""
    dt_ist = ensure_ist(decision_time)
    return [r for r in records if ensure_ist(r.known_at) <= dt_ist]


def assert_no_lookahead(records: Sequence[TemporalRecord], decision_time: datetime) -> None:
    """Hard-fail if any record in the sequence has known_at > decision_time."""
    dt_ist = ensure_ist(decision_time)
    for rec in records:
        if ensure_ist(rec.known_at) > dt_ist:
            raise LookaheadViolationError(
                f"Lookahead detected: record known_at={rec.known_at.isoformat()} > "
                f"decision_time={dt_ist.isoformat()}"
            )
