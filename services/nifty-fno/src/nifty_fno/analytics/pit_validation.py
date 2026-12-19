"""Full point-in-time (PIT) and OHLCV integrity validator."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional
import numpy as np
import pandas as pd

from nifty_fno.models.time_contracts import ensure_ist


@dataclass(frozen=True)
class PitValidationReport:
    valid: bool
    row_count: int
    duplicates_count: int
    out_of_order_count: int
    future_known_at_count: int
    invalid_ohlc_count: int
    stale: bool
    issues: list[str] = field(default_factory=list)


def validate_ohlcv_pit_frame(
    df: pd.DataFrame,
    *,
    decision_time: Optional[datetime] = None,
    max_staleness_sec: Optional[float] = None,
) -> PitValidationReport:
    """Validate event_time, known_at, ordering, duplicates, staleness, and OHLC sanity."""
    issues: list[str] = []
    if df.empty:
        return PitValidationReport(False, 0, 0, 0, 0, 0, True, ["EMPTY_FRAME"])

    required = ("event_time", "known_at", "open", "high", "low", "close")
    missing = [c for c in required if c not in df.columns]
    if missing:
        return PitValidationReport(False, len(df), 0, 0, 0, 0, True, [f"MISSING_COLUMNS:{missing}"])

    ev = pd.to_datetime(df["event_time"])
    kn = pd.to_datetime(df["known_at"])
    if ev.dt.tz is None or kn.dt.tz is None:
        issues.append("NAIVE_TIMESTAMP")

    dup_count = int(ev.duplicated().sum())
    if dup_count > 0:
        issues.append(f"DUPLICATE_EVENT_TIME:{dup_count}")

    ooo_count = int((ev.diff().dt.total_seconds() < 0).sum()) if len(ev) > 1 else 0
    if ooo_count > 0:
        issues.append(f"OUT_OF_ORDER:{ooo_count}")

    fut_count = int((kn < ev).sum())
    if fut_count > 0:
        issues.append(f"KNOWN_BEFORE_EVENT:{fut_count}")

    stale = False
    if decision_time is not None:
        ref_dt = ensure_ist(decision_time)
        kn_ist = kn.dt.tz_convert("Asia/Kolkata") if kn.dt.tz is not None else kn.dt.tz_localize("Asia/Kolkata")
        after_dec = int((kn_ist > ref_dt).sum())
        if after_dec > 0:
            fut_count += after_dec
            issues.append(f"KNOWN_AFTER_DECISION_TIME:{after_dec}")
        if max_staleness_sec is not None and len(kn_ist) > 0:
            age_s = (ref_dt - kn_ist.max().to_pydatetime()).total_seconds()
            if age_s > max_staleness_sec:
                stale = True
                issues.append(f"STALE_FEED:{age_s:.0f}s>{max_staleness_sec:.0f}s")

    op = df["open"].astype(float).to_numpy()
    hi = df["high"].astype(float).to_numpy()
    lo = df["low"].astype(float).to_numpy()
    cl = df["close"].astype(float).to_numpy()
    invalid_ohlc = int(
        np.sum(
            ~np.isfinite(op)
            | ~np.isfinite(hi)
            | ~np.isfinite(lo)
            | ~np.isfinite(cl)
            | (cl <= 0)
            | (lo > hi)
            | (hi < np.maximum(op, cl) - 1e-6)
            | (lo > np.minimum(op, cl) + 1e-6)
        )
    )
    if invalid_ohlc > 0:
        issues.append(f"INVALID_OHLC:{invalid_ohlc}")

    return PitValidationReport(
        valid=len(issues) == 0,
        row_count=len(df),
        duplicates_count=dup_count,
        out_of_order_count=ooo_count,
        future_known_at_count=fut_count,
        invalid_ohlc_count=invalid_ohlc,
        stale=stale,
        issues=issues,
    )
