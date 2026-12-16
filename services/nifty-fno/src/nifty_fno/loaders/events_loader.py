"""Event calendar loaders (dated RBI/Budget/FOMC/CPI schedules + NSE corporate board meetings)."""

from datetime import datetime
from typing import Any, Optional
import pandas as pd

from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.models.market_records import MacroEventRecord
from nifty_fno.models.time_contracts import IST, combine_ist, ensure_ist


def load_dated_macro_events(
    rules: DatedRuleResolver,
    *,
    decision_time: Optional[datetime] = None,
) -> list[MacroEventRecord]:
    """Load pre-scheduled RBI MPC, Union Budget, Fed FOMC, and US CPI dates from dated YAML."""
    cfg_events = rules.get_macro_events(decision_time=decision_time)
    return [
        MacroEventRecord(
            event_id=e.event_id,
            title=e.title,
            category=e.category,
            country=e.country,
            event_time=e.event_time,
            known_at=e.known_at,
            source=e.source,
            impact="HIGH",
        )
        for e in cfg_events
    ]


def parse_nse_corporate_results_json(
    items: list[dict[str, Any]],
    *,
    known_at: Optional[datetime] = None,
) -> list[MacroEventRecord]:
    """Parse NSE corporate board-meeting / results announcements keeping strict known_at."""
    now_ist = ensure_ist(known_at) if known_at else datetime.now(tz=IST)
    out: list[MacroEventRecord] = []
    for item in items:
        sym = str(item.get("symbol") or "").strip().upper()
        purpose = str(item.get("purpose") or item.get("subject") or "").strip()
        if not sym or not purpose:
            continue
        raw_ev = str(item.get("bm_date") or item.get("meetingDate") or item.get("meeting_date") or "").strip()
        if not raw_ev:
            continue
        ev_date = pd.Timestamp(raw_ev).date()
        ev_dt = combine_ist(ev_date, "15:30:00")

        raw_kn = item.get("an_dt") or item.get("broadcastDate") or item.get("broadcast_time")
        if raw_kn:
            kn_parsed = pd.Timestamp(str(raw_kn)).to_pydatetime()
            kn_dt = kn_parsed.replace(tzinfo=IST) if kn_parsed.tzinfo is None else ensure_ist(kn_parsed)
        else:
            kn_dt = now_ist

        # Ensure causal validity if meeting occurred before announcement archive timestamp.
        if kn_dt > ev_dt:
            ev_dt = kn_dt

        out.append(
            MacroEventRecord(
                event_id=f"NSE-CORP-{sym}-{ev_date.isoformat()}",
                title=f"{sym}: {purpose}",
                category="MAJOR_RESULTS",
                country="IN",
                event_time=ev_dt,
                known_at=kn_dt,
                source="nse_corporate_board_meetings",
                impact="MEDIUM",
            )
        )
    return out
