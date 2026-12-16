"""Data quality audit generator reporting gaps, duplicates, staleness, and source coverage."""

from datetime import date, datetime, timedelta
import json
from typing import Any, Literal
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from nifty_fno.calendar_rules import NSEExpiryCalendar
from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.db.schema import (
    CashBhavcopyRow,
    ConstituentWeightRow,
    ContractMasterRow,
    FiiDiiFlowRow,
    FoBhavcopyRow,
    FuturesTickRow,
    GlobalCueRow,
    IndiaVixRow,
    IngestionAuditRow,
    MacroEventRow,
    OptionChain1mRow,
    ParticipantOiRow,
)
from nifty_fno.models.market_records import (
    DataGapWindow,
    DataQualityReport,
    DuplicateRecordDetail,
)
from nifty_fno.models.time_contracts import IST, ensure_ist


def _build_expected_minutes(
    calendar: NSEExpiryCalendar,
    start_ist: datetime,
    end_ist: datetime,
    contract_kind: Literal["expiring_index", "non_expiring_fno", "cash"],
) -> list[datetime]:
    s_ist = ensure_ist(start_ist).replace(second=0, microsecond=0)
    e_ist = ensure_ist(end_ist).replace(second=0, microsecond=0)
    curr_date = s_ist.date()
    end_date = e_ist.date()
    expected: list[datetime] = []
    while curr_date <= end_date:
        day_mins = calendar.expected_session_minutes(curr_date, contract_kind=contract_kind)
        for m in day_mins:
            if s_ist <= m <= e_ist:
                expected.append(m)
        curr_date += timedelta(days=1)
    return expected


def _collapse_gaps(missing_minutes: list[datetime]) -> list[DataGapWindow]:
    if not missing_minutes:
        return []
    ordered = sorted(missing_minutes)
    windows: list[DataGapWindow] = []
    run_start = ordered[0]
    run_prev = ordered[0]
    count = 1
    for ts in ordered[1:]:
        if ts - run_prev == timedelta(minutes=1):
            run_prev = ts
            count += 1
        else:
            windows.append(
                DataGapWindow(
                    gap_start_ist=run_start,
                    gap_end_ist=run_prev,
                    missing_minutes=count,
                )
            )
            run_start = ts
            run_prev = ts
            count = 1
    windows.append(
        DataGapWindow(
            gap_start_ist=run_start,
            gap_end_ist=run_prev,
            missing_minutes=count,
        )
    )
    return windows


def _collect_source_coverage(session: Session) -> dict[str, dict[str, Any]]:
    tables = {
        "option_chain_1m": (OptionChain1mRow, OptionChain1mRow.event_time),
        "futures_ticks_1m": (FuturesTickRow, FuturesTickRow.event_time),
        "cash_bhavcopy": (CashBhavcopyRow, CashBhavcopyRow.event_time),
        "fo_bhavcopy": (FoBhavcopyRow, FoBhavcopyRow.event_time),
        "india_vix": (IndiaVixRow, IndiaVixRow.event_time),
        "constituent_weights": (ConstituentWeightRow, ConstituentWeightRow.event_time),
        "fii_dii_flows": (FiiDiiFlowRow, FiiDiiFlowRow.event_time),
        "participant_oi": (ParticipantOiRow, ParticipantOiRow.event_time),
        "global_cues": (GlobalCueRow, GlobalCueRow.event_time),
        "macro_events": (MacroEventRow, MacroEventRow.event_time),
    }
    coverage: dict[str, dict[str, Any]] = {}
    for name, (model, time_col) in tables.items():
        cnt = session.scalar(select(func.count()).select_from(model)) or 0
        min_dt = session.scalar(select(func.min(time_col))) if cnt else None
        max_dt = session.scalar(select(func.max(time_col))) if cnt else None
        coverage[name] = {
            "rows": int(cnt),
            "min_event_time_ist": min_dt.isoformat() if isinstance(min_dt, datetime) else None,
            "max_event_time_ist": max_dt.isoformat() if isinstance(max_dt, datetime) else None,
            "status": "AVAILABLE" if cnt > 0 else "EMPTY",
        }
    master_total = session.scalar(select(func.count()).select_from(ContractMasterRow)) or 0
    master_expired = (
        session.scalar(
            select(func.count())
            .select_from(ContractMasterRow)
            .where(ContractMasterRow.is_expired.is_(True))
        )
        or 0
    )
    coverage["contract_master"] = {
        "rows": int(master_total),
        "expired_contracts_retained": int(master_expired),
        "status": "AVAILABLE" if master_total > 0 else "EMPTY",
    }
    return coverage


def generate_data_quality_report(
    *,
    session: Session,
    calendar: NSEExpiryCalendar,
    start_ist: datetime,
    end_ist: datetime,
    contract_kind: Literal["expiring_index", "non_expiring_fno", "cash"] = "non_expiring_fno",
) -> DataQualityReport:
    """Build Phase 1 audit report highlighting exact missing-minute gaps and duplicate records."""
    s_ist = ensure_ist(start_ist)
    e_ist = ensure_ist(end_ist)
    expected = _build_expected_minutes(calendar, s_ist, e_ist, contract_kind=contract_kind)

    observed_rows = session.scalars(
        select(OptionChain1mRow.event_time)
        .where(OptionChain1mRow.event_time >= s_ist, OptionChain1mRow.event_time <= e_ist)
        .distinct()
    ).all()
    observed_set = {ensure_ist(dt).replace(second=0, microsecond=0) for dt in observed_rows}
    expected_set = set(expected)
    missing = [m for m in expected if m not in observed_set]
    gaps = _collapse_gaps(missing)

    stored_unique = (
        session.scalar(
            select(func.count())
            .select_from(OptionChain1mRow)
            .where(OptionChain1mRow.event_time >= s_ist, OptionChain1mRow.event_time <= e_ist)
        )
        or 0
    )

    audits = session.scalars(
        select(IngestionAuditRow).where(IngestionAuditRow.dataset == "option_chain_1m")
    ).all()
    raw_seen = sum(a.raw_rows_seen for a in audits)
    dup_total = sum(a.duplicate_rows_detected for a in audits)
    stale_total = sum(a.stale_rows_detected for a in audits)
    lookahead_total = sum(a.lookahead_rejected for a in audits)

    dup_details: list[DuplicateRecordDetail] = []
    for audit in audits:
        try:
            items = json.loads(audit.duplicate_details_json or "[]")
        except json.JSONDecodeError:
            items = []
        for item in items:
            try:
                dup_details.append(DuplicateRecordDetail(**item))
            except Exception:
                continue

    return DataQualityReport(
        generated_at_ist=datetime.now(tz=IST),
        session_start_ist=s_ist,
        session_end_ist=e_ist,
        expected_minutes=len(expected_set),
        observed_minutes=len(observed_set.intersection(expected_set)) if expected_set else len(observed_set),
        missing_minutes_count=len(missing),
        gaps=gaps,
        total_raw_rows_seen=int(raw_seen),
        stored_unique_rows=int(stored_unique),
        duplicate_rows_detected=int(dup_total),
        duplicates=dup_details,
        stale_rows_count=int(stale_total),
        lookahead_violations_count=int(lookahead_total),
        source_coverage=_collect_source_coverage(session),
    )


def format_quality_report_text(report: DataQualityReport) -> str:
    """Format a human-readable Phase 1 Data Quality Report highlighting gaps & duplicates."""
    lines = [
        "=== NIFTY 50 F&O PHASE 1 DATA QUALITY REPORT ===",
        f"Generated (IST):      {report.generated_at_ist.isoformat()}",
        f"Window (IST):         {report.session_start_ist.isoformat()} -> {report.session_end_ist.isoformat()}",
        f"Expected Minutes:     {report.expected_minutes}",
        f"Observed Minutes:     {report.observed_minutes}",
        f"Missing Minutes:      {report.missing_minutes_count} across {len(report.gaps)} gap window(s)",
        f"Raw Option Rows Seen: {report.total_raw_rows_seen}",
        f"Stored Unique Rows:   {report.stored_unique_rows}",
        f"Duplicates Detected:  {report.duplicate_rows_detected}",
        f"Stale Snapshots:      {report.stale_rows_count}",
        f"Lookahead Rejected:   {report.lookahead_violations_count}",
        "",
        "--- Gaps ---",
    ]
    if not report.gaps:
        lines.append("  None")
    else:
        for g in report.gaps:
            lines.append(
                f"  * {g.gap_start_ist.isoformat()} .. {g.gap_end_ist.isoformat()} ({g.missing_minutes} min)"
            )
    lines.append("")
    lines.append("--- Duplicates ---")
    if not report.duplicates:
        lines.append("  None")
    else:
        for d in report.duplicates:
            lines.append(
                f"  * {d.event_time_ist.isoformat()} | {d.expiry_date.isoformat()} | "
                f"{int(d.strike)} {d.option_type} | count={d.occurrence_count}"
            )
    lines.append("")
    lines.append("--- Source Coverage ---")
    for name, info in report.source_coverage.items():
        lines.append(f"  * {name}: status={info['status']} rows={info['rows']}")
    return "\n".join(lines)
