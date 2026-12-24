"""Phase 31 TDD tests: idempotent catch-up daily-job, plain status line, 60-session ASSUMED slippage, and Task Scheduler XML."""

from __future__ import annotations

from datetime import date
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from nifty_fno.calendar_rules import NSEExpiryCalendar
from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.settings import AppSettings

SERVICE_ROOT = Path(__file__).resolve().parents[1]


class _Empty404Client:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def get(self, url: str) -> object:
        self.calls.append(url)
        return type("Resp", (), {"status_code": 404, "content": b"", "headers": {}})()


def test_find_missed_trading_days_and_catchup_respects_cap() -> None:
    from nifty_fno.ops.daily_job import find_missed_trading_days

    rules = DatedRuleResolver(SERVICE_ROOT / "config" / "rules")
    cal = NSEExpiryCalendar(rules)

    # Mon 2026-12-14 -> Fri 2026-12-18: missed Tue 15, Wed 16, Thu 17, Fri 18
    missed = find_missed_trading_days(date(2026, 12, 14), date(2026, 12, 18), cal)
    assert missed == [date(2026, 12, 15), date(2026, 12, 16), date(2026, 12, 17), date(2026, 12, 18)]

    # Weekend gap: Fri 2026-12-18 -> Mon 2026-12-21 returns only Monday
    assert find_missed_trading_days(date(2026, 12, 18), date(2026, 12, 21), cal) == [date(2026, 12, 21)]

    # Cap respected after long downtime
    capped = find_missed_trading_days(date(2026, 11, 1), date(2026, 12, 18), cal, max_catchup_days=5)
    assert len(capped) == 5
    assert capped[-1] == date(2026, 12, 18)


def test_daily_job_catches_up_idempotently_and_prints_plain_status_line(tmp_path: Path) -> None:
    from nifty_fno.ops.daily_job import run_daily_job, write_last_completed_date

    state_file = tmp_path / "logs" / "daily_job_state.json"
    write_last_completed_date(state_file, date(2026, 12, 16))

    settings = AppSettings(
        data_provider="replay",
        demo_mode=False,
        database_url=f"sqlite:///{(tmp_path / 'p31.db').as_posix()}",
        prediction_log_db_path=tmp_path / "pred_log.db",
        parquet_data_dir=tmp_path / "parquet",
        model_artifacts_dir=tmp_path / "models",
        mlflow_tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
    )
    fake_http = _Empty404Client()

    res1 = run_daily_job(
        settings=settings,
        target_date=date(2026, 12, 18),
        archive_base=tmp_path / "nse_archives",
        manifests_dir=tmp_path / "manifests",
        log_file=tmp_path / "logs" / "daily_job.log",
        state_file=state_file,
        min_interval_sec=0.0,
        skip_predictions=True,
        http_client=fake_http,  # type: ignore[arg-type]
        spread_model_path=tmp_path / "spread_model.json",
    )
    # Two catch-up days: 2026-12-17 and 2026-12-18 (2 datasets per day = 4 GETs)
    assert res1["catchup_dates"] == ["2026-12-17", "2026-12-18"]
    assert len(fake_http.calls) == 4
    assert res1["spread_snapshot_status"] == "SKIPPED_NO_CREDENTIALS"
    assert res1["slippage_label"] == "ASSUMED"
    assert "status_line" in res1
    line = str(res1["status_line"])
    assert "\n" not in line
    assert "date=2026-12-18" in line
    assert "catchup=2d" in line
    assert "spreads=SKIPPED_NO_CREDENTIALS" in line
    assert "slippage=ASSUMED" in line

    # Re-run on same date when state was NOT falsely advanced on HTTP 404 still works safely,
    # and if state IS at 2026-12-18, catchup_dates is just [2026-12-18]
    write_last_completed_date(state_file, date(2026, 12, 18))
    res2 = run_daily_job(
        settings=settings,
        target_date=date(2026, 12, 18),
        archive_base=tmp_path / "nse_archives",
        manifests_dir=tmp_path / "manifests",
        log_file=tmp_path / "logs" / "daily_job.log",
        state_file=state_file,
        min_interval_sec=0.0,
        skip_predictions=True,
        http_client=_Empty404Client(),  # type: ignore[arg-type]
        spread_model_path=tmp_path / "spread_model.json",
    )
    assert res2["catchup_dates"] == ["2026-12-18"]


def test_slippage_stays_assumed_until_60_sessions(tmp_path: Path) -> None:
    from nifty_fno.backtest.option_bhavcopy_replay import resolve_slippage_from_spread_model

    sp = tmp_path / "spread_model.json"
    # Missing file -> ASSUMED
    _, lbl0 = resolve_slippage_from_spread_model(sp, min_sessions=60, fallback_pct=0.01)
    assert lbl0 == "ASSUMED"

    # 59 sessions -> STILL ASSUMED
    sp.write_text(json.dumps({"recorded_sessions": 59, "overall_median_half_spread_pct": 0.004}), encoding="utf-8")
    _, lbl59 = resolve_slippage_from_spread_model(sp, min_sessions=60, fallback_pct=0.01)
    assert lbl59 == "ASSUMED"

    # 60 sessions -> MEASURED_QUOTES
    sp.write_text(json.dumps({"recorded_sessions": 60, "overall_median_half_spread_pct": 0.004}), encoding="utf-8")
    val60, lbl60 = resolve_slippage_from_spread_model(sp, min_sessions=60, fallback_pct=0.01)
    assert lbl60 == "MEASURED_QUOTES"
    assert val60 == pytest.approx(0.004)


def test_windows_task_scheduler_xml_and_schedule_doc_exist() -> None:
    xml_path = SERVICE_ROOT / "docs" / "nifty_fno_daily_job.xml"
    doc_path = SERVICE_ROOT / "docs" / "DAILY_JOB_SCHEDULE.md"
    assert xml_path.exists(), "Standalone Windows Task Scheduler XML must exist"
    raw_xml = xml_path.read_text(encoding="utf-8")
    root = ET.fromstring(raw_xml)
    assert root.tag.endswith("Task")
    assert "nifty_fno.cli" in raw_xml
    assert "daily-job" in raw_xml

    doc = doc_path.read_text(encoding="utf-8")
    assert "schtasks /Create" in doc
    assert "Register-ScheduledTask" in doc
    assert "ASSUMED" in doc
    assert "60" in doc
