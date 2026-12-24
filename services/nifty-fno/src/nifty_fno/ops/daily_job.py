"""Phase 15 & Phase 31: Idempotent `daily-job` with catch-up, spread snapshot check, plain status line.

Fetches NSE files (<= 1 req/s, raw retention, manifest append), logs every horizon's prediction,
resolves matured outcomes, catches up missed trading days after downtime, and reports slippage
as ASSUMED until >= 60 recorded bid/ask sessions exist.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import json
import logging
from pathlib import Path
import time
from typing import Any, Optional

import httpx

from nifty_fno.backtest.option_bhavcopy_replay import resolve_slippage_from_spread_model
from nifty_fno.calendar_rules import NSEExpiryCalendar
from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.loaders.nse_bhavcopy import (
    NseArchiveClient,
    UDIFF_CUTOVER_DATE,
    parse_legacy_fo_csv,
    parse_udiff_fo_csv,
)
from nifty_fno.loaders.nse_flows_and_oi import parse_participant_oi_csv
from nifty_fno.ml.registry import (
    compute_file_sha256,
    read_per_file_manifest_csv_gz,
    write_per_file_manifest_csv_gz,
)
from nifty_fno.models.time_contracts import IST
from nifty_fno.settings import AppSettings
from nifty_fno.storage.parquet_store import ParquetArchiveStore

PARSER_VERSION = "nse-parser-v2"


def _append_manifest_row(csv_gz_path: Path, row: dict[str, Any]) -> None:
    existing = read_per_file_manifest_csv_gz(csv_gz_path) if csv_gz_path.exists() else []
    key = (str(row.get("trade_date", "")), str(row.get("relative_path", "")), str(row.get("artifact_kind", "")))
    filtered = [
        r
        for r in existing
        if (str(r.get("trade_date", "")), str(r.get("relative_path", "")), str(r.get("artifact_kind", ""))) != key
    ]
    filtered.append({k: str(v) if v is not None else "" for k, v in row.items()})
    write_per_file_manifest_csv_gz(filtered, csv_gz_path)


def _setup_file_logger(log_file: Path) -> logging.Logger:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"nifty_fno.daily_job.{log_file.stem}")
    logger.setLevel(logging.INFO)
    if not any(isinstance(h, logging.FileHandler) and Path(h.baseFilename) == log_file.resolve() for h in logger.handlers):
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(fh)
    return logger


def ensure_daily_job_logged_on_trading_day(
    *,
    trade_date: date,
    is_trading_day: bool,
    logged_count: int,
) -> None:
    """Phase 23 (G1): Fail non-zero if `daily-job` logged 0 predictions on an NSE trading day."""
    if is_trading_day and int(logged_count) <= 0:
        raise RuntimeError(
            f"daily-job failed on trading day {trade_date.isoformat()}: 0 predictions logged."
        )


def read_last_completed_date(state_file: Path) -> Optional[date]:
    if not state_file.exists():
        return None
    try:
        data = json.loads(state_file.read_text(encoding="utf-8"))
        raw = data.get("last_completed_date")
        return date.fromisoformat(str(raw)) if raw else None
    except Exception:
        return None


def write_last_completed_date(state_file: Path, completed_date: date) -> None:
    state_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "last_completed_date": completed_date.isoformat(),
        "updated_at_utc": datetime.now(tz=timezone.utc).isoformat(),
    }
    state_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def find_missed_trading_days(
    last_completed_date: Optional[date],
    target_date: date,
    calendar: NSEExpiryCalendar,
    *,
    max_catchup_days: int = 10,
) -> list[date]:
    """Return sorted NSE trading dates in (last_completed_date, target_date], capped to the latest `max_catchup_days`."""
    cap = max(1, int(max_catchup_days))
    if last_completed_date is None or last_completed_date >= target_date:
        return [target_date] if calendar.is_trading_day(target_date) else []
    days: list[date] = []
    cur = last_completed_date + timedelta(days=1)
    while cur <= target_date:
        if calendar.is_trading_day(cur):
            days.append(cur)
        cur += timedelta(days=1)
    if len(days) > cap:
        days = days[-cap:]
    return days


def record_bid_ask_snapshot_if_configured(settings: AppSettings, trade_date: date) -> str:
    """Check broker credential availability for option bid/ask snapshot recording (never fabricates quotes)."""
    configured = settings.safe_summary().get("providers_configured") or {}
    if isinstance(configured, dict) and any(bool(v) for v in configured.values()):
        # Live broker read-only credentials exist; actual polling runs through the chain recorder CLI/scheduler.
        return "READY_BROKER_CONFIGURED"
    return "SKIPPED_NO_CREDENTIALS"


def _read_spread_sessions(spread_model_path: Optional[Path]) -> int:
    if spread_model_path is None or not spread_model_path.exists():
        return 0
    try:
        data = json.loads(spread_model_path.read_text(encoding="utf-8"))
        return int(data.get("recorded_sessions", 0))
    except Exception:
        return 0


def format_plain_status_line(summary: dict[str, Any]) -> str:
    """Return a single plain-English status line for logs, console output, and Task Scheduler checks."""
    rc = int(summary.get("exit_code", 1))
    state = "OK" if rc == 0 else ("PARTIAL" if rc == 2 else "ERROR")
    catchup_n = len(summary.get("catchup_dates") or [summary.get("trade_date")])
    pred_n = int(summary.get("predictions_logged_count", 0))
    res_n = int(summary.get("outcomes_resolved_count", 0))
    spreads = str(summary.get("spread_snapshot_status", "SKIPPED_NO_CREDENTIALS"))
    slip_lbl = str(summary.get("slippage_label", "ASSUMED"))
    sess = int(summary.get("spread_recorded_sessions", 0))
    return (
        f"DAILY_JOB {state} | date={summary.get('trade_date')} | catchup={catchup_n}d | "
        f"predictions_logged={pred_n} | resolved={res_n} | spreads={spreads} | "
        f"slippage={slip_lbl} ({sess}/60 sessions)"
    )


def _fetch_date_archives(
    *,
    td: date,
    arch_dir: Path,
    man_dir: Path,
    rules: DatedRuleResolver,
    store: ParquetArchiveStore,
    client: Optional[httpx.Client],
    nse_helper: Optional[NseArchiveClient],
    skip_http: bool,
    min_interval_sec: float,
    last_req_ts: float,
    logger: logging.Logger,
) -> tuple[dict[str, dict[str, Any]], bool, bool, float]:
    fetch_results: dict[str, dict[str, Any]] = {}
    partial = False
    hard_error = False

    for ds in ("fo_bhavcopy", "participant_oi"):
        part_pq = arch_dir / ds / f"date={td.isoformat()}" / "data.parquet"
        if part_pq.exists():
            fetch_results[ds] = {"status": "SKIPPED_EXISTING", "path": str(part_pq)}
            logger.info("[%s] %s SKIPPED_EXISTING", ds, td.isoformat())
            continue
        if skip_http or client is None or nse_helper is None:
            fetch_results[ds] = {"status": "SKIPPED_NO_HTTP"}
            continue

        elapsed = time.monotonic() - last_req_ts
        if last_req_ts > 0 and elapsed < min_interval_sec:
            time.sleep(min_interval_sec - elapsed)
        url = (
            nse_helper.build_fo_bhavcopy_url_for_date(td)
            if ds == "fo_bhavcopy"
            else nse_helper.build_participant_oi_url(td)
        )
        try:
            resp = client.get(url)
            last_req_ts = time.monotonic()
            fetched_at = datetime.now(tz=timezone.utc).isoformat()
            lm = resp.headers.get("Last-Modified", "") if hasattr(resp, "headers") else ""
            etag = resp.headers.get("ETag", "") if hasattr(resp, "headers") else ""
            if resp.status_code != 200 or not resp.content:
                partial = True
                _append_manifest_row(
                    man_dir / f"nse_{ds}_files.csv.gz",
                    {
                        "trade_date": td.isoformat(),
                        "url": url,
                        "http_status": resp.status_code,
                        "bytes": 0,
                        "sha256": "",
                        "fetched_at": fetched_at,
                        "last_modified": lm,
                        "etag": etag,
                        "parser_version": PARSER_VERSION,
                        "artifact_kind": "http_failure",
                        "relative_path": "",
                    },
                )
                fetch_results[ds] = {"status": f"HTTP_{resp.status_code}", "url": url}
                logger.warning("[%s] %s HTTP %s for %s", ds, td.isoformat(), resp.status_code, url)
                continue

            raw_bytes = resp.content
            ext = ".zip" if raw_bytes[:2] == b"PK" else ".csv"
            raw_path = arch_dir / "raw" / ds / f"{td.isoformat()}{ext}"
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            raw_path.write_bytes(raw_bytes)
            raw_sha = compute_file_sha256(raw_path)

            if ds == "fo_bhavcopy":
                if td < UDIFF_CUTOVER_DATE and (raw_bytes[:2] == b"PK" or b"INSTRUMENT" in raw_bytes[:200]):
                    recs = parse_legacy_fo_csv(raw_bytes, rules, symbols_filter=("NIFTY",), default_release_time_ist="23:00:00")
                else:
                    recs = parse_udiff_fo_csv(raw_bytes, rules, symbols_filter=("NIFTY",), default_release_time_ist="23:00:00")
            else:
                recs = parse_participant_oi_csv(
                    raw_bytes.decode("utf-8", errors="replace"),
                    td,
                    rules,
                    default_release_time_ist="23:00:00",
                )

            if recs:
                store.write_partition(ds, td, [r.model_dump(mode="python") for r in recs])
            _append_manifest_row(
                man_dir / f"nse_{ds}_files.csv.gz",
                {
                    "trade_date": td.isoformat(),
                    "url": url,
                    "http_status": resp.status_code,
                    "bytes": len(raw_bytes),
                    "sha256": raw_sha,
                    "fetched_at": fetched_at,
                    "last_modified": lm,
                    "etag": etag,
                    "parser_version": PARSER_VERSION,
                    "artifact_kind": "raw_http",
                    "relative_path": str(raw_path.resolve()),
                },
            )
            fetch_results[ds] = {"status": "FETCHED_OK", "rows": len(recs), "sha256": raw_sha}
            logger.info("[%s] %s FETCHED_OK rows=%d sha256=%s", ds, td.isoformat(), len(recs), raw_sha[:12])
        except Exception as exc:
            hard_error = True
            fetch_results[ds] = {"status": "ERROR", "error": str(exc)}
            logger.exception("[%s] %s Error: %s", ds, td.isoformat(), exc)

    return fetch_results, partial, hard_error, last_req_ts


def _count_log_db_rows(db_path: Path) -> tuple[int, int]:
    """Return (total_predictions, total_resolved) without raising on missing DB."""
    if not db_path.exists():
        return 0, 0
    try:
        from nifty_fno.storage.prediction_log import PredictionLogStore

        store = PredictionLogStore(db_path)
        with store._connect() as conn:
            p_n = int(conn.execute("SELECT COUNT(*) FROM predictions_log").fetchone()[0])
            r_n = int(conn.execute("SELECT COUNT(*) FROM prediction_outcomes WHERE status = 'RESOLVED'").fetchone()[0])
            return p_n, r_n
    except Exception:
        return 0, 0


def run_daily_job(
    *,
    settings: AppSettings,
    target_date: Optional[date] = None,
    archive_base: Optional[Path] = None,
    manifests_dir: Optional[Path] = None,
    log_file: Optional[Path] = None,
    state_file: Optional[Path] = None,
    spread_model_path: Optional[Path] = None,
    min_interval_sec: float = 1.05,
    skip_http: bool = False,
    skip_predictions: bool = False,
    catch_up_missed_days: bool = True,
    max_catchup_days: int = 10,
    http_client: Optional[httpx.Client] = None,
) -> dict[str, Any]:
    """
    Idempotent daily pipeline with catch-up across missed trading days:
      1. Catch up missed trading days since `state_file` (capped at `max_catchup_days`), fetching
         NSE `fo_bhavcopy` & `participant_oi` at <= 1 req/s, retaining raw bytes, appending manifests.
      2. Check broker credential status for option bid/ask snapshots (never fabricates quotes).
      3. Log predictions for every horizon to `settings.resolved_prediction_log_db_path()`.
      4. Resolve due prediction outcomes using `NSEExpiryCalendar`.
      5. Emit a plain single-line `status_line` keeping slippage labeled `ASSUMED` until >= 60 sessions.
    Exit codes: 0=OK, 2=PARTIAL (missing/404 or rejected incomplete predictions), 1=ERROR.
    """
    td = target_date or datetime.now(tz=IST).date()
    arch_dir = archive_base or (settings.service_root / "data" / "nse_archives")
    man_dir = manifests_dir or (settings.service_root / "docs" / "manifests")
    lf = log_file or (settings.service_root / "data" / "logs" / "daily_job.log")
    sf = state_file or (settings.service_root / "data" / "logs" / "daily_job_state.json")
    sp_path = spread_model_path or (settings.service_root / "docs" / "spread_model.json")

    logger = _setup_file_logger(lf)
    rules = DatedRuleResolver(settings.rules_dir)
    calendar = NSEExpiryCalendar(rules)
    store = ParquetArchiveStore(arch_dir)

    last_done = read_last_completed_date(sf) if catch_up_missed_days else None
    if catch_up_missed_days and last_done is not None and last_done < td:
        catchup_dates = find_missed_trading_days(last_done, td, calendar, max_catchup_days=max_catchup_days)
        if not catchup_dates:
            catchup_dates = [td]
    else:
        catchup_dates = [td]

    logger.info(
        "Starting daily-job target=%s catchup_dates=%s (skip_http=%s, skip_predictions=%s)",
        td.isoformat(),
        [d.isoformat() for d in catchup_dates],
        skip_http,
        skip_predictions,
    )

    owns_client = http_client is None and not skip_http
    client = (
        http_client
        if http_client is not None
        else (
            httpx.Client(timeout=20.0, follow_redirects=True, headers=NseArchiveClient.HEADERS)
            if not skip_http
            else None
        )
    )
    nse_helper = NseArchiveClient(client=client) if client is not None else None

    fetch_by_date: dict[str, dict[str, dict[str, Any]]] = {}
    partial = False
    hard_error = False
    last_req_ts = 0.0

    try:
        for d_cur in catchup_dates:
            f_res, f_partial, f_err, last_req_ts = _fetch_date_archives(
                td=d_cur,
                arch_dir=arch_dir,
                man_dir=man_dir,
                rules=rules,
                store=store,
                client=client,
                nse_helper=nse_helper,
                skip_http=skip_http,
                min_interval_sec=min_interval_sec,
                last_req_ts=last_req_ts,
                logger=logger,
            )
            fetch_by_date[d_cur.isoformat()] = f_res
            partial = partial or f_partial
            hard_error = hard_error or f_err

        fetch_results = fetch_by_date.get(td.isoformat(), {})
        spread_snapshot_status = record_bid_ask_snapshot_if_configured(settings, td)
        _, slippage_label = resolve_slippage_from_spread_model(sp_path, min_sessions=60, fallback_pct=0.01)
        spread_sessions = _read_spread_sessions(sp_path)

        log_rc = 0
        res_rc = 0
        before_p, before_r = _count_log_db_rows(settings.resolved_prediction_log_db_path())
        after_p, after_r = before_p, before_r

        if not skip_predictions:
            from nifty_fno.cli import main as cli_main

            log_rc = cli_main(["log-predictions"])
            if log_rc == 2:
                partial = True
            elif log_rc != 0:
                hard_error = True
            res_rc = cli_main(["resolve-outcomes"])
            if res_rc != 0:
                hard_error = True
            after_p, after_r = _count_log_db_rows(settings.resolved_prediction_log_db_path())
            logger.info("Predictions step log_rc=%s resolve_rc=%s delta_preds=%d delta_resolved=%d", log_rc, res_rc, after_p - before_p, after_r - before_r)

        exit_code = 1 if hard_error else (2 if partial else 0)
        if exit_code == 0:
            write_last_completed_date(sf, td)

        summary: dict[str, Any] = {
            "trade_date": td.isoformat(),
            "catchup_dates": [d.isoformat() for d in catchup_dates],
            "exit_code": exit_code,
            "fetch": fetch_results,
            "fetch_by_date": fetch_by_date,
            "log_rc": log_rc,
            "resolve_rc": res_rc,
            "predictions_logged_count": max(0, after_p - before_p),
            "outcomes_resolved_count": max(0, after_r - before_r),
            "spread_snapshot_status": spread_snapshot_status,
            "spread_recorded_sessions": spread_sessions,
            "slippage_label": slippage_label,
            "log_file": str(lf),
            "state_file": str(sf),
        }
        summary["status_line"] = format_plain_status_line(summary)
        logger.info("%s", summary["status_line"])
        return summary
    finally:
        if owns_client and client is not None:
            client.close()
