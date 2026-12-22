"""Phase 15: Idempotent `daily-job` fetching day's NSE files (<=1 req/s, raw retention, manifest append), logging & resolving."""

from __future__ import annotations

from datetime import date, datetime, timezone
import json
import logging
from pathlib import Path
import time
from typing import Any, Optional

import httpx
import pandas as pd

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
    # Deduplicate cleanly by (trade_date, relative_path, artifact_kind)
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


def run_daily_job(
    *,
    settings: AppSettings,
    target_date: Optional[date] = None,
    archive_base: Optional[Path] = None,
    manifests_dir: Optional[Path] = None,
    log_file: Optional[Path] = None,
    min_interval_sec: float = 1.05,
    skip_http: bool = False,
    skip_predictions: bool = False,
    http_client: Optional[httpx.Client] = None,
) -> dict[str, Any]:
    """
    Idempotent daily pipeline:
      1. Fetch `target_date` NSE `fo_bhavcopy` & `participant_oi` at <= 1 req/s, retain raw bytes,
         and append exact per-file provenance row to `docs/manifests/nse_<ds>_files.csv.gz`.
      2. Log complete horizon predictions to `settings.resolved_prediction_log_db_path()`.
      3. Resolve due prediction outcomes using `NSEExpiryCalendar`.
    Exit codes: 0=OK, 2=PARTIAL (missing/404 or rejected incomplete predictions), 1=ERROR.
    """
    td = target_date or datetime.now(tz=IST).date()
    arch_dir = archive_base or (settings.service_root / "data" / "nse_archives")
    man_dir = manifests_dir or (settings.service_root / "docs" / "manifests")
    lf = log_file or (settings.service_root / "data" / "logs" / "daily_job.log")
    logger = _setup_file_logger(lf)
    logger.info("Starting daily-job for trade_date=%s (skip_http=%s, skip_predictions=%s)", td.isoformat(), skip_http, skip_predictions)

    rules = DatedRuleResolver(settings.rules_dir)
    calendar = NSEExpiryCalendar(rules)
    store = ParquetArchiveStore(arch_dir)

    owns_client = http_client is None and not skip_http
    client = http_client if http_client is not None else (httpx.Client(timeout=20.0, follow_redirects=True, headers=NseArchiveClient.HEADERS) if not skip_http else None)
    nse_helper = NseArchiveClient(client=client) if client is not None else None

    fetch_results: dict[str, dict[str, Any]] = {}
    partial = False
    hard_error = False
    last_req_ts = 0.0

    try:
        for ds in ("fo_bhavcopy", "participant_oi"):
            part_pq = arch_dir / ds / f"date={td.isoformat()}" / "data.parquet"
            if part_pq.exists():
                fetch_results[ds] = {"status": "SKIPPED_EXISTING", "path": str(part_pq)}
                logger.info("[%s] SKIPPED_EXISTING (%s)", ds, td.isoformat())
                continue
            if skip_http or client is None or nse_helper is None:
                fetch_results[ds] = {"status": "SKIPPED_NO_HTTP"}
                continue

            # Throttle strictly <= 1 req/sec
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
                    logger.warning("[%s] HTTP %s for %s", ds, resp.status_code, url)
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
                    recs = parse_participant_oi_csv(raw_bytes.decode("utf-8", errors="replace"), td, rules, default_release_time_ist="23:00:00")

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
                logger.info("[%s] FETCHED_OK rows=%d sha256=%s", ds, len(recs), raw_sha[:12])
            except Exception as exc:
                hard_error = True
                fetch_results[ds] = {"status": "ERROR", "error": str(exc)}
                logger.exception("[%s] Error: %s", ds, exc)

        log_rc = 0
        res_rc = 0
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
            logger.info("Predictions step log_rc=%s resolve_rc=%s", log_rc, res_rc)

        exit_code = 1 if hard_error else (2 if partial else 0)
        summary = {
            "trade_date": td.isoformat(),
            "exit_code": exit_code,
            "fetch": fetch_results,
            "log_rc": log_rc,
            "resolve_rc": res_rc,
            "log_file": str(lf),
        }
        logger.info("daily-job finished: %s", json.dumps(summary))
        return summary
    finally:
        if owns_client and client is not None:
            client.close()
