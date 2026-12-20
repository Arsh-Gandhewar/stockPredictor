"""Phase 9 resumable, idempotent NSE archive backfill (F&O bhavcopy + participant OI + manual drop-in FII/DII).

Strictly rate-limited (max 1 req/sec + random jitter), exponential backoff on 429/5xx,
records exact HTTP status codes & missing dates without ever fabricating or interpolating data.
"""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Optional

import httpx
import pandas as pd

SERVICE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SERVICE_ROOT.parents[1]
sys.path.insert(0, str(SERVICE_ROOT / "src"))

from nifty_fno.calendar_rules import NSEExpiryCalendar
from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.loaders.nse_bhavcopy import (
    NseArchiveClient,
    UDIFF_CUTOVER_DATE,
    parse_legacy_fo_csv,
    parse_udiff_fo_csv,
)
from nifty_fno.loaders.nse_flows_and_oi import parse_fii_dii_records, parse_participant_oi_csv
from nifty_fno.ml.registry import (
    _library_versions,
    compute_file_sha256,
    write_per_file_manifest_csv_gz,
)
from nifty_fno.storage.parquet_store import ParquetArchiveStore

PARSER_VERSION = "nse-parser-v2"


def _fetch_with_backoff(
    client: httpx.Client,
    url: str,
    *,
    max_retries: int = 3,
) -> tuple[int, Optional[bytes], dict[str, str]]:
    for attempt in range(max_retries):
        try:
            resp = client.get(url)
            hdrs = {
                "last_modified": resp.headers.get("Last-Modified", ""),
                "etag": resp.headers.get("ETag", ""),
            }
            if resp.status_code == 200:
                return 200, resp.content, hdrs
            if resp.status_code == 404:
                return 404, None, hdrs
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep((2 ** attempt) * 1.5 + random.uniform(0.2, 0.8))
                continue
            return resp.status_code, None, hdrs
        except Exception:
            if attempt + 1 < max_retries:
                time.sleep((2 ** attempt) * 1.5 + random.uniform(0.2, 0.8))
            else:
                return -1, None, {}
    return -2, None, {}


def _trading_dates_from_spot_or_calendar(start: date, end: date, calendar: NSEExpiryCalendar) -> list[date]:
    spot_csv = SERVICE_ROOT / "data" / "daily_raw" / "spot_daily.csv"
    if spot_csv.exists():
        df = pd.read_csv(spot_csv)
        dates = sorted({date.fromisoformat(str(d)[:10]) for d in df["trade_date"]})
        return [d for d in dates if start <= d <= end]
    out: list[date] = []
    cur = start
    while cur <= end:
        if calendar.is_trading_day(cur):
            out.append(cur)
        cur += timedelta(days=1)
    return out


def _sha256_dir_summary(ds_dir: Path) -> str:
    h = hashlib.sha256()
    if ds_dir.exists():
        for pf in sorted(ds_dir.glob("date=*/data.parquet")):
            h.update(pf.parent.name.encode("utf-8"))
            h.update(pf.read_bytes())
    return h.hexdigest()


def _build_full_nse_manifest(
    *,
    ds: str,
    ds_dir: Path,
    raw_dir: Path,
    manifests_dir: Path,
    start_d: date,
    end_d: date,
    target_days: int,
    failed_http: list[dict[str, Any]],
    existing_coverage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    part_files = sorted(ds_dir.glob("date=*/data.parquet")) if ds_dir.exists() else []
    raw_files = sorted(raw_dir.glob("*")) if raw_dir.exists() else []
    raw_by_date: dict[str, Path] = {}
    for rf in raw_files:
        if rf.is_file():
            raw_by_date[rf.stem[:10]] = rf

    per_file_rows: list[dict[str, Any]] = []
    total_rows = 0
    columns: list[str] = []
    first_ts: Optional[str] = None
    last_ts: Optional[str] = None
    for idx, pf in enumerate(part_files):
        td_str = pf.parent.name.replace("date=", "")
        raw_match = raw_by_date.get(td_str)
        target_for_hash = raw_match if raw_match is not None else pf
        rel = str(target_for_hash.resolve().relative_to(REPO_ROOT.resolve())).replace("\\", "/")
        per_file_rows.append(
            {
                "trade_date": td_str,
                "url": "",
                "http_status": "",
                "bytes": int(target_for_hash.stat().st_size),
                "sha256": compute_file_sha256(target_for_hash),
                "fetched_at": "",
                "last_modified": "",
                "etag": "",
                "parser_version": "nse-parser-v1-historical" if raw_match is None else PARSER_VERSION,
                "artifact_kind": "raw_http" if raw_match is not None else "parsed_parquet",
                "relative_path": rel,
            }
        )
        df_p = pd.read_parquet(pf)
        total_rows += int(len(df_p))
        if not columns and len(df_p.columns) > 0:
            columns = list(df_p.columns)
        if idx == 0:
            first_ts = td_str
        if idx == len(part_files) - 1:
            last_ts = td_str

    # Include known failed HTTP records without fabricating any headers
    seen_fail: set[str] = set()
    fail_sources = list(failed_http)
    if existing_coverage:
        fail_sources.extend(existing_coverage.get("datasets", {}).get(ds, {}).get("failed_http_sample", []))
    for fh_item in fail_sources:
        td_f = str(fh_item.get("date", ""))
        if not td_f or td_f in seen_fail:
            continue
        seen_fail.add(td_f)
        per_file_rows.append(
            {
                "trade_date": td_f,
                "url": str(fh_item.get("url", "")),
                "http_status": str(fh_item.get("status", "")),
                "bytes": 0,
                "sha256": "",
                "fetched_at": "",
                "last_modified": "",
                "etag": "",
                "parser_version": "nse-parser-v1-historical",
                "artifact_kind": "http_failure",
                "relative_path": "",
            }
        )

    csv_gz_path = manifests_dir / f"nse_{ds}_files.csv.gz"
    write_per_file_manifest_csv_gz(per_file_rows, csv_gz_path)
    sha = _sha256_dir_summary(ds_dir)
    present = len(part_files)
    cov_pct = round((present / max(1, target_days)) * 100.0, 2)
    raw_retained = bool(raw_files)
    man: dict[str, Any] = {
        "dataset_name": f"nse_{ds}",
        "source": "nsearchives.nseindia.com" if ds != "fii_dii" else "manual_dropin_or_fiidiiTradeReact_latest_only",
        "symbol": "NIFTY",
        "interval": "1d",
        "range_start": start_d.isoformat(),
        "range_end": end_d.isoformat(),
        "present_days": present,
        "target_days": target_days,
        "coverage_pct": cov_pct,
        "rows": total_rows,
        "columns": columns,
        "first_timestamp": first_ts,
        "last_timestamp": last_ts,
        "fetched_at": None if not raw_retained else datetime.now(tz=timezone.utc).isoformat(),
        "schema_version": f"nse-{ds}-v1",
        "parser_version": PARSER_VERSION if raw_retained else "nse-parser-v1-historical",
        "library_versions": _library_versions(),
        "raw_bytes_retained": raw_retained,
        "historical_note": (
            None
            if raw_retained
            else "Phase 9 parsed HTTP bytes in memory without retaining raw .zip/.csv payloads or Last-Modified/ETag/fetched_at headers; per-file hashes cover parsed Parquet partitions only. Raw retention is enabled for all future fetches."
        ),
        "per_file_manifest": str(csv_gz_path.resolve().relative_to(REPO_ROOT.resolve())).replace("\\", "/"),
        "sha256_partitions_digest": sha,
        "conservative_known_at_ist": "D 23:00:00+05:30",
    }
    man["manifest_hash"] = hashlib.sha256(
        json.dumps(
            {
                "dataset_name": man["dataset_name"],
                "sha256_partitions_digest": sha,
                "rows": total_rows,
                "present_days": present,
                "schema_version": man["schema_version"],
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:16]
    (manifests_dir / f"nse_{ds}.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    return man


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2021-12-20")
    parser.add_argument("--end", default="2026-12-18")
    parser.add_argument("--min-interval-sec", type=float, default=1.05)
    parser.add_argument("--skip-http", action="store_true", help="Only ingest manual drop-in files")
    parser.add_argument("--rebuild-manifests-only", action="store_true", help="Rebuild full-spec & per-file manifests from local cached Parquet")
    parser.add_argument("--datasets", nargs="+", default=["fo_bhavcopy", "participant_oi", "fii_dii"])
    args = parser.parse_args()

    start_d = date.fromisoformat(args.start)
    end_d = date.fromisoformat(args.end)

    rules = DatedRuleResolver(SERVICE_ROOT / "config" / "rules")
    calendar = NSEExpiryCalendar(rules)
    archive_base = SERVICE_ROOT / "data" / "nse_archives"
    raw_dropin_base = archive_base / "raw"
    store = ParquetArchiveStore(archive_base)
    docs_dir = SERVICE_ROOT / "docs"
    manifests_dir = docs_dir / "manifests"
    cov_path = docs_dir / "nse_archive_coverage_report.json"

    dates = _trading_dates_from_spot_or_calendar(start_d, end_d, calendar)
    if args.rebuild_manifests_only:
        existing_cov = json.loads(cov_path.read_text(encoding="utf-8")) if cov_path.exists() else None
        for ds in args.datasets:
            man = _build_full_nse_manifest(
                ds=ds,
                ds_dir=archive_base / ds,
                raw_dir=raw_dropin_base / ds,
                manifests_dir=manifests_dir,
                start_d=start_d,
                end_d=end_d,
                target_days=len(dates),
                failed_http=[],
                existing_coverage=existing_cov,
            )
            print(
                f"REBUILT [{ds}]: present={man['present_days']}/{man['target_days']} rows={man['rows']} "
                f"raw_bytes_retained={man['raw_bytes_retained']} per_file={man['per_file_manifest']}",
                flush=True,
            )
        return
    print(f"Backfill range {start_d} -> {end_d}: {len(dates)} target trading dates; datasets={args.datasets}", flush=True)

    http_client = httpx.Client(timeout=20.0, follow_redirects=True, headers=NseArchiveClient.HEADERS)
    nse_helper = NseArchiveClient(client=http_client)
    last_req_ts = 0.0

    def _throttle() -> None:
        nonlocal last_req_ts
        elapsed = time.monotonic() - last_req_ts
        wait = args.min_interval_sec + random.uniform(0.05, 0.25) - elapsed
        if wait > 0:
            time.sleep(wait)
        last_req_ts = time.monotonic()

    coverage: dict[str, Any] = {
        "range_start": start_d.isoformat(),
        "range_end": end_d.isoformat(),
        "target_trading_days": len(dates),
        "udiff_cutover_date": UDIFF_CUTOVER_DATE.isoformat(),
        "pit_release_time_ist_conservative": "23:00:00",
        "pit_justification": (
            "NSE daily EOD F&O bhavcopy & participant OI publish evening of trade date D "
            "(typically 18:00-21:00 IST); exact release minute is not archived in CSV headers, "
            "so conservative known_at = D 23:00:00 IST <= D+1 08:45:00 IST is enforced."
        ),
        "datasets": {},
    }

    try:
        for ds in args.datasets:
            present = 0
            fetched_now = 0
            from_dropin = 0
            skipped_existing = 0
            failed_http: list[dict[str, Any]] = []
            missing_dates: list[str] = []

            for idx, td in enumerate(dates):
                part_pq = archive_base / ds / f"date={td.isoformat()}" / "data.parquet"
                if part_pq.exists():
                    present += 1
                    skipped_existing += 1
                    continue

                raw_bytes: Optional[bytes] = None
                used_dropin = False
                # 1. Check manual drop-in path first
                for ext in (".zip", ".csv", ".json"):
                    cand = raw_dropin_base / ds / f"{td.isoformat()}{ext}"
                    if cand.exists():
                        raw_bytes = cand.read_bytes()
                        used_dropin = True
                        break

                # 2. HTTP fetch if not dropped in and dataset supports historical archive URL
                if raw_bytes is None and not args.skip_http and ds in ("fo_bhavcopy", "participant_oi"):
                    url = (
                        nse_helper.build_fo_bhavcopy_url_for_date(td)
                        if ds == "fo_bhavcopy"
                        else nse_helper.build_participant_oi_url(td)
                    )
                    _throttle()
                    status, content, _hdrs = _fetch_with_backoff(http_client, url)
                    if status == 200 and content:
                        raw_bytes = content
                        # Phase 12 (S7): Retain raw HTTP payload bytes going forward
                        ext_save = ".zip" if raw_bytes[:2] == b"PK" else ".csv"
                        raw_save = raw_dropin_base / ds / f"{td.isoformat()}{ext_save}"
                        raw_save.parent.mkdir(parents=True, exist_ok=True)
                        if not raw_save.exists():
                            raw_save.write_bytes(raw_bytes)
                    else:
                        failed_http.append({"date": td.isoformat(), "status": status, "url": url})
                        missing_dates.append(td.isoformat())
                        continue
                elif raw_bytes is None:
                    missing_dates.append(td.isoformat())
                    continue

                # 3. Parse into compact NIFTY-only PIT records & write Parquet
                try:
                    if ds == "fo_bhavcopy":
                        if raw_bytes[:2] == b"PK" and td < UDIFF_CUTOVER_DATE:
                            recs = parse_legacy_fo_csv(raw_bytes, rules, symbols_filter=("NIFTY",), default_release_time_ist="23:00:00")
                        elif td < UDIFF_CUTOVER_DATE and b"INSTRUMENT" in raw_bytes[:200]:
                            recs = parse_legacy_fo_csv(raw_bytes, rules, symbols_filter=("NIFTY",), default_release_time_ist="23:00:00")
                        else:
                            recs = parse_udiff_fo_csv(raw_bytes, rules, symbols_filter=("NIFTY",), default_release_time_ist="23:00:00")
                    elif ds == "participant_oi":
                        recs = parse_participant_oi_csv(raw_bytes.decode("utf-8", errors="replace"), td, rules, default_release_time_ist="23:00:00")
                    elif ds == "fii_dii":
                        txt = raw_bytes.decode("utf-8", errors="replace")
                        if txt.lstrip().startswith("["):
                            recs = parse_fii_dii_records(json.loads(txt), rules, default_release_time_ist="23:00:00")
                        else:
                            df_fd = pd.read_csv(pd.io.common.StringIO(txt))  # type: ignore[attr-defined]
                            recs = parse_fii_dii_records(df_fd.to_dict(orient="records"), rules, default_release_time_ist="23:00:00")
                    else:
                        raise ValueError(f"Unknown dataset: {ds}")

                    if recs:
                        store.write_partition(ds, td, [r.model_dump(mode="python") for r in recs])
                        present += 1
                        if used_dropin:
                            from_dropin += 1
                        else:
                            fetched_now += 1
                    else:
                        missing_dates.append(td.isoformat())
                except Exception as exc:
                    failed_http.append({"date": td.isoformat(), "status": "PARSE_ERROR", "error": f"{type(exc).__name__}: {exc}"})
                    missing_dates.append(td.isoformat())

                if (idx + 1) % 100 == 0:
                    print(f"[{ds}] {idx + 1}/{len(dates)} processed (present={present}, missing={len(missing_dates)})", flush=True)

            ds_dir = archive_base / ds
            sha = _sha256_dir_summary(ds_dir)
            cov_pct = round((present / max(1, len(dates))) * 100.0, 2)
            coverage["datasets"][ds] = {
                "present_days": present,
                "target_days": len(dates),
                "coverage_pct": cov_pct,
                "skipped_existing": skipped_existing,
                "fetched_now": fetched_now,
                "from_manual_dropin": from_dropin,
                "missing_count": len(missing_dates),
                "missing_dates_sample": missing_dates[:25],
                "failed_http_count": len(failed_http),
                "failed_http_sample": failed_http[:10],
                "sha256_partitions_digest": sha,
                "manual_dropin_dir": str((raw_dropin_base / ds).relative_to(REPO_ROOT)).replace("\\", "/"),
            }
            man = _build_full_nse_manifest(
                ds=ds,
                ds_dir=ds_dir,
                raw_dir=raw_dropin_base / ds,
                manifests_dir=manifests_dir,
                start_d=start_d,
                end_d=end_d,
                target_days=len(dates),
                failed_http=failed_http,
            )
            print(f"DONE [{ds}]: {present}/{len(dates)} ({cov_pct}%), failures={len(failed_http)}, per_file={man['per_file_manifest']}", flush=True)
    finally:
        http_client.close()

    cov_path = docs_dir / "nse_archive_coverage_report.json"
    cov_path.write_text(json.dumps(coverage, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {cov_path}", flush=True)


if __name__ == "__main__":
    main()
