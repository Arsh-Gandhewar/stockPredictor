"""Command-line interface for Phase 1 ingestion, replay recording, and quality auditing."""

import argparse
from datetime import date, datetime
import json
from pathlib import Path
import sys

from nifty_fno.adapters.replay_adapter import ReplayAdapter
from nifty_fno.calendar_rules import NSEExpiryCalendar
from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.db.session import create_db_engine, init_db, session_scope
from nifty_fno.loaders.events_loader import load_dated_macro_events
from nifty_fno.loaders.repository import Phase1Repository
from nifty_fno.ml.short_term_trainer import train_and_export_short_term_bundle
from nifty_fno.models.time_contracts import ensure_ist
from nifty_fno.recorder.chain_recorder import OptionChainRecorder
from nifty_fno.recorder.quality_report import (
    format_quality_report_text,
    generate_data_quality_report,
)
from nifty_fno.settings import get_settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nifty-fno", description="NIFTY 50 F&O Phase 1 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init-db", help="Initialize database schema")

    p_rep = sub.add_parser("record-replay", help="Replay synthetic/archived session and print quality report")
    p_rep.add_argument("--expiry", required=True, help="Target expiry YYYY-MM-DD")
    p_rep.add_argument("--start", required=True, help="Audit window start ISO IST")
    p_rep.add_argument("--end", required=True, help="Audit window end ISO IST")
    p_rep.add_argument("--contract-kind", default="non_expiring_fno", choices=["expiring_index", "non_expiring_fno", "cash"])
    p_rep.add_argument("--format", default="text", choices=["text", "json"])

    p_qr = sub.add_parser("quality-report", help="Generate Phase 1 data quality report")
    p_qr.add_argument("--start", required=True)
    p_qr.add_argument("--end", required=True)
    p_qr.add_argument("--contract-kind", default="non_expiring_fno", choices=["expiring_index", "non_expiring_fno", "cash"])
    p_qr.add_argument("--format", default="text", choices=["text", "json"])

    p_st = sub.add_parser("train-short-term", help="Train 15m, 30m, 60m intraday NIFTY 50 ensemble models")
    p_st.add_argument("--output-dir", default="data/trained", help="Output directory for trained JSON bundle")
    p_st.add_argument("--web-artifact", default="", help="Optional Next.js public/src lib artifact JSON path")

    p_lp = sub.add_parser("log-predictions", help="Append current horizon predictions to immutable forward log")
    p_lp.add_argument("--log-db", default=None, help="Optional override path; defaults to settings.prediction_log_db_path")

    p_ro = sub.add_parser("resolve-outcomes", help="Idempotently resolve completed prediction windows in forward log")
    p_ro.add_argument("--log-db", default=None, help="Optional override path; defaults to settings.prediction_log_db_path")
    p_ro.add_argument("--bars-15m", default=None)
    p_ro.add_argument("--bars-60m", default=None)
    p_ro.add_argument("--bars-1d", default=None)

    p_dj = sub.add_parser("daily-job", help="Idempotent daily NSE fetch (<=1 req/s), prediction log & resolution")
    p_dj.add_argument("--date", default=None, help="Target trade date YYYY-MM-DD (defaults to today IST)")
    p_dj.add_argument("--skip-http", action="store_true")
    p_dj.add_argument("--skip-predictions", action="store_true")
    p_dj.add_argument("--no-catch-up", action="store_true")

    args = parser.parse_args(argv)
    settings = get_settings()
    rules = DatedRuleResolver(settings.rules_dir)
    calendar = NSEExpiryCalendar(rules)
    engine = create_db_engine(settings.database_url)
    init_db(engine)

    if args.command == "init-db":
        print(f"Database initialized cleanly ({settings.safe_summary()['database_backend']}).")
        return 0

    if args.command == "record-replay":
        adapter = ReplayAdapter(settings.replay_data_dir, rules)
        exp_date = date.fromisoformat(args.expiry)
        start_ist = ensure_ist(datetime.fromisoformat(args.start))
        end_ist = ensure_ist(datetime.fromisoformat(args.end))
        with session_scope(engine) as session:
            repo = Phase1Repository(session)
            repo.save_macro_events(load_dated_macro_events(rules))
            recorder = OptionChainRecorder(
                adapter=adapter,
                rules=rules,
                calendar=calendar,
                session=session,
            )
            recorder.record_replay_sequence(exp_date)
            report = generate_data_quality_report(
                session=session,
                calendar=calendar,
                start_ist=start_ist,
                end_ist=end_ist,
                contract_kind=args.contract_kind,
            )
        if args.format == "json":
            print(report.model_dump_json(indent=2))
        else:
            print(format_quality_report_text(report))
        return 0

    if args.command == "quality-report":
        start_ist = ensure_ist(datetime.fromisoformat(args.start))
        end_ist = ensure_ist(datetime.fromisoformat(args.end))
        with session_scope(engine) as session:
            report = generate_data_quality_report(
                session=session,
                calendar=calendar,
                start_ist=start_ist,
                end_ist=end_ist,
                contract_kind=args.contract_kind,
            )
        if args.format == "json":
            print(report.model_dump_json(indent=2))
        else:
            print(format_quality_report_text(report))
        return 0

    if args.command == "train-short-term":
        out_dir = Path(args.output_dir)
        web_art = Path(args.web_artifact) if args.web_artifact else None
        bundle = train_and_export_short_term_bundle(
            output_dir=out_dir,
            web_artifact_path=web_art,
            mlflow_tracking_uri=settings.mlflow_tracking_uri,
        )
        summary = {
            h: {
                "model_version": info["model_version"],
                "promoted": info["promoted"],
                "reason": info["promotion_reason"],
                "test": info["metrics"]["test"],
                "holdout": info["metrics"]["holdout"],
                "benchmarks": info["metrics"]["benchmarks"],
                "data_window": info["data_window"],
            }
            for h, info in bundle["horizons"].items()
        }
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "log-predictions":
        from datetime import timezone
        import logging
        from nifty_fno.service import PlatformOrchestrator
        from nifty_fno.storage.prediction_log import (
            PredictionConflictError,
            PredictionLogRecord,
            PredictionLogStore,
            PredictionValidationError,
        )

        db_path = Path(args.log_db).expanduser().resolve() if args.log_db else settings.resolved_prediction_log_db_path()
        started_utc = datetime.now(tz=timezone.utc).isoformat()
        log_store = PredictionLogStore(db_path)
        counts = {"inserted": 0, "duplicate_idempotent": 0, "rejected": 0, "skipped_unavailable": 0}
        rejected_reasons: list[dict[str, object]] = []
        try:
            orch = PlatformOrchestrator(settings)
            preds, _ = orch.get_predictions_and_signals()
            for p in preds:
                if not p.get("available"):
                    counts["skipped_unavailable"] += 1
                    continue
                h = str(p["horizon"])
                clim = p.get("train_class_frequencies")
                missing = list(p.get("missing_metadata_fields") or [])
                if not p.get("metadata_complete") or not isinstance(clim, dict):
                    counts["rejected"] += 1
                    rejected_reasons.append(
                        {"horizon": h, "prediction_id": p.get("prediction_id"), "reason": f"incomplete_metadata: {missing}"}
                    )
                    continue
                try:
                    rec = PredictionLogRecord(
                        prediction_id=str(p["prediction_id"]),
                        horizon=h,
                        decision_time=ensure_ist(datetime.fromisoformat(str(p["decision_time"]))),
                        reference_event_time=ensure_ist(datetime.fromisoformat(str(p["reference_event_time"]))),
                        reference_known_at=ensure_ist(datetime.fromisoformat(str(p["reference_known_at"]))),
                        model_version=str(p["model_version"]),
                        artifact_checksum=str(p["artifact_checksum"]),
                        feature_schema_version=str(p["feature_schema_version"]),
                        feature_hash=str(p["feature_hash"]),
                        prob_down=float(p["prob_down"]),
                        prob_sideways=float(p["prob_sideways"]),
                        prob_up=float(p["prob_up"]),
                        spot=float(p["spot"]),
                        flat_threshold_return=float(p["flat_threshold_return"]),
                        train_clim_down=float(clim["DOWN"]),
                        train_clim_sideways=float(clim["SIDEWAYS"]),
                        train_clim_up=float(clim["UP"]),
                        evaluation_protocol_version=str(p["evaluation_protocol_version"]),
                        data_manifest_hash=str(p["data_manifest_hash"]),
                        data_provenance=str(p["data_provenance"]),
                        provider=str(p["provider"]),
                        source_observation_time=ensure_ist(datetime.fromisoformat(str(p["source_observation_time"]))),
                        data_quality_status=str(p["data_quality_status"]),
                        skill_verdict=str(p["skill_verdict"]),
                        holding_interval=str(p["holding_interval"]),
                        resolves_at=ensure_ist(datetime.fromisoformat(str(p["resolves_at"]))),
                    )
                    res_tag = log_store.log_prediction(rec)
                    if res_tag == "INSERTED":
                        counts["inserted"] += 1
                    else:
                        counts["duplicate_idempotent"] += 1
                except (PredictionValidationError, PredictionConflictError, KeyError, TypeError, ValueError) as exc:
                    counts["rejected"] += 1
                    rejected_reasons.append({"horizon": h, "prediction_id": p.get("prediction_id"), "reason": str(exc)})
            op_status = "OK" if counts["rejected"] == 0 else "PARTIAL"
            log_store.record_op(
                op_type="COLLECT",
                status=op_status,
                counts=counts,
                started_at_utc=started_utc,
                error_message=json.dumps(rejected_reasons) if rejected_reasons else None,
            )
            print(
                json.dumps(
                    {
                        "status": op_status,
                        "log_db": str(db_path),
                        "counts": counts,
                        "rejected_reasons": rejected_reasons,
                    },
                    indent=2,
                )
            )
            return 0 if counts["rejected"] == 0 else 2
        except Exception as exc:
            logging.getLogger(__name__).error("log-predictions failed: %s", exc)
            log_store.record_op(
                op_type="COLLECT",
                status="ERROR",
                counts=counts,
                started_at_utc=started_utc,
                error_message=str(exc),
            )
            print(json.dumps({"status": "ERROR", "log_db": str(db_path), "error": str(exc)}, indent=2), file=sys.stderr)
            return 1

    if args.command == "resolve-outcomes":
        import pandas as pd
        from nifty_fno.storage.prediction_log import PredictionLogStore

        db_path = Path(args.log_db).expanduser().resolve() if args.log_db else settings.resolved_prediction_log_db_path()
        log_store = PredictionLogStore(db_path)
        bars_map: dict[str, pd.DataFrame] = {}
        defaults = {
            "15m": args.bars_15m or str(settings.service_root / "data" / "trained" / "nsei_15m_train_archive.csv"),
            "60m": args.bars_60m or str(settings.service_root / "data" / "trained" / "nsei_60m_train_archive.csv"),
            "1d": args.bars_1d or str(settings.service_root / "data" / "daily_raw" / "spot_daily.csv"),
        }
        for iv, path_str in defaults.items():
            p_file = Path(path_str)
            if p_file.exists():
                bars_map[iv] = pd.read_csv(p_file)
        counts = log_store.resolve_outcomes(bars_map, calendar=calendar)
        print(json.dumps({"log_db": str(db_path), "counts": counts, "ops": log_store.get_ops_status()}, indent=2))
        return 0

    if args.command == "daily-job":
        from nifty_fno.ops.daily_job import run_daily_job

        td = date.fromisoformat(args.date) if args.date else None
        res = run_daily_job(
            settings=settings,
            target_date=td,
            skip_http=bool(args.skip_http),
            skip_predictions=bool(args.skip_predictions),
            catch_up_missed_days=not bool(args.no_catch_up),
        )
        print(res["status_line"])
        print(json.dumps(res, indent=2))
        return int(res["exit_code"])

    return 1


if __name__ == "__main__":
    sys.exit(main())
