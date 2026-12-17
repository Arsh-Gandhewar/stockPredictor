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

    return 1


if __name__ == "__main__":
    sys.exit(main())
