"""Scheduled forward prediction logger & outcome resolver worker (Phase 11.1).

Usage (single run — suitable for cron / Windows Task Scheduler / Render Cron Job):
    python scripts/run_prediction_logger.py

Usage (continuous loop without external scheduler dependency):
    python scripts/run_prediction_logger.py --loop --interval-sec 60

Uses `AppSettings.resolved_prediction_log_db_path()` so CLI, worker, and FastAPI dashboard
always share the exact same canonical SQLite database regardless of working directory.
Never places live orders and never fabricates missing metadata or outcomes.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time

from nifty_fno.cli import main as cli_main
from nifty_fno.settings import get_settings


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("nifty_fno.prediction_logger_worker")


def run_cycle() -> int:
    settings = get_settings()
    db_path = settings.resolved_prediction_log_db_path()
    logger.info("Starting prediction logger cycle (db=%s)", db_path)
    rc_log = cli_main(["log-predictions"])
    if rc_log != 0:
        logger.warning("log-predictions exited with code %s (incomplete/rejected or error)", rc_log)
    rc_res = cli_main(["resolve-outcomes"])
    if rc_res != 0:
        logger.error("resolve-outcomes exited with code %s", rc_res)
    if rc_log == 1 or rc_res != 0:
        return 1
    return rc_log


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Automated Phase 11.1 prediction logger & outcome resolver worker")
    parser.add_argument("--loop", action="store_true", help="Run continuously on fixed interval")
    parser.add_argument("--interval-sec", type=int, default=60, help="Cycle interval seconds when --loop is set")
    args = parser.parse_args(argv)

    if not args.loop:
        return run_cycle()

    interval = max(15, int(args.interval_sec))
    logger.info("Entering continuous loop (interval=%ss)", interval)
    while True:
        t0 = time.monotonic()
        try:
            rc = run_cycle()
            logger.info("Cycle completed (rc=%s)", rc)
        except Exception as exc:
            logger.exception("Unhandled error during prediction logger cycle: %s", exc)
            print(json.dumps({"status": "ERROR", "error": str(exc)}), file=sys.stderr, flush=True)
        elapsed = time.monotonic() - t0
        sleep_s = max(1.0, interval - elapsed)
        time.sleep(sleep_s)


if __name__ == "__main__":
    sys.exit(main())
