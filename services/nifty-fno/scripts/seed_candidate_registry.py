"""Seed tracked docs/candidate_registry.json from Round 1 reports so all past looks count."""

from __future__ import annotations

import json
from pathlib import Path
import sys

SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVICE_ROOT / "src"))

from nifty_fno.ml.registry import count_lineage_candidates, seed_registry_from_existing_reports


def main() -> None:
    docs = SERVICE_ROOT / "docs"
    reg_path = docs / "candidate_registry.json"
    counts = seed_registry_from_existing_reports(
        registry_path=reg_path,
        ablation_path=docs / "ablation_phase5.json",
        daily_report_path=docs / "daily_fno_eval_report.json",
        bundle_path=SERVICE_ROOT / "data" / "trained" / "short_term_bundle.json",
    )
    summary = {
        "seeded": counts,
        "lineage_totals": {
            "intraday_nsei": count_lineage_candidates(reg_path, "intraday_nsei"),
            "daily_nsei": count_lineage_candidates(reg_path, "daily_nsei"),
        },
        "registry_path": str(reg_path),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
