"""Phase 8: Execute fair regularized daily learner matrix on cached daily Yahoo CSVs (R1, R5)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd

SERVICE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SERVICE_ROOT.parents[1]
sys.path.insert(0, str(SERVICE_ROOT / "src"))

from nifty_fno.calendar_rules import NSEExpiryCalendar
from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.ml.daily_fno_dataset import build_daily_fno_table
from nifty_fno.ml.daily_learners import evaluate_daily_learners_matrix, load_daily_candidates_config
from nifty_fno.ml.evaluation import load_eval_protocol


def main() -> None:
    raw_dir = SERVICE_ROOT / "data" / "daily_raw"
    docs_dir = SERVICE_ROOT / "docs"
    reg_path = docs_dir / "candidate_registry.json"

    spot = pd.read_csv(raw_dir / "spot_daily.csv")
    vix = pd.read_csv(raw_dir / "vix_daily.csv")
    global_cues = pd.concat(
        [
            pd.read_csv(raw_dir / "sp500_daily.csv"),
            pd.read_csv(raw_dir / "usdinr_daily.csv"),
            pd.read_csv(raw_dir / "brent_daily.csv"),
        ],
        ignore_index=True,
    )
    rules = DatedRuleResolver(SERVICE_ROOT / "config" / "rules")
    calendar = NSEExpiryCalendar(rules)
    daily_df, ds_manifest = build_daily_fno_table(
        spot_daily_df=spot,
        vix_daily_df=vix,
        global_cues_df=global_cues,
        rules=rules,
        calendar=calendar,
        include_pattern_flags=True,
    )

    spot_man = json.loads((docs_dir / "manifests" / "daily_spot_daily.json").read_text(encoding="utf-8"))
    cfg = load_daily_candidates_config()
    proto = load_eval_protocol(version="1.1.0")

    report = evaluate_daily_learners_matrix(
        daily_df,
        feature_set_names=[
            "price_only",
            "price_plus_context",
            "price_plus_context_raw_vix_dte",
            "price_plus_context_plus_patterns",
        ],
        learner_names=["logreg_l2", "lgbm_small", "legacy_lgbm"],
        horizons=("1d", "3d", "7d"),
        candidates_cfg=cfg,
        protocol=proto,
        registry_path=reg_path,
        lineage="daily_nsei",
        data_manifest_hash=spot_man["manifest_hash"],
    )
    report["note_real_fno_tested"] = False
    report["note_r5"] = (
        "Zero real NSE F&O microstructure columns exist in this run; middle set is accurately named "
        "price_plus_context (VIX, calendar, global cues). price_plus_fno is reserved for Phase 9."
    )
    report["dataset_manifest"] = ds_manifest.to_dict()

    out_path = docs_dir / "phase8_daily_fair_eval.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} (n_cand={report['cumulative_candidates_for_lineage']}, alpha={report['alpha_bonferroni']})")


if __name__ == "__main__":
    main()
