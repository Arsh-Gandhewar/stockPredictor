"""Phase 7: Re-evaluate 15m/30m/60m cached archives under Protocol v1.1.0 with manifests & registry accounting.

Never exports artifacts to apps/web unless explicitly approved by the user.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd

SERVICE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SERVICE_ROOT.parents[1]
sys.path.insert(0, str(SERVICE_ROOT / "src"))

from nifty_fno.ml.evaluation import load_eval_protocol
from nifty_fno.ml.registry import (
    build_dataset_manifest,
    count_lineage_candidates,
    register_candidate_evaluation,
    write_dataset_manifest,
)
from nifty_fno.ml.short_term_trainer import train_short_term_horizon


def main() -> None:
    data_dir = SERVICE_ROOT / "data" / "trained"
    docs_dir = SERVICE_ROOT / "docs"
    manifests_dir = docs_dir / "manifests"
    reg_path = docs_dir / "candidate_registry.json"

    f15 = data_dir / "nsei_15m_train_archive.csv"
    f60 = data_dir / "nsei_60m_train_archive.csv"

    m15 = build_dataset_manifest(
        dataset_name="nsei_15m_train_archive",
        file_path=f15,
        source="yahoo_finance_v8_chart_cached",
        symbol="^NSEI",
        interval="15m",
        schema_version="ohlcv-ist-v1",
        repo_root=REPO_ROOT,
    )
    m60 = build_dataset_manifest(
        dataset_name="nsei_60m_train_archive",
        file_path=f60,
        source="yahoo_finance_v8_chart_cached",
        symbol="^NSEI",
        interval="60m",
        schema_version="ohlcv-ist-v1",
        repo_root=REPO_ROOT,
    )
    write_dataset_manifest(m15, manifests_dir)
    write_dataset_manifest(m60, manifests_dir)

    df_15 = pd.read_csv(f15)
    df_60 = pd.read_csv(f60)

    proto_10 = load_eval_protocol(version="1.0.0")
    proto_11 = load_eval_protocol(version="1.1.0")

    # Pre-register / load cumulative intraday lineage candidate count
    n_cand = max(1, count_lineage_candidates(reg_path, "intraday_nsei"))

    results: dict[str, Any] = {
        "protocol_v1_0_0_ref": "apps/web/src/lib/short-term-artifact.json",
        "protocol_v1_1_0": proto_11.protocol_version,
        "cumulative_intraday_candidates": n_cand,
        "alpha_bonferroni_v1_1_0": round(proto_11.alpha_family / n_cand, 6),
        "manifests": {
            "15m": m15["manifest_hash"],
            "60m": m60["manifest_hash"],
        },
        "exported_to_web": False,
        "horizons": {},
    }

    web_art_path = REPO_ROOT / "apps" / "web" / "src" / "lib" / "short-term-artifact.json"
    old_bundle = json.loads(web_art_path.read_text(encoding="utf-8")) if web_art_path.exists() else {"horizons": {}}

    for h, df, man_hash in (("15m", df_15, m15["manifest_hash"]), ("30m", df_15, m15["manifest_hash"]), ("60m", df_60, m60["manifest_hash"])):
        art = train_short_term_horizon(
            df,
            horizon=h,
            protocol=proto_11,
            n_candidates_tried=n_cand,
            data_manifest_hash=man_hash,
        )
        oos = art["metrics"]["oos_evaluation"]
        old_h = old_bundle.get("horizons", {}).get(h, {})
        register_candidate_evaluation(
            reg_path,
            lineage="intraday_nsei",
            horizon=h,
            feature_set="full_36",
            learner_family="lgbm_logreg_iso_stack",
            target="direction_3c",
            protocol_version=proto_11.protocol_version,
            data_manifest_hash=man_hash,
            status="PRIMARY",
            verdict=art["skill_verdict"],
            bss=oos["bss"],
            notes="Phase 7 v1.1.0 re-evaluation (not exported to apps/web)",
        )
        results["horizons"][h] = {
            "old_v1_0_0_verdict": old_h.get("skill_verdict"),
            "old_v1_0_0_bss": old_h.get("bss"),
            "old_v1_0_0_ci_low": old_h.get("bss_ci_low"),
            "old_v1_0_0_ci_high": old_h.get("bss_ci_high"),
            "new_v1_1_0_verdict": art["skill_verdict"],
            "new_v1_1_0_promoted": art["promoted"],
            "n_oos": oos["n_oos"],
            "n_eff": oos["n_eff"],
            "n_candidates_tried": oos["n_candidates_tried"],
            "alpha_bonferroni": oos["alpha_bonferroni"],
            "block_len": oos["block_len"],
            "block_len_cis": oos["block_len_cis"],
            "bss": oos["bss"],
            "folds_positive_bss": oos["folds_positive_bss"],
            "folds_evaluated": oos["folds_evaluated"],
            "non_flat": oos["non_flat"],
            "data_manifest_hash": man_hash,
        }

    out_path = docs_dir / "phase7_intraday_v1_1_eval.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
