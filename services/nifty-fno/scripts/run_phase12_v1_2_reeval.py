"""Phase 12: Re-evaluate intraday (15m/30m/60m) and Phase 8 daily matrix under Protocol v1.2.0.

Uses cached local data only, never exports to apps/web, and records MDE + bootstrap resolution +
overlapping-horizon diagnostics alongside old v1.1.0 verdicts.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd

SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVICE_ROOT / "src"))

from nifty_fno.calendar_rules import NSEExpiryCalendar
from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.ml.daily_fno_dataset import build_daily_fno_table
from nifty_fno.ml.daily_learners import evaluate_daily_learners_matrix, load_daily_candidates_config
from nifty_fno.ml.evaluation import compute_required_bootstrap_draws, load_eval_protocol
from nifty_fno.ml.provenance import build_run_provenance
from nifty_fno.ml.registry import count_lineage_candidates
from nifty_fno.ml.short_term_trainer import train_short_term_horizon


def main() -> None:
    prov = build_run_provenance(
        [
            SERVICE_ROOT / "config" / "eval_protocol_v1.2.0.yaml",
            SERVICE_ROOT / "config" / "daily_candidates.yaml",
        ],
        SERVICE_ROOT.parents[1],
    )
    docs_dir = SERVICE_ROOT / "docs"
    reg_path = docs_dir / "candidate_registry.json"
    proto = load_eval_protocol(version="1.2.0")

    # 1. Intraday (15m, 30m, 60m) under v1.2.0
    n_intra = max(1, count_lineage_candidates(reg_path, "intraday_nsei"))
    old_intra = json.loads((docs_dir / "phase7_intraday_v1_1_eval.json").read_text(encoding="utf-8"))
    f15 = SERVICE_ROOT / "data" / "trained" / "nsei_15m_train_archive.csv"
    f60 = SERVICE_ROOT / "data" / "trained" / "nsei_60m_train_archive.csv"
    m15 = json.loads((docs_dir / "manifests" / "nsei_15m_train_archive.json").read_text(encoding="utf-8"))["manifest_hash"]
    m60 = json.loads((docs_dir / "manifests" / "nsei_60m_train_archive.json").read_text(encoding="utf-8"))["manifest_hash"]

    df_15 = pd.read_csv(f15)
    df_60 = pd.read_csv(f60)
    intra_out: dict[str, Any] = {
        "protocol_version": proto.protocol_version,
        "cumulative_intraday_candidates": n_intra,
        "alpha_bonferroni": round(proto.alpha_family / n_intra, 6),
        "n_boot_required": compute_required_bootstrap_draws(proto.alpha_family / n_intra, proto),
        "actionable_bss": proto.actionable_bss,
        "exported_to_web": False,
        **prov,
        "horizons": {},
    }
    for h, df, mh in (("15m", df_15, m15), ("30m", df_15, m15), ("60m", df_60, m60)):
        art = train_short_term_horizon(df, horizon=h, protocol=proto, n_candidates_tried=n_intra, data_manifest_hash=mh)
        oos = art["metrics"]["oos_evaluation"]
        old_h = (old_intra.get("horizons") or {}).get(h, {})
        intra_out["horizons"][h] = {
            "old_v1_1_0_verdict": old_h.get("new_v1_1_0_verdict"),
            "old_v1_1_0_ci_low": ((old_h.get("block_len_cis") or {}).get("1x") or {}).get("bss_ci_low"),
            "verdict": oos["skill_verdict"],
            "promoted": art["promoted"],
            "n_oos": oos["n_oos"],
            "n_eff": oos["n_eff"],
            "n_boot_used": oos["n_boot_used"],
            "bss": oos["bss"],
            "bss_ci_low": oos["bss_ci_low"],
            "bss_ci_high": oos["bss_ci_high"],
            "mde_bss_80pct": oos["mde_bss_80pct"],
            "mde_bss_80pct_max_block": oos["mde_bss_80pct_max_block"],
            "block_len_cis": oos["block_len_cis"],
            "overlapping_diagnostics": oos["overlapping_diagnostics"],
            "data_manifest_hash": mh,
        }
    p_intra_out = docs_dir / "phase12_intraday_v1_2_eval.json"
    p_intra_out.write_text(json.dumps(intra_out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {p_intra_out}", flush=True)

    # 2. Phase 8 Daily Matrix under v1.2.0 (pre-registered feature sets only!)
    raw_dir = SERVICE_ROOT / "data" / "daily_raw"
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
    daily_df, _ = build_daily_fno_table(
        spot_daily_df=spot,
        vix_daily_df=vix,
        global_cues_df=global_cues,
        rules=rules,
        calendar=calendar,
        include_pattern_flags=True,
    )
    spot_man = json.loads((docs_dir / "manifests" / "daily_spot_daily.json").read_text(encoding="utf-8"))
    cfg = load_daily_candidates_config()
    daily_res = evaluate_daily_learners_matrix(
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
    daily_res["n_boot_required"] = compute_required_bootstrap_draws(
        proto.alpha_family / max(1, int(daily_res["cumulative_candidates_for_lineage"])),
        proto,
    )
    daily_res["actionable_bss"] = proto.actionable_bss
    daily_res.update(prov)
    p_daily_out = docs_dir / "phase12_daily_v1_2_eval.json"
    p_daily_out.write_text(json.dumps(daily_res, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {p_daily_out}", flush=True)


if __name__ == "__main__":
    main()
