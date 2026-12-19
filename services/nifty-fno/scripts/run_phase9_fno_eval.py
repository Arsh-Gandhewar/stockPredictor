"""Phase 9: Decisive rerun with REAL NSE F&O bhavcopy & participant OI archives (R6).

Enforces strict PIT known_at <= decision_time, >=90% feature coverage gate, and Phase 8
fair nested learners on `price_plus_fno` and `price_plus_fno_plus_patterns` + OOS permutation diagnostics.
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
from nifty_fno.ml.daily_learners import (
    assert_records_pit_safe,
    evaluate_daily_learners_matrix,
    load_daily_candidates_config,
)
from nifty_fno.ml.evaluation import load_eval_protocol
from nifty_fno.storage.parquet_store import ParquetArchiveStore


def main() -> None:
    raw_dir = SERVICE_ROOT / "data" / "daily_raw"
    archive_base = SERVICE_ROOT / "data" / "nse_archives"
    docs_dir = SERVICE_ROOT / "docs"
    reg_path = docs_dir / "candidate_registry.json"

    store = ParquetArchiveStore(archive_base)
    fo_df = store.read_dataset("fo_bhavcopy")
    po_df = store.read_dataset("participant_oi")
    fd_df = store.read_dataset("fii_dii")

    # Strict PIT check: every archived record for date D must have known_at <= D+1 08:45 IST
    from datetime import timedelta
    from nifty_fno.models.time_contracts import combine_ist

    for name, df in (("fo_bhavcopy", fo_df), ("participant_oi", po_df), ("fii_dii", fd_df)):
        if df.empty:
            continue
        sample_checks = []
        for td, kn in zip(pd.to_datetime(df["trade_date"]).dt.date, pd.to_datetime(df["known_at"])):
            sample_checks.append(
                {
                    "trade_date": td.isoformat(),
                    "known_at": kn.isoformat(),
                    "decision_time": combine_ist(td + timedelta(days=1), "08:45:00").isoformat(),
                }
            )
        assert_records_pit_safe(sample_checks)
        print(f"PIT verified: {name} ({len(df)} rows, all known_at <= D+1 08:45 IST)")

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
        fo_daily_df=fo_df if not fo_df.empty else None,
        vix_daily_df=vix,
        fii_dii_df=fd_df if not fd_df.empty else None,
        participant_oi_df=po_df if not po_df.empty else None,
        global_cues_df=global_cues,
        rules=rules,
        calendar=calendar,
        include_pattern_flags=True,
    )

    real_fno_candidates = [
        "fut_basis_pct",
        "fut_oi_chg_pct",
        "fut_buildup_code",
        "pcr_oi",
        "pcr_volume",
        "max_pain_dist_pct",
        "fii_net_cr",
        "dii_net_cr",
        "fii_idx_fut_ls_ratio",
    ]
    n_rows = max(1, len(daily_df))
    cov_map = {c: round(float(daily_df[c].notna().sum()) / n_rows, 4) for c in real_fno_candidates}
    usable_fno_cols = [c for c, cov in cov_map.items() if cov >= 0.90]
    print("Real NSE F&O feature coverage:", cov_map)
    print("Usable (>=90%):", usable_fno_cols)

    cov_doc = json.loads((docs_dir / "nse_archive_coverage_report.json").read_text(encoding="utf-8")) if (docs_dir / "nse_archive_coverage_report.json").exists() else {}
    fo_hash = cov_doc.get("datasets", {}).get("fo_bhavcopy", {}).get("sha256_partitions_digest", "missing")[:16]

    cfg = load_daily_candidates_config()
    proto = load_eval_protocol(version="1.1.0")
    res = evaluate_daily_learners_matrix(
        daily_df,
        feature_set_names=["price_plus_fno", "price_plus_fno_plus_patterns"],
        learner_names=["logreg_l2", "lgbm_small", "legacy_lgbm"],
        horizons=("1d", "3d", "7d"),
        candidates_cfg=cfg,
        protocol=proto,
        registry_path=reg_path,
        lineage="daily_nsei",
        data_manifest_hash=fo_hash,
        extra_fno_cols=usable_fno_cols,
        compute_perm_importance=True,
    )
    res["real_fno_coverage"] = cov_map
    res["usable_real_fno_cols"] = usable_fno_cols
    res["dataset_manifest"] = ds_manifest.to_dict()
    res["verified_skill_any"] = any(
        lv.get("skill_verdict") == "VERIFIED_SKILL"
        for hv in res["horizons"].values()
        if isinstance(hv, dict)
        for fv in hv.values()
        if isinstance(fv, dict)
        for lv in fv.get("learners", {}).values()
    )
    out_path = docs_dir / "phase9_real_fno_eval.json"
    out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} (verified_skill_any={res['verified_skill_any']})")


if __name__ == "__main__":
    main()
