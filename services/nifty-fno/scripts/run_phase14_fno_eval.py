"""Phase 14 (S2): Rebuild real 5-year NSE F&O + IV surface features & run decisive v1.2.0 eval."""

from __future__ import annotations

from datetime import timedelta
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import yaml

SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVICE_ROOT / "src"))

from nifty_fno.calendar_rules import NSEExpiryCalendar
from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.ml.daily_fno_dataset import build_daily_fno_table
from nifty_fno.ml.daily_fno_features_v2 import aggregate_fo_bhavcopy_daily_v2
from nifty_fno.ml.daily_learners import (
    assert_records_pit_safe,
    evaluate_daily_learners_matrix,
    load_daily_candidates_config,
)
from nifty_fno.ml.evaluation import load_eval_protocol
from nifty_fno.ml.evaluation_vol import evaluate_vol_series, garman_klass_bar_variance
from nifty_fno.ml.provenance import build_run_provenance
from nifty_fno.models.time_contracts import combine_ist
from nifty_fno.storage.parquet_store import ParquetArchiveStore


def main() -> None:
    repo_root = SERVICE_ROOT.parents[1]
    prov = build_run_provenance(
        [
            SERVICE_ROOT / "config" / "eval_protocol_v1.2.0.yaml",
            SERVICE_ROOT / "config" / "daily_candidates.yaml",
            SERVICE_ROOT / "config" / "daily_fno_feature_sets.yaml",
        ],
        repo_root,
    )
    raw_dir = SERVICE_ROOT / "data" / "daily_raw"
    archive_base = SERVICE_ROOT / "data" / "nse_archives"
    docs_dir = SERVICE_ROOT / "docs"
    reg_path = docs_dir / "candidate_registry.json"

    v2_cfg = yaml.safe_load((SERVICE_ROOT / "config" / "daily_fno_feature_sets.yaml").read_text(encoding="utf-8"))
    learner_cfg = load_daily_candidates_config()
    merged_cfg = dict(learner_cfg)
    merged_cfg["schema_version"] = v2_cfg["schema_version"]
    merged_cfg["feature_sets"] = {**learner_cfg["feature_sets"], **v2_cfg["feature_sets"]}
    params = v2_cfg["parameters"]

    store = ParquetArchiveStore(archive_base)
    fo_df = store.read_dataset("fo_bhavcopy")
    po_df = store.read_dataset("participant_oi")
    print(f"Loaded fo_bhavcopy={len(fo_df)} rows, participant_oi={len(po_df)} rows", flush=True)

    # Verify PIT invariant strictly on all loaded archives
    for name, df in (("fo_bhavcopy", fo_df), ("participant_oi", po_df)):
        checks = [
            {
                "trade_date": td.isoformat(),
                "known_at": kn.isoformat(),
                "decision_time": combine_ist(td + timedelta(days=1), "08:45:00").isoformat(),
            }
            for td, kn in zip(pd.to_datetime(df["trade_date"]).dt.date, pd.to_datetime(df["known_at"]))
        ]
        assert_records_pit_safe(checks)
        print(f"PIT verified: {name} ({len(df)} rows)", flush=True)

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

    base_df, ds_manifest = build_daily_fno_table(
        spot_daily_df=spot,
        fo_daily_df=None,  # join clean v2 features below
        vix_daily_df=vix,
        fii_dii_df=None,
        participant_oi_df=po_df if not po_df.empty else None,
        global_cues_df=global_cues,
        rules=rules,
        calendar=calendar,
        include_pattern_flags=True,
    )
    spot_map = {
        td: float(cl)
        for td, cl in zip(pd.to_datetime(base_df["trade_date"]).dt.date, base_df["close"].astype(float))
    }
    v2_cache = archive_base / "fo_daily_v2_features.parquet"
    if v2_cache.exists():
        print(f"Loading cached v2 F&O features from {v2_cache}", flush=True)
        v2_fo = pd.read_parquet(v2_cache)
        v2_fo["trade_date"] = pd.to_datetime(v2_fo["trade_date"]).dt.date
    else:
        print("Computing v2 per-expiry F&O + Black-76 settlement IV features...", flush=True)
        v2_fo = aggregate_fo_bhavcopy_daily_v2(
            fo_df,
            spot_close_by_date=spot_map,
            risk_free_rate=float(params["risk_free_rate_annual"]),
            max_pain_window_pct=float(params["max_pain_strike_window_pct"]),
            atm_pcr_strikes_each_side=int(params["atm_pcr_strikes_each_side"]),
            strike_step=float(params["strike_step_pts"]),
            skew_otm_pct=float(params["skew_otm_moneyness_pct"]),
            min_tick=float(params["min_option_tick_inr"]),
        )
        v2_fo.to_parquet(v2_cache, index=False)
    overlap_cols = [c for c in v2_fo.columns if c != "trade_date" and c in base_df.columns]
    daily_df = base_df.drop(columns=overlap_cols).merge(v2_fo, on="trade_date", how="left")
    # Trailing 20d annualized GK realized volatility for iv_minus_gk_rv_20d
    gk_var = garman_klass_bar_variance(daily_df)
    gk_vol_20d = pd.Series(gk_var, index=daily_df.index).rolling(20, min_periods=5).mean().pipe(lambda s: np.sqrt(s * 252.0))
    daily_df["iv_minus_gk_rv_20d"] = daily_df["iv_atm_monthly"] - gk_vol_20d

    # Coverage diagnostics for all new v2 columns
    v2_cols = [c for c in v2_fo.columns if c != "trade_date"] + ["iv_minus_gk_rv_20d"]
    n_tot = max(1, len(daily_df))
    cov_v2 = {c: round(float(daily_df[c].notna().sum()) / n_tot, 4) for c in v2_cols}
    print("Phase 14 v2 feature coverage:", json.dumps(cov_v2, indent=2), flush=True)

    fo_man = json.loads((docs_dir / "manifests" / "nse_fo_bhavcopy.json").read_text(encoding="utf-8"))
    proto = load_eval_protocol(version="1.2.0")

    res = evaluate_daily_learners_matrix(
        daily_df,
        feature_set_names=[
            "price_plus_fno_v2",
            "price_plus_fno_iv_v2",
            "price_plus_fno_iv_plus_patterns_v2",
            "price_plus_fno_legacy_ablation",
        ],
        learner_names=["logreg_l2", "lgbm_small", "legacy_lgbm"],
        horizons=("1d", "3d", "7d"),
        candidates_cfg=merged_cfg,
        protocol=proto,
        registry_path=reg_path,
        lineage="daily_nsei",
        data_manifest_hash=fo_man["manifest_hash"],
        compute_perm_importance=True,
    )
    res["feature_coverage_v2"] = cov_v2
    res.update(prov)
    res["dataset_manifest"] = ds_manifest.to_dict()
    res["excluded_features"] = v2_cfg["excluded_features"]

    # Also test Phase 13 QLIKE protocol with IV surface features: does IV/skew beat HAR-only?
    daily_vol = daily_df.copy()
    daily_vol["log_vix_var_1d"] = np.log(np.maximum(((daily_vol["vix_level"] / 100.0) ** 2) / 252.0, 1e-10))
    iv_vol_cols = list(v2_cfg["vol_iv_candidates"]["har_plus_iv_ridge"]["extra_features"])
    vol_iv_out: dict[str, Any] = {}
    for h_label, k in (("1d", 1), ("3d", 3), ("5d", 5)):
        vol_iv_out[h_label] = evaluate_vol_series(
            daily_vol,
            horizon_label=h_label,
            bars_ahead=k,
            is_intraday=False,
            extra_feature_cols=iv_vol_cols,
            vix_col="vix_level",
            protocol=proto,
            registry_path=reg_path,
            lineage="vol_nsei",
            data_manifest_hash=fo_man["manifest_hash"],
            median_bars_per_session=1,
            include_garch=False,
        )
    res["vol_iv_evaluation"] = vol_iv_out
    res["verified_skill_any"] = any(
        lv.get("skill_verdict") == "VERIFIED_SKILL"
        for hv in res["horizons"].values()
        if isinstance(hv, dict)
        for fv in hv.values()
        if isinstance(fv, dict)
        for lv in fv.get("learners", {}).values()
    )

    out_path = docs_dir / "phase14_real_fno_eval.json"
    out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} (verified_skill_any={res['verified_skill_any']})", flush=True)
    for h in ("1d", "3d", "7d"):
        hv = res["horizons"].get(h, {})
        for fs, fv in hv.items():
            if not isinstance(fv, dict) or "learners" not in fv:
                continue
            lr = fv["learners"]["logreg_l2"]
            lg = fv["learners"]["lgbm_small"]
            print(f"  {h} {fs:34s} | lr={lr['bss']:+.4f} ({lr['skill_verdict']}, mde={lr['mde_bss_80pct']}) | lgb={lg['bss']:+.4f} ({lg['skill_verdict']})")


if __name__ == "__main__":
    main()
