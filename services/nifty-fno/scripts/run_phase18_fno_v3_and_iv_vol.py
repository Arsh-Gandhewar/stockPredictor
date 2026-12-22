"""Phase 18 runner (F2): Rebuild per-expiry put-call-parity IV surface (v3) & run real IV-to-volatility eval."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import yaml

SERVICE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SERVICE_ROOT.parents[1]
sys.path.insert(0, str(SERVICE_ROOT / "src"))

from nifty_fno.calendar_rules import NSEExpiryCalendar
from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.ml.daily_fno_dataset import build_daily_fno_table
from nifty_fno.ml.daily_fno_features_v3 import aggregate_fo_bhavcopy_daily_v3
from nifty_fno.ml.daily_learners import evaluate_daily_learners_matrix, load_daily_candidates_config
from nifty_fno.ml.evaluation import load_eval_protocol
from nifty_fno.ml.evaluation_vol import evaluate_vol_iv_series, garman_klass_bar_variance
from nifty_fno.ml.provenance import build_run_provenance
from nifty_fno.storage.parquet_store import ParquetArchiveStore


def main() -> None:
    cfg_proto = SERVICE_ROOT / "config" / "eval_protocol_v1.2.1.yaml"
    cfg_v3_path = SERVICE_ROOT / "config" / "daily_fno_feature_sets_v3.yaml"
    cfg_vol_iv_path = SERVICE_ROOT / "config" / "vol_iv_candidates.yaml"
    cfg_daily_cands = SERVICE_ROOT / "config" / "daily_candidates.yaml"
    prov = build_run_provenance([cfg_proto, cfg_v3_path, cfg_vol_iv_path, cfg_daily_cands], REPO_ROOT)

    v3_cfg = yaml.safe_load(cfg_v3_path.read_text(encoding="utf-8"))
    learner_cfg = load_daily_candidates_config(cfg_daily_cands)
    merged_cfg = dict(learner_cfg)
    merged_cfg["schema_version"] = v3_cfg["schema_version"]
    merged_cfg["feature_sets"] = {**learner_cfg["feature_sets"], **v3_cfg["feature_sets"]}
    params = v3_cfg["parameters"]

    raw_dir = SERVICE_ROOT / "data" / "daily_raw"
    archive_base = SERVICE_ROOT / "data" / "nse_archives"
    docs_dir = SERVICE_ROOT / "docs"
    reg_path = docs_dir / "candidate_registry.json"

    store = ParquetArchiveStore(archive_base)
    fo_df = store.read_dataset("fo_bhavcopy")
    po_df = store.read_dataset("participant_oi")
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

    base_df, _ = build_daily_fno_table(
        spot_daily_df=spot,
        fo_daily_df=None,
        vix_daily_df=vix,
        fii_dii_df=None,
        participant_oi_df=po_df if not po_df.empty else None,
        global_cues_df=global_cues,
        rules=rules,
        calendar=calendar,
        include_pattern_flags=False,
    )
    spot_map = {td: float(cl) for td, cl in zip(pd.to_datetime(base_df["trade_date"]).dt.date, base_df["close"].astype(float))}

    v3_cache = archive_base / "fo_daily_v3_features.parquet"
    if v3_cache.exists():
        print(f"Loading cached v3 F&O features from {v3_cache}", flush=True)
        v3_fo = pd.read_parquet(v3_cache)
        v3_fo["trade_date"] = pd.to_datetime(v3_fo["trade_date"]).dt.date
    else:
        print("Computing v3 per-expiry PCP-forward F&O + IV features...", flush=True)
        v3_fo = aggregate_fo_bhavcopy_daily_v3(
            fo_df,
            spot_close_by_date=spot_map,
            risk_free_rate=float(params["risk_free_rate_annual"]),
            dividend_yield=float(params["dividend_yield_annual"]),
            max_pain_window_pct=float(params["max_pain_strike_window_pct"]),
            atm_pcr_strikes_each_side=int(params["atm_pcr_strikes_each_side"]),
            strike_step=float(params["strike_step_pts"]),
            skew_otm_pct=float(params["skew_otm_moneyness_pct"]),
            min_tick=float(params["min_option_tick_inr"]),
            min_iv_option_price_inr=float(params["min_iv_option_price_inr"]),
            min_pair_contracts_traded=int(params["min_pair_contracts_traded"]),
            parity_strikes_each_side=int(params["parity_strikes_each_side"]),
            parity_residual_tol_pct=float(params["parity_residual_tol_pct"]),
        )
        v3_fo.to_parquet(v3_cache, index=False)

    overlap = [c for c in v3_fo.columns if c != "trade_date" and c in base_df.columns]
    daily_df = base_df.drop(columns=overlap).merge(v3_fo, on="trade_date", how="left")
    gk_var = garman_klass_bar_variance(daily_df)
    gk_vol_20d = pd.Series(gk_var, index=daily_df.index).rolling(20, min_periods=5).mean().pipe(lambda s: np.sqrt(s * 252.0))
    daily_df["iv_minus_gk_rv_20d_v3"] = daily_df["iv_atm_monthly_v3"] - gk_vol_20d

    n_tot = max(1, len(daily_df))
    iv_cols = ["iv_atm_weekly_v3", "iv_atm_monthly_v3", "iv_skew_3pct_weekly_v3", "iv_skew_3pct_monthly_v3", "iv_term_slope_v3", "iv_minus_gk_rv_20d_v3"]
    cov_v3 = {c: round(float(daily_df[c].notna().sum()) / n_tot, 4) for c in iv_cols}
    fwd_wk_src_counts = {str(k): int(v) for k, v in daily_df["fwd_source_weekly_v3"].value_counts(dropna=False).to_dict().items()}
    fwd_mo_src_counts = {str(k): int(v) for k, v in daily_df["fwd_source_monthly_v3"].value_counts(dropna=False).to_dict().items()}
    print("v3 IV coverage:", cov_v3, "wk_fwd_src:", fwd_wk_src_counts, "mo_fwd_src:", fwd_mo_src_counts, flush=True)

    fo_man = json.loads((docs_dir / "manifests" / "nse_fo_bhavcopy.json").read_text(encoding="utf-8"))
    proto = load_eval_protocol(version="1.2.1")

    dir_res = evaluate_daily_learners_matrix(
        daily_df,
        feature_set_names=["price_plus_fno_v3", "price_plus_fno_iv_v3"],
        learner_names=["logreg_l2", "lgbm_small"],
        horizons=("1d", "3d", "7d"),
        candidates_cfg=merged_cfg,
        protocol=proto,
        registry_path=reg_path,
        lineage="daily_nsei",
        data_manifest_hash=fo_man["manifest_hash"],
        compute_perm_importance=False,
    )

    vol_iv_out: dict[str, Any] = {}
    for h_label, k in (("1d", 1), ("3d", 3), ("5d", 5)):
        vol_iv_out[h_label] = evaluate_vol_iv_series(
            daily_df,
            horizon_label=h_label,
            bars_ahead=k,
            protocol=proto,
            registry_path=reg_path,
            lineage="vol_nsei",
            data_manifest_hash=fo_man["manifest_hash"],
        )

    verified_dir = any(
        lv.get("skill_verdict") == "VERIFIED_SKILL"
        for hv in dir_res["horizons"].values()
        if isinstance(hv, dict)
        for fv in hv.values()
        if isinstance(fv, dict)
        for lv in fv.get("learners", {}).values()
    )
    verified_vol_iv = any(
        v == "VERIFIED_VOL_SKILL"
        for hv in vol_iv_out.values()
        for c_name, v in hv.get("overall_qlike_verdicts", {}).items()
        if c_name != "har_rv"
    )

    report = {
        "schema_version": "daily-fno-features-v3",
        "protocol_version": proto.protocol_version,
        "signal_wiring": "NONE",
        "data_manifest_hash": fo_man["manifest_hash"],
        **prov,
        "iv_coverage_v3": cov_v3,
        "fwd_source_weekly_counts": fwd_wk_src_counts,
        "fwd_source_monthly_counts": fwd_mo_src_counts,
        "cumulative_candidates_for_lineage": dir_res["cumulative_candidates_for_lineage"],
        "alpha_bonferroni": dir_res["alpha_bonferroni"],
        "horizons": dir_res["horizons"],
        "vol_iv_evaluation": vol_iv_out,
        "verified_skill_any": verified_dir,
        "verified_vol_iv_skill_any": verified_vol_iv,
    }
    out_path = docs_dir / "phase18_fno_v3_and_iv_vol_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} (verified_skill_any={verified_dir}, verified_vol_iv_skill_any={verified_vol_iv})", flush=True)
    for h in ("1d", "3d", "7d"):
        hv = dir_res["horizons"].get(h, {})
        for fs, fv in hv.items():
            if not isinstance(fv, dict) or "learners" not in fv:
                continue
            lr = fv["learners"]["logreg_l2"]
            lg = fv["learners"]["lgbm_small"]
            print(f"  DIR {h} {fs:24s} | lr={lr['bss']:+.4f} ({lr['skill_verdict']}, mde={lr['mde_bss_80pct']}) | lgb={lg['bss']:+.4f} ({lg['skill_verdict']})")
    for h, hv in vol_iv_out.items():
        enc = hv["encompassing_har_and_iv_hac"]
        print(f"  VOL_IV {h} (n={hv['n_oos']}, n_eff={hv['n_eff']}, enc har={enc['har_coef']} p={enc['har_p_value']} | iv={enc['iv_coef']} p={enc['iv_p_value']}):")
        for c in ("har_vix", "har_iv"):
            mv = hv["models"][c]
            print(f"    {c:8s} vs_har={mv['qlike_vs_har_rv']['skill']:+.4f} ({mv['qlike_vs_har_rv']['verdict']}) | vs_rat={mv['qlike_vs_ewma_gk_ratio_scaled']['skill']:+.4f} | vs_sme={mv['qlike_vs_ewma_gk_smeared']['skill']:+.4f} => {hv['overall_qlike_verdicts'][c]}")


if __name__ == "__main__":
    main()
