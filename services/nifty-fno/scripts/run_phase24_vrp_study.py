"""Phase 24 runner (G4b): VRP forecasting & conditional option replay."""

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

from nifty_fno.backtest.option_bhavcopy_replay import (
    apply_holm_bonferroni,
    compute_break_even_slippages,
    evaluate_overlay_vs_baseline,
    load_option_replay_config,
    replay_option_strategies,
)
from nifty_fno.calendar_rules import NSEExpiryCalendar
from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.ml.daily_fno_dataset import build_daily_fno_table
from nifty_fno.ml.evaluation import load_eval_protocol
from nifty_fno.ml.provenance import build_run_provenance
from nifty_fno.ml.registry import count_lineage_candidates, register_candidate_evaluation
from nifty_fno.ml.vrp_model import evaluate_vrp_series
from nifty_fno.storage.parquet_store import ParquetArchiveStore


def main() -> None:
    cfg_vrp_path = SERVICE_ROOT / "config" / "vrp_candidates.yaml"
    cfg_proto_path = SERVICE_ROOT / "config" / "eval_protocol_v1.2.1.yaml"
    cfg_rep_path = SERVICE_ROOT / "config" / "option_replay_v2_1.yaml"
    prov = build_run_provenance([cfg_vrp_path, cfg_proto_path, cfg_rep_path], REPO_ROOT)

    vrp_cfg = yaml.safe_load(cfg_vrp_path.read_text(encoding="utf-8"))
    proto = load_eval_protocol(version="1.2.1")
    rep_cfg = load_option_replay_config(cfg_rep_path)

    raw_dir = SERVICE_ROOT / "data" / "daily_raw"
    archive_base = SERVICE_ROOT / "data" / "nse_archives"
    docs_dir = SERVICE_ROOT / "docs"
    reg_path = docs_dir / "candidate_registry.json"

    rules = DatedRuleResolver(SERVICE_ROOT / "config" / "rules")
    calendar = NSEExpiryCalendar(rules)
    store = ParquetArchiveStore(archive_base)
    spot_df = pd.read_csv(raw_dir / "spot_daily.csv")
    vix_df = pd.read_csv(raw_dir / "vix_daily.csv")
    fo_df = store.read_dataset("fo_bhavcopy")
    global_cues = pd.concat(
        [pd.read_csv(raw_dir / "sp500_daily.csv"), pd.read_csv(raw_dir / "usdinr_daily.csv"), pd.read_csv(raw_dir / "brent_daily.csv")],
        ignore_index=True,
    )
    base_df, _ = build_daily_fno_table(
        spot_daily_df=spot_df, fo_daily_df=None, vix_daily_df=vix_df, fii_dii_df=None,
        participant_oi_df=None, global_cues_df=global_cues,
        rules=rules, calendar=calendar, include_pattern_flags=False,
    )
    v3_fo = pd.read_parquet(archive_base / "fo_daily_v3_features.parquet")
    v3_fo["trade_date"] = pd.to_datetime(v3_fo["trade_date"]).dt.date
    overlap = [c for c in v3_fo.columns if c != "trade_date" and c in base_df.columns]
    daily_df = base_df.drop(columns=overlap).merge(v3_fo, on="trade_date", how="left")

    for h_label in ("1d", "3d", "5d"):
        for c_name in ("har_ratio", "ridge_ratio"):
            register_candidate_evaluation(
                reg_path, lineage="vrp_nsei", horizon=h_label, feature_set="vrp_d23",
                learner_family=c_name, target="log_rv_over_iv_var",
                protocol_version=proto.protocol_version, data_manifest_hash="vrp_v1", status="PRIMARY",
            )
    n_cand = max(1, count_lineage_candidates(reg_path, "vrp_nsei"))

    replay = replay_option_strategies(
        fo_df=fo_df,
        spot_daily_df=spot_df,
        rules=rules,
        cfg=rep_cfg,
        horizons={"1d": 1, "3d": 3, "5d": 5},
        strategies=["long_atm_straddle", "short_atm_straddle_info"],
    )

    horizons_out: dict[str, Any] = {}
    enc_pvals: dict[str, float] = {}
    replay_pvals: dict[str, float] = {}
    cond_replay_out: dict[str, Any] = {}

    for h_label, k in (("1d", 1), ("3d", 3), ("5d", 5)):
        res_h = evaluate_vrp_series(
            daily_df,
            horizon_label=h_label,
            bars_ahead=k,
            protocol=proto,
            n_candidates_tried=n_cand,
            actionable_skill=float(vrp_cfg["verdict_rule"]["actionable_skill"]),
        )
        oos_df = res_h.pop("oos_predictions")
        horizons_out[h_label] = res_h
        enc_pvals[f"{h_label}__iv_encompassing"] = float(res_h["encompassing_har_and_iv_hac"]["iv_p_value"])

        cond_replay_out[h_label] = {}
        for s_name in ("long_atm_straddle", "short_atm_straddle_info"):
            t_df = replay["trades"][f"{h_label}__{s_name}"]
            merged = oos_df.merge(t_df, on="signal_date", how="inner")
            if merged.empty:
                continue
            mask = (merged["ridge_pred"] >= merged["train_top_tercile_cutoff"]).to_numpy(dtype=bool)
            ov = evaluate_overlay_vs_baseline(
                mask,
                merged["net_return_pct"].to_numpy(dtype=float),
                horizon_k=k,
                seed=rep_cfg.seed,
                placebo_draws=10000,
                min_active_trades=100,
                alpha=rep_cfg.alpha_family,
            )
            act_df = merged.loc[mask]
            be = compute_break_even_slippages(act_df)
            gross_needed = float(act_df["statutory_pct"].mean() + act_df["slippage_pct"].mean()) if not act_df.empty else 0.0
            ov["active_gross_mean_pct"] = round(float(act_df["gross_return_pct"].mean()), 4) if not act_df.empty else 0.0
            ov["gross_edge_needed_to_clear_friction_pct"] = round(gross_needed, 4)
            ov.update(be)
            cond_replay_out[h_label][s_name] = ov
            replay_pvals[f"{h_label}__{s_name}"] = float(ov["placebo_p_value"])

    report = {
        "schema_version": vrp_cfg["schema_version"],
        "protocol_version": proto.protocol_version,
        "signal_wiring": "NONE",
        "claim_option_pnl_as_live_edge": False,
        **prov,
        "n_candidates_tried": n_cand,
        "horizons": horizons_out,
        "encompassing_holm": apply_holm_bonferroni(enc_pvals, alpha_family=proto.alpha_family),
        "conditional_replay": cond_replay_out,
        "conditional_replay_holm": apply_holm_bonferroni(replay_pvals, alpha_family=rep_cfg.alpha_family),
        "verified_vrp_skill_any": any(
            mv.get("verdict") == "VERIFIED_VRP_SKILL"
            for hv in horizons_out.values()
            for mv in hv["models"].values()
        ),
    }
    out_path = docs_dir / "phase24_vrp_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} (verified_vrp_skill_any={report['verified_vrp_skill_any']})", flush=True)


if __name__ == "__main__":
    main()
