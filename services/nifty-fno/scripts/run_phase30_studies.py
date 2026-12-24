"""Phase 30 runner: Compare total realized variance (GK + squared overnight) vs intraday-only GK,
and re-run VRP forecasting + conditional option replay with causal rolling-percentile rank filter.

Preserves Phase 24 & Phase 27 reports intact; writes:
  - docs/phase30_vol_total_var_report.json
  - docs/phase30_vrp_rolling_rank_report.json
"""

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
from nifty_fno.ml.evaluation_vol import evaluate_vol_series
from nifty_fno.ml.provenance import build_run_provenance
from nifty_fno.ml.registry import count_lineage_candidates, register_candidate_evaluation
from nifty_fno.ml.vrp_model import evaluate_vrp_series
from nifty_fno.storage.parquet_store import ParquetArchiveStore


def main() -> None:
    proto_path = SERVICE_ROOT / "config" / "eval_protocol_v1.2.1.yaml"
    vol_cfg_path = SERVICE_ROOT / "config" / "vol_total_var_v5.yaml"
    vrp_cfg_path = SERVICE_ROOT / "config" / "vrp_candidates_v2.yaml"
    rep_cfg_path = SERVICE_ROOT / "config" / "option_replay_v2_1.yaml"
    prov = build_run_provenance([proto_path, vol_cfg_path, vrp_cfg_path, rep_cfg_path], REPO_ROOT)

    vrp_cfg = yaml.safe_load(vrp_cfg_path.read_text(encoding="utf-8"))
    proto = load_eval_protocol(version="1.2.1")
    rep_cfg = load_option_replay_config(rep_cfg_path)

    docs_dir = SERVICE_ROOT / "docs"
    reg_path = docs_dir / "candidate_registry.json"
    raw_dir = SERVICE_ROOT / "data" / "daily_raw"
    archive_base = SERVICE_ROOT / "data" / "nse_archives"

    # ── Part 1: Total Realized Variance (GK + overnight^2) vs Intraday-only GK ─
    spot = pd.read_csv(raw_dir / "spot_daily.csv")
    vix = pd.read_csv(raw_dir / "vix_daily.csv")[["trade_date", "close"]].rename(columns={"close": "vix_level"})
    daily_vol = spot.merge(vix, on="trade_date", how="left")
    daily_vol["vix_level"] = pd.to_numeric(daily_vol["vix_level"], errors="coerce").ffill(limit=1)
    daily_vol["vix_pctile_252d"] = daily_vol["vix_level"].rolling(252, min_periods=20).rank(pct=True)
    daily_vol["vix_chg_5d"] = daily_vol["vix_level"].pct_change(5, fill_method=None) * 100.0
    daily_vol["log_vix_var_1d"] = np.log(np.maximum(((daily_vol["vix_level"] / 100.0) ** 2) / 252.0, 1e-10))
    d_man = json.loads((docs_dir / "manifests" / "daily_spot_daily.json").read_text(encoding="utf-8"))["manifest_hash"]

    vol_horizons: dict[str, Any] = {}
    gk_compare: dict[str, Any] = {}
    for h_label, k in (("1d", 1), ("3d", 3), ("5d", 5)):
        res_tot = evaluate_vol_series(
            df=daily_vol,
            horizon_label=h_label,
            bars_ahead=k,
            is_intraday=False,
            extra_feature_cols=["vix_pctile_252d", "vix_chg_5d", "log_vix_var_1d"],
            vix_col="vix_level",
            protocol=proto,
            registry_path=reg_path,
            lineage="vol_total_var_nsei",
            data_manifest_hash=d_man,
            median_bars_per_session=1,
            include_garch=False,
            primary_baselines=("ewma_gk_ratio_scaled", "ewma_gk_smeared"),
            variance_estimator="gk_plus_overnight",
        )
        res_gk = evaluate_vol_series(
            df=daily_vol,
            horizon_label=h_label,
            bars_ahead=k,
            is_intraday=False,
            extra_feature_cols=["vix_pctile_252d", "vix_chg_5d", "log_vix_var_1d"],
            vix_col="vix_level",
            protocol=proto,
            registry_path=None,
            lineage="vol_nsei",
            data_manifest_hash=d_man,
            median_bars_per_session=1,
            include_garch=False,
            primary_baselines=("ewma_gk_ratio_scaled", "ewma_gk_smeared"),
            variance_estimator="garman_klass",
        )
        vol_horizons[h_label] = res_tot
        gk_compare[h_label] = {
            m: {
                "gk_only_skill_vs_ratio_scaled": res_gk["models"][m]["qlike_vs_ewma_gk_ratio_scaled"]["skill"],
                "gk_only_verdict": res_gk["overall_qlike_verdicts"][m],
                "total_var_skill_vs_ratio_scaled": res_tot["models"][m]["qlike_vs_ewma_gk_ratio_scaled"]["skill"],
                "total_var_verdict": res_tot["overall_qlike_verdicts"][m],
            }
            for m in ("har_rv", "ridge_log_rv")
        }

    vol_report = {
        "schema_version": "vol-total-var-v5",
        "protocol_version": proto.protocol_version,
        "primary_estimator": "gk_plus_overnight",
        "comparison_estimator": "garman_klass",
        **prov,
        "horizons": vol_horizons,
        "comparison_total_vs_gk_only": gk_compare,
        "verified_vol_skill_any": any(
            hv["overall_qlike_verdicts"].get(m) == "VERIFIED_VOL_SKILL"
            for hv in vol_horizons.values()
            for m in ("har_rv", "ridge_log_rv")
        ),
    }
    vol_out = docs_dir / "phase30_vol_total_var_report.json"
    vol_out.write_text(json.dumps(vol_report, indent=2) + "\n", encoding="utf-8")

    # ── Part 2: VRP v2 (total variance + causal rolling-percentile rank) & Conditional Replay ─
    rules = DatedRuleResolver(SERVICE_ROOT / "config" / "rules")
    calendar = NSEExpiryCalendar(rules)
    store = ParquetArchiveStore(archive_base)
    vix_full = pd.read_csv(raw_dir / "vix_daily.csv")
    fo_df = store.read_dataset("fo_bhavcopy")
    global_cues = pd.concat(
        [pd.read_csv(raw_dir / "sp500_daily.csv"), pd.read_csv(raw_dir / "usdinr_daily.csv"), pd.read_csv(raw_dir / "brent_daily.csv")],
        ignore_index=True,
    )
    base_df, _ = build_daily_fno_table(
        spot_daily_df=spot, fo_daily_df=None, vix_daily_df=vix_full, fii_dii_df=None,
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
                reg_path, lineage="vrp_total_var_nsei", horizon=h_label, feature_set="vrp_d23",
                learner_family=c_name, target="log_total_rv_over_iv_var",
                protocol_version=proto.protocol_version, data_manifest_hash=d_man, status="PRIMARY",
            )
    n_cand = max(1, count_lineage_candidates(reg_path, "vrp_total_var_nsei"))

    replay = replay_option_strategies(
        fo_df=fo_df,
        spot_daily_df=spot,
        rules=rules,
        cfg=rep_cfg,
        horizons={"1d": 1, "3d": 3, "5d": 5},
        strategies=["long_atm_straddle", "short_atm_straddle_info"],
    )

    rr_cfg = vrp_cfg["rolling_rank_filter"]
    vrp_horizons: dict[str, Any] = {}
    enc_pvals: dict[str, float] = {}
    replay_pvals: dict[str, float] = {}
    cond_replay: dict[str, Any] = {}
    old_vs_new_vrp: dict[str, Any] = {}

    p24_path = docs_dir / "phase24_vrp_report.json"
    p24 = json.loads(p24_path.read_text(encoding="utf-8")) if p24_path.exists() else {}

    for h_label, k in (("1d", 1), ("3d", 3), ("5d", 5)):
        res_h = evaluate_vrp_series(
            daily_df,
            horizon_label=h_label,
            bars_ahead=k,
            protocol=proto,
            n_candidates_tried=n_cand,
            actionable_skill=float(vrp_cfg["verdict_rule"]["actionable_skill"]),
            variance_estimator="gk_plus_overnight",
            rolling_rank_window=int(rr_cfg["window_obs"]),
            rolling_rank_min_obs=int(rr_cfg["min_obs"]),
            rolling_rank_threshold=float(rr_cfg["active_rank_threshold"]),
        )
        oos_df = res_h.pop("oos_predictions")
        vrp_horizons[h_label] = res_h
        enc_pvals[f"{h_label}__iv_encompassing"] = float(res_h["encompassing_har_and_iv_hac"]["iv_p_value"])

        cond_replay[h_label] = {}
        for s_name in ("long_atm_straddle", "short_atm_straddle_info"):
            t_df = replay["trades"][f"{h_label}__{s_name}"]
            merged = oos_df.merge(t_df, on="signal_date", how="inner")
            if merged.empty:
                continue
            valid_m = np.isfinite(merged["rolling_rank"].to_numpy(dtype=float))
            m_valid = merged.loc[valid_m].reset_index(drop=True)
            if m_valid.empty:
                continue
            mask = m_valid["active_rolling_rank"].to_numpy(dtype=bool)
            ov = evaluate_overlay_vs_baseline(
                mask,
                m_valid["net_return_pct"].to_numpy(dtype=float),
                horizon_k=k,
                seed=rep_cfg.seed,
                placebo_draws=10000,
                min_active_trades=100,
                alpha=rep_cfg.alpha_family,
            )
            act_df = m_valid.loc[mask]
            be = compute_break_even_slippages(act_df)
            gross_needed = float(act_df["statutory_pct"].mean() + act_df["slippage_pct"].mean()) if not act_df.empty else 0.0
            ov["active_gross_mean_pct"] = round(float(act_df["gross_return_pct"].mean()), 4) if not act_df.empty else 0.0
            ov["gross_edge_needed_to_clear_friction_pct"] = round(gross_needed, 4)
            ov["static_cutoff_active_rate_same_window"] = round(
                float((m_valid["ridge_pred"] >= m_valid["train_top_tercile_cutoff"]).mean()), 4
            )
            ov.update(be)
            cond_replay[h_label][s_name] = ov
            replay_pvals[f"{h_label}__{s_name}"] = float(ov["placebo_p_value"])

        p24_h = (p24.get("horizons") or {}).get(h_label) or {}
        old_vs_new_vrp[h_label] = {
            "phase24_gk_har_skill": ((p24_h.get("models") or {}).get("har_ratio") or {}).get("skill"),
            "phase24_gk_ridge_skill": ((p24_h.get("models") or {}).get("ridge_ratio") or {}).get("skill"),
            "phase30_total_har_skill": res_h["models"]["har_ratio"]["skill"],
            "phase30_total_ridge_skill": res_h["models"]["ridge_ratio"]["skill"],
            "phase30_static_active_rate": res_h["static_cutoff_active_rate"],
            "phase30_rolling_rank_active_rate": res_h["rolling_rank_active_rate"],
        }

    vrp_report = {
        "schema_version": vrp_cfg["schema_version"],
        "protocol_version": proto.protocol_version,
        "variance_estimator": "gk_plus_overnight",
        "signal_wiring": "NONE",
        "claim_option_pnl_as_live_edge": False,
        **prov,
        "n_candidates_tried": n_cand,
        "horizons": vrp_horizons,
        "comparison_vs_phase24": old_vs_new_vrp,
        "encompassing_holm": apply_holm_bonferroni(enc_pvals, alpha_family=proto.alpha_family),
        "conditional_replay": cond_replay,
        "conditional_replay_holm": apply_holm_bonferroni(replay_pvals, alpha_family=rep_cfg.alpha_family),
        "verified_vrp_skill_any": any(
            mv.get("verdict") == "VERIFIED_VRP_SKILL"
            for hv in vrp_horizons.values()
            for mv in hv["models"].values()
        ),
    }
    vrp_out = docs_dir / "phase30_vrp_rolling_rank_report.json"
    vrp_out.write_text(json.dumps(vrp_report, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {vol_out} (verified_vol_skill_any={vol_report['verified_vol_skill_any']})")
    print(json.dumps(gk_compare, indent=2))
    print(f"Wrote {vrp_out} (verified_vrp_skill_any={vrp_report['verified_vrp_skill_any']})")
    print(json.dumps(old_vs_new_vrp, indent=2))


if __name__ == "__main__":
    main()
