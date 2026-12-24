"""Phase 27 runner (Item 3): Volatility v4 re-evaluation with verified EGARCH recursion,
seeded simulation for k>1, rescale=True, min_arch_train_obs=100, continuous gap-preserving
returns, forecast diagnostics, and strict plausibility gates.

Preserves `docs/phase22_vol_v3_report.json` intact and writes `docs/phase27_vol_v4_report.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

SERVICE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SERVICE_ROOT.parents[1]
sys.path.insert(0, str(SERVICE_ROOT / "src"))

from nifty_fno.ml.evaluation import load_eval_protocol
from nifty_fno.ml.evaluation_vol import evaluate_vol_series
from nifty_fno.ml.provenance import build_run_provenance
from nifty_fno.models.time_contracts import IST


def main() -> None:
    proto_path = SERVICE_ROOT / "config" / "eval_protocol_v1.2.1.yaml"
    vol_cfg_path = SERVICE_ROOT / "config" / "vol_candidates_v4.yaml"
    prov = build_run_provenance([proto_path, vol_cfg_path], REPO_ROOT)

    docs_dir = SERVICE_ROOT / "docs"
    reg_path = docs_dir / "candidate_registry.json"
    proto = load_eval_protocol(version="1.2.1")

    spot = pd.read_csv(SERVICE_ROOT / "data" / "daily_raw" / "spot_daily.csv")
    vix = pd.read_csv(SERVICE_ROOT / "data" / "daily_raw" / "vix_daily.csv")[["trade_date", "close"]].rename(
        columns={"close": "vix_level"}
    )
    daily = spot.merge(vix, on="trade_date", how="left")
    daily["vix_level"] = pd.to_numeric(daily["vix_level"], errors="coerce").ffill(limit=1)
    daily["vix_pctile_252d"] = daily["vix_level"].rolling(252, min_periods=20).rank(pct=True)
    daily["vix_chg_5d"] = daily["vix_level"].pct_change(5, fill_method=None) * 100.0
    daily["log_vix_var_1d"] = np.log(np.maximum(((daily["vix_level"] / 100.0) ** 2) / 252.0, 1e-10))

    d_man = json.loads((docs_dir / "manifests" / "daily_spot_daily.json").read_text(encoding="utf-8"))["manifest_hash"]
    h60_man = json.loads((docs_dir / "manifests" / "nsei_60m_train_archive.json").read_text(encoding="utf-8"))["manifest_hash"]

    horizons: dict[str, Any] = {}
    for h_label, k in (("1d", 1), ("3d", 3), ("5d", 5)):
        common_kw = dict(
            df=daily,
            horizon_label=h_label,
            bars_ahead=k,
            is_intraday=False,
            extra_feature_cols=["vix_pctile_252d", "vix_chg_5d", "log_vix_var_1d"],
            vix_col="vix_level",
            protocol=proto,
            registry_path=reg_path,
            lineage="vol_nsei",
            data_manifest_hash=d_man,
            median_bars_per_session=1,
            include_garch=True,
            primary_baselines=("ewma_gk_ratio_scaled", "ewma_gk_smeared"),
            min_arch_train_obs=100,
            egarch_simulations=1000,
            egarch_sim_seed=42,
        )
        try:
            res_h = evaluate_vol_series(**common_kw, enforce_plausibility=True)
            res_h["plausibility_gate_triggered"] = False
            res_h["plausibility_gate_error"] = None
        except ValueError as exc:
            # Record the strict plausibility hard-fail honestly and attach full diagnostics (no tuning).
            res_h = evaluate_vol_series(**common_kw, enforce_plausibility=False)
            res_h["plausibility_gate_triggered"] = True
            res_h["plausibility_gate_error"] = str(exc)
            for m_k, fd_v in (res_h.get("forecast_diagnostics") or {}).items():
                if isinstance(fd_v, dict) and fd_v.get("overall_ratio_scaled", {}).get("plausibility_ok") is False:
                    res_h["overall_qlike_verdicts"][m_k] = "PLAUSIBILITY_FAILED"
        horizons[h_label] = res_h

    df_60 = pd.read_csv(SERVICE_ROOT / "data" / "trained" / "nsei_60m_train_archive.csv")
    ev60 = pd.to_datetime(df_60["event_time"])
    ev60 = ev60.dt.tz_localize(IST) if ev60.dt.tz is None else ev60.dt.tz_convert(IST)
    mins = ev60.dt.hour * 60 + ev60.dt.minute - (9 * 60 + 15)
    angle = 2.0 * np.pi * np.clip(mins / 375.0, 0.0, 1.0)
    df_60["sin_tod"] = np.sin(angle)
    df_60["cos_tod"] = np.cos(angle)
    med60 = int(max(1, round(float(ev60.dt.date.value_counts().median()))))
    common_60 = dict(
        df=df_60,
        horizon_label="60m",
        bars_ahead=1,
        is_intraday=True,
        extra_feature_cols=["sin_tod", "cos_tod"],
        vix_col=None,
        protocol=proto,
        registry_path=reg_path,
        lineage="vol_nsei",
        data_manifest_hash=h60_man,
        median_bars_per_session=med60,
        include_garch=True,
        primary_baselines=("ewma_gk_ratio_scaled", "ewma_gk_smeared", "seasonal_ewma_gk"),
        min_arch_train_obs=100,
        egarch_simulations=1000,
        egarch_sim_seed=42,
    )
    try:
        res_60 = evaluate_vol_series(**common_60, enforce_plausibility=True)
        res_60["plausibility_gate_triggered"] = False
        res_60["plausibility_gate_error"] = None
    except ValueError as exc:
        res_60 = evaluate_vol_series(**common_60, enforce_plausibility=False)
        res_60["plausibility_gate_triggered"] = True
        res_60["plausibility_gate_error"] = str(exc)
        for m_k, fd_v in (res_60.get("forecast_diagnostics") or {}).items():
            if isinstance(fd_v, dict) and fd_v.get("overall_ratio_scaled", {}).get("plausibility_ok") is False:
                res_60["overall_qlike_verdicts"][m_k] = "PLAUSIBILITY_FAILED"
    horizons["60m"] = res_60

    p22_path = docs_dir / "phase22_vol_v3_report.json"
    comp: dict[str, Any] = {}
    if p22_path.exists():
        p22 = json.loads(p22_path.read_text(encoding="utf-8"))
        for h_label, hv in horizons.items():
            p22_h = (p22.get("horizons") or {}).get(h_label) or {}
            comp[h_label] = {}
            for m_name in ("har_rv", "ridge_log_rv", "garch_11", "egarch_11"):
                old_q = ((p22_h.get("models") or {}).get(m_name) or {}).get("qlike_vs_ewma_gk_ratio_scaled") or {}
                new_q = ((hv.get("models") or {}).get(m_name) or {}).get("qlike_vs_ewma_gk_ratio_scaled") or {}
                comp[h_label][m_name] = {
                    "phase22_skill_vs_ratio_scaled": old_q.get("skill"),
                    "phase22_loss_model": old_q.get("mean_loss_model"),
                    "phase27_skill_vs_ratio_scaled": new_q.get("skill"),
                    "phase27_loss_model": new_q.get("mean_loss_model"),
                    "phase27_overall_verdict": (hv.get("overall_qlike_verdicts") or {}).get(m_name),
                }

    verified_any = any(
        (hv.get("overall_qlike_verdicts", {}).get(m) == "VERIFIED_VOL_SKILL")
        for hv in horizons.values()
        for m in ("har_rv", "ridge_log_rv", "garch_11", "egarch_11")
    )
    out = {
        "schema_version": "vol-candidates-v4",
        "protocol_version": proto.protocol_version,
        "legacy_arch_status": "invalid implementation (bare except, purge-gap stitching, rescale=False, arch 9.0.0 EGARCH forecast bug)",
        **prov,
        "horizons": horizons,
        "comparison_vs_phase22": comp,
        "verified_vol_skill_any": verified_any,
    }
    out_path = docs_dir / "phase27_vol_v4_report.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} (verified_vol_skill_any={verified_any})", flush=True)
    for h_label, hv in horizons.items():
        print(f"=== {h_label} (arch_skipped_folds={hv['arch_skipped_folds']}) ===")
        for m_name in ("har_rv", "ridge_log_rv", "garch_11", "egarch_11"):
            mv = hv["models"].get(m_name) or {}
            q_rat = mv.get("qlike_vs_ewma_gk_ratio_scaled") or {}
            old_s = comp.get(h_label, {}).get(m_name, {}).get("phase22_skill_vs_ratio_scaled")
            print(
                f"  {m_name:14s}: old={old_s} -> new={q_rat.get('skill')} "
                f"(loss_m={q_rat.get('mean_loss_model')}, loss_b={q_rat.get('mean_loss_baseline')}) "
                f"=> {hv['overall_qlike_verdicts'].get(m_name)}"
            )


if __name__ == "__main__":
    main()
