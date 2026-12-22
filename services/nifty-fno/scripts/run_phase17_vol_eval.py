"""Phase 17 runner (F1, F7): Fair level-consistent volatility evaluation under Protocol v1.2.1.

Preserves docs/phase13_vol_edge_report.json intact and writes docs/phase17_vol_edge_report_v1_2_1.json
with mandatory run-provenance stamps (`git_head`, `config_blob_sha256`, `generated_at_utc`).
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
    vol_cfg_path = SERVICE_ROOT / "config" / "vol_candidates_v2.yaml"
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

    results: dict[str, Any] = {
        "schema_version": "vol-candidates-v2",
        "protocol_version": proto.protocol_version,
        "primary_loss": "qlike",
        "primary_baselines_daily": ["ewma_gk_ratio_scaled", "ewma_gk_smeared"],
        "primary_baselines_intraday": ["ewma_gk_ratio_scaled", "ewma_gk_smeared", "seasonal_ewma_gk"],
        "diagnostic_baselines": ["ewma_gk_recentred", "ewma_gk_094", "persistence"],
        "signal_wiring": "NONE",
        "vrp_disclaimer": "India VIX is a 30-day constant-maturity implied volatility proxy, NOT the traded option's IV. Zero option P&L is claimed.",
        **prov,
        "horizons": {},
        "vrp_diagnostics": {},
    }

    for h_label, k in (("1d", 1), ("3d", 3), ("5d", 5)):
        res_h = evaluate_vol_series(
            daily,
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
        )
        results["horizons"][h_label] = res_h
        results["vrp_diagnostics"][h_label] = res_h["vrp_diagnostics"]

    df_60 = pd.read_csv(SERVICE_ROOT / "data" / "trained" / "nsei_60m_train_archive.csv")
    ev60 = pd.to_datetime(df_60["event_time"])
    if ev60.dt.tz is None:
        ev60 = ev60.dt.tz_localize(IST)
    else:
        ev60 = ev60.dt.tz_convert(IST)
    mins = ev60.dt.hour * 60 + ev60.dt.minute - (9 * 60 + 15)
    angle = 2.0 * np.pi * np.clip(mins / 375.0, 0.0, 1.0)
    df_60["sin_tod"] = np.sin(angle)
    df_60["cos_tod"] = np.cos(angle)
    med60 = int(max(1, round(float(ev60.dt.date.value_counts().median()))))

    results["horizons"]["60m"] = evaluate_vol_series(
        df_60,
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
    )

    verified_primary = any(
        (hv.get("overall_qlike_verdicts", {}).get(m_name) == "VERIFIED_VOL_SKILL")
        for hv in results["horizons"].values()
        for m_name in ("har_rv", "ridge_log_rv", "garch_11", "egarch_11")
    )
    results["verified_vol_skill_any"] = verified_primary

    # Attach transparent comparison vs Phase 13 (v1.2.0 log-only baseline) if present
    p13_path = docs_dir / "phase13_vol_edge_report.json"
    comp: dict[str, Any] = {}
    if p13_path.exists():
        p13 = json.loads(p13_path.read_text(encoding="utf-8"))
        for h_label, hv in results["horizons"].items():
            p13_h = (p13.get("horizons") or {}).get(h_label) or {}
            comp[h_label] = {}
            for m_name in ("har_rv", "ridge_log_rv", "garch_11", "egarch_11"):
                old_q = ((p13_h.get("models") or {}).get(m_name) or {}).get("qlike_vs_ewma_gk_recentred") or {}
                new_m = (hv["models"].get(m_name) or {})
                comp[h_label][m_name] = {
                    "phase13_log_only_skill": old_q.get("skill"),
                    "phase13_verdict": old_q.get("verdict"),
                    "v1_2_1_ratio_scaled_skill": (new_m.get("qlike_vs_ewma_gk_ratio_scaled") or {}).get("skill"),
                    "v1_2_1_smeared_skill": (new_m.get("qlike_vs_ewma_gk_smeared") or {}).get("skill"),
                    "v1_2_1_seasonal_skill": (new_m.get("qlike_vs_seasonal_ewma_gk") or {}).get("skill"),
                    "v1_2_1_overall_verdict": (hv.get("overall_qlike_verdicts") or {}).get(m_name),
                }
    results["comparison_vs_phase13"] = comp

    out_path = docs_dir / "phase17_vol_edge_report_v1_2_1.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} (verified_vol_skill_any={verified_primary})")
    for h_label, hv in results["horizons"].items():
        bd = hv["baseline_diagnostics"]
        print(
            f"=== {h_label} (n={hv['n_oos']}, n_eff={hv['n_eff']}, "
            f"rat_E[y/f]={bd['ewma_gk_ratio_scaled_mean_y_over_f']}, sme_E[y/f]={bd['ewma_gk_smeared_mean_y_over_f']}) ==="
        )
        for m_name in ("har_rv", "ridge_log_rv", "garch_11", "egarch_11"):
            mv = hv["models"][m_name]
            qrat = mv["qlike_vs_ewma_gk_ratio_scaled"]
            qsme = mv["qlike_vs_ewma_gk_smeared"]
            qlog = mv["qlike_vs_ewma_gk_recentred"]
            seas_str = ""
            if "qlike_vs_seasonal_ewma_gk" in mv:
                qs = mv["qlike_vs_seasonal_ewma_gk"]
                seas_str = f" | seas={qs['skill']:+.4f} ({qs['verdict']})"
            print(
                f"  {m_name:14s} rat={qrat['skill']:+.4f} ({qrat['verdict']}) "
                f"| sme={qsme['skill']:+.4f} ({qsme['verdict']}){seas_str} "
                f"| old_log={qlog['skill']:+.4f} => {hv['overall_qlike_verdicts'][m_name]}"
            )


if __name__ == "__main__":
    main()
