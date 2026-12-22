"""Phase 13 runner (S1): Fair volatility-edge re-evaluation & proper VRP diagnostics under v1.2.0."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVICE_ROOT / "src"))

from nifty_fno.ml.evaluation import load_eval_protocol
from nifty_fno.ml.evaluation_vol import evaluate_vol_series
from nifty_fno.ml.provenance import build_run_provenance
from nifty_fno.models.time_contracts import IST


def main() -> None:
    repo_root = SERVICE_ROOT.parents[1]
    prov = build_run_provenance(
        [SERVICE_ROOT / "config" / "eval_protocol_v1.2.0.yaml", SERVICE_ROOT / "config" / "vol_candidates.yaml"],
        repo_root,
    )
    docs_dir = SERVICE_ROOT / "docs"
    reg_path = docs_dir / "candidate_registry.json"
    proto = load_eval_protocol(version="1.2.0")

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

    results: dict[str, object] = {
        "schema_version": "vol-candidates-v1",
        "protocol_version": proto.protocol_version,
        "primary_loss": "qlike",
        "primary_baseline": "ewma_gk_recentred",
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
        )
        results["horizons"][h_label] = res_h  # type: ignore[index]
        results["vrp_diagnostics"][h_label] = res_h["vrp_diagnostics"]  # type: ignore[index]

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

    results["horizons"]["60m"] = evaluate_vol_series(  # type: ignore[index]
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
    )

    # Strict primary verdict: QLIKE vs ewma_gk_recentred across primary models ONLY
    verified_primary = any(
        (hv["models"].get(m_name, {}).get("qlike_vs_ewma_gk_recentred", {}).get("verdict") == "VERIFIED_VOL_SKILL")
        for hv in results["horizons"].values()  # type: ignore[attr-defined]
        for m_name in ("har_rv", "ridge_log_rv", "garch_11", "egarch_11")
    )
    results["verified_vol_skill_any"] = verified_primary
    out_path = docs_dir / "phase13_vol_edge_report.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} (verified_vol_skill_any={verified_primary})")
    for h_label, hv in results["horizons"].items():  # type: ignore[attr-defined]
        print(f"=== {h_label} (n={hv['n_oos']}, n_eff={hv['n_eff']}, bias raw={hv['baseline_diagnostics']['ewma_gk_raw_log_bias']} rec={hv['baseline_diagnostics']['ewma_gk_recentred_log_bias']}) ===")
        for m_name in ("har_rv", "ridge_log_rv", "garch_11", "egarch_11"):
            qr = hv["models"][m_name]["qlike_vs_ewma_gk_recentred"]
            qp = hv["models"][m_name]["qlike_vs_persistence"]
            print(f"  {m_name:14s} QLIKE vs ewma_gk_rec: {qr['skill']:+.4f} ({qr['verdict']}) | vs persist: {qp['skill']:+.4f} ({qp['verdict']})")


if __name__ == "__main__":
    main()
