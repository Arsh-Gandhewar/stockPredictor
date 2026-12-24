"""Phase 32 runner: Evaluate causal touch-probability models vs volatility-scaled baseline."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd
import yaml

SERVICE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SERVICE_ROOT.parents[1]
sys.path.insert(0, str(SERVICE_ROOT / "src"))

from nifty_fno.ml.evaluation import load_eval_protocol
from nifty_fno.ml.provenance import build_run_provenance
from nifty_fno.ml.touch_prob import evaluate_touch_horizon


def main() -> None:
    proto_path = SERVICE_ROOT / "config" / "eval_protocol_v1.2.1.yaml"
    cfg_path = SERVICE_ROOT / "config" / "trade_view_v1.yaml"
    prov = build_run_provenance([proto_path, cfg_path], REPO_ROOT)

    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    proto = load_eval_protocol(version="1.2.1")
    docs_dir = SERVICE_ROOT / "docs"
    reg_path = docs_dir / "candidate_registry.json"

    datasets = {
        "15m": (
            pd.read_csv(SERVICE_ROOT / "data" / "trained" / "nsei_15m_train_archive.csv"),
            json.loads((docs_dir / "manifests" / "nsei_15m_train_archive.json").read_text(encoding="utf-8"))["manifest_hash"],
        ),
        "60m": (
            pd.read_csv(SERVICE_ROOT / "data" / "trained" / "nsei_60m_train_archive.csv"),
            json.loads((docs_dir / "manifests" / "nsei_60m_train_archive.json").read_text(encoding="utf-8"))["manifest_hash"],
        ),
        "1d": (
            pd.read_csv(SERVICE_ROOT / "data" / "daily_raw" / "spot_daily.csv"),
            json.loads((docs_dir / "manifests" / "daily_spot_daily.json").read_text(encoding="utf-8"))["manifest_hash"],
        ),
    }

    tm = cfg["touch_model"]
    horizons_out: dict[str, Any] = {}
    for h_label, spec in tm["horizons"].items():
        df_src, m_hash = datasets[str(spec["interval"])]
        horizons_out[h_label] = evaluate_touch_horizon(
            df_src,
            horizon_label=h_label,
            bars_ahead=int(spec["bars_ahead"]),
            is_intraday=bool(spec["is_intraday"]),
            vol_window=int(tm["vol_window_bars"]),
            min_vol_obs=int(tm["min_vol_obs"]),
            sigma_mult=float(tm["threshold_sigma_mult"]),
            protocol=proto,
            registry_path=reg_path,
            lineage=str(cfg["lineage"]),
            data_manifest_hash=m_hash,
            actionable_bss=float(tm["verdict_rule"]["actionable_bss"]),
        )

    verified_any = any(
        hv[side]["verdict"] == "VERIFIED_TOUCH_SKILL"
        for hv in horizons_out.values()
        for side in ("up", "down")
    )
    report = {
        "schema_version": cfg["schema_version"],
        "protocol_version": proto.protocol_version,
        **prov,
        "horizons": horizons_out,
        "verified_touch_skill_any": verified_any,
    }
    out_path = docs_dir / "phase32_touch_prob_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} (verified_touch_skill_any={verified_any})")
    for h_label, hv in horizons_out.items():
        print(
            f"  {h_label:4s} UP: brier={hv['up']['brier_model']} vs base={hv['up']['brier_baseline']} "
            f"(BSS={hv['up']['bss_vs_vol_baseline']}, ECE={hv['up']['ece_model']}, n={hv['up']['n_oos']}, {hv['up']['verdict']})"
        )
        print(
            f"  {h_label:4s} DN: brier={hv['down']['brier_model']} vs base={hv['down']['brier_baseline']} "
            f"(BSS={hv['down']['bss_vs_vol_baseline']}, ECE={hv['down']['ece_model']}, n={hv['down']['n_oos']}, {hv['down']['verdict']})"
        )


if __name__ == "__main__":
    main()
