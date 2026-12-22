"""Phase 23 (G1): Estimate empirical option bid/ask spread model from recorded chain snapshots.

Reads `config/spread_model_v1.yaml` and recorded snapshots (if >= 60 sessions exist),
otherwise writes `docs/spread_model.json` with `recorded_sessions: 0` and `status: "ASSUMED"`.
Never invents spreads.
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

from nifty_fno.ml.provenance import build_run_provenance


def estimate_spread_model(snapshots_df: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    min_sess = int(cfg["eligibility"]["min_recorded_sessions"])
    if snapshots_df is None or snapshots_df.empty:
        return {
            "schema_version": cfg["schema_version"],
            "recorded_sessions": 0,
            "min_recorded_sessions": min_sess,
            "status": cfg["eligibility"]["fallback_label"],
            "overall_median_half_spread_pct": None,
            "by_bucket": {},
        }
    w = snapshots_df.copy()
    w["mid"] = 0.5 * (pd.to_numeric(w["bid"], errors="coerce") + pd.to_numeric(w["ask"], errors="coerce"))
    w["half_spread_pct"] = (pd.to_numeric(w["ask"], errors="coerce") - pd.to_numeric(w["bid"], errors="coerce")) / (2.0 * w["mid"])
    w = w.loc[(w["mid"] > 0) & (w["half_spread_pct"] >= 0)].copy()
    n_sess = int(pd.to_datetime(w["trade_date"]).dt.date.nunique()) if "trade_date" in w.columns and not w.empty else 0
    med = float(w["half_spread_pct"].median()) if not w.empty else None
    status = cfg["eligibility"]["measured_label"] if n_sess >= min_sess else cfg["eligibility"]["fallback_label"]
    return {
        "schema_version": cfg["schema_version"],
        "recorded_sessions": n_sess,
        "min_recorded_sessions": min_sess,
        "status": status,
        "overall_median_half_spread_pct": round(med, 6) if med is not None else None,
        "by_bucket": {},
    }


def main() -> None:
    cfg_path = SERVICE_ROOT / "config" / "spread_model_v1.yaml"
    prov = build_run_provenance([cfg_path], REPO_ROOT)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    snap_path = SERVICE_ROOT / "data" / "chain_snapshots" / "snapshots.parquet"
    df = pd.read_parquet(snap_path) if snap_path.exists() else pd.DataFrame()
    out = {**estimate_spread_model(df, cfg), **prov}
    out_path = SERVICE_ROOT / "docs" / "spread_model.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} (recorded_sessions={out['recorded_sessions']}, status={out['status']})")


if __name__ == "__main__":
    main()
