"""Phase 22 re-runs (G2, G3, G4a, G5, G6a):
1. Vol v3 (causal GARCH/EGARCH filtering + symmetric ratio-scaling + MDE/INCONCLUSIVE) -> docs/phase22_vol_v3_report.json
2. Option replay v2.1 (ruin-aware sizing + dual break-even slippage) -> docs/phase22_option_replay_v2_1_report.json
3. Asia T1 paired block-bootstrap CIs -> docs/phase22_asia_t1_ci_report.json
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
import yaml

SERVICE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SERVICE_ROOT.parents[1]
sys.path.insert(0, str(SERVICE_ROOT / "src"))

from nifty_fno.backtest.option_bhavcopy_replay import (
    _moving_block_bootstrap_mean_ci,
    load_option_replay_config,
    replay_option_strategies,
)
from nifty_fno.calendar_rules import NSEExpiryCalendar
from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.ml.daily_fno_dataset import build_daily_fno_table
from nifty_fno.ml.daily_learners import TrainFoldPreprocessor
from nifty_fno.ml.evaluation import expanding_walk_forward_folds, load_eval_protocol
from nifty_fno.ml.evaluation_vol import evaluate_vol_series
from nifty_fno.ml.market_clock import assert_asia_features_pit_safe, build_asia_feature_frame
from nifty_fno.ml.provenance import build_run_provenance
from nifty_fno.models.time_contracts import IST
from nifty_fno.storage.parquet_store import ParquetArchiveStore


def _run_vol_v3(docs_dir: Path, reg_path: Path, prov: dict[str, Any]) -> dict[str, Any]:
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
        horizons[h_label] = evaluate_vol_series(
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

    df_60 = pd.read_csv(SERVICE_ROOT / "data" / "trained" / "nsei_60m_train_archive.csv")
    ev60 = pd.to_datetime(df_60["event_time"])
    ev60 = ev60.dt.tz_localize(IST) if ev60.dt.tz is None else ev60.dt.tz_convert(IST)
    mins = ev60.dt.hour * 60 + ev60.dt.minute - (9 * 60 + 15)
    angle = 2.0 * np.pi * np.clip(mins / 375.0, 0.0, 1.0)
    df_60["sin_tod"] = np.sin(angle)
    df_60["cos_tod"] = np.cos(angle)
    med60 = int(max(1, round(float(ev60.dt.date.value_counts().median()))))
    horizons["60m"] = evaluate_vol_series(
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

    verified_any = any(
        (hv.get("overall_qlike_verdicts", {}).get(m) == "VERIFIED_VOL_SKILL")
        for hv in horizons.values()
        for m in ("har_rv", "ridge_log_rv", "garch_11", "egarch_11")
    )
    out = {
        "schema_version": "vol-candidates-v3",
        "protocol_version": proto.protocol_version,
        "legacy_garch_status": "invalid implementation (constant forecast)",
        **prov,
        "horizons": horizons,
        "verified_vol_skill_any": verified_any,
    }
    (docs_dir / "phase22_vol_v3_report.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def _run_replay_v2_1(docs_dir: Path, prov: dict[str, Any]) -> dict[str, Any]:
    cfg_path = SERVICE_ROOT / "config" / "option_replay_v2_1.yaml"
    cfg = load_option_replay_config(cfg_path)
    raw_dir = SERVICE_ROOT / "data" / "daily_raw"
    rules = DatedRuleResolver(SERVICE_ROOT / "config" / "rules")
    store = ParquetArchiveStore(SERVICE_ROOT / "data" / "nse_archives")
    fo_df = store.read_dataset("fo_bhavcopy")
    spot_df = pd.read_csv(raw_dir / "spot_daily.csv")
    replay = replay_option_strategies(fo_df=fo_df, spot_daily_df=spot_df, rules=rules, cfg=cfg)
    out = {
        "schema_version": cfg.schema_version,
        "protocol_version": cfg.protocol_version,
        "mode": cfg.mode,
        "claim_option_pnl_as_live_edge": False,
        **prov,
        "baselines": replay["baselines"],
    }
    (docs_dir / "phase22_option_replay_v2_1_report.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def _run_asia_t1_ci(docs_dir: Path, prov: dict[str, Any]) -> dict[str, Any]:
    asia_cfg = yaml.safe_load((SERVICE_ROOT / "config" / "asia_lead_candidates.yaml").read_text(encoding="utf-8"))
    proto = load_eval_protocol(version="1.2.1")
    raw_dir = SERVICE_ROOT / "data" / "daily_raw"
    asia_dir = raw_dir / "asia"
    spot = pd.read_csv(raw_dir / "spot_daily.csv")
    vix = pd.read_csv(raw_dir / "vix_daily.csv")
    global_cues = pd.concat(
        [pd.read_csv(raw_dir / "sp500_daily.csv"), pd.read_csv(raw_dir / "usdinr_daily.csv"), pd.read_csv(raw_dir / "brent_daily.csv")],
        ignore_index=True,
    )
    rules = DatedRuleResolver(SERVICE_ROOT / "config" / "rules")
    calendar = NSEExpiryCalendar(rules)
    base_df, _ = build_daily_fno_table(
        spot_daily_df=spot, vix_daily_df=vix, global_cues_df=global_cues,
        rules=rules, calendar=calendar, include_pattern_flags=False,
    )
    base_df["trade_date"] = pd.to_datetime(base_df["trade_date"]).dt.date
    nse_days = sorted(base_df["trade_date"].unique().tolist())
    foreign_dfs = {k: pd.read_csv(asia_dir / f"{k}_daily.csv") for k in ("n225", "hsi", "ks11", "axjo", "sse")}
    asia_df, pit_meta = build_asia_feature_frame(nse_days, foreign_dfs)
    assert_asia_features_pit_safe(pit_meta)

    df = base_df.merge(asia_df, on="trade_date", how="left").sort_values("trade_date").reset_index(drop=True)
    controls = list(asia_cfg["controls_feature_set"])
    asia_cols = list(asia_cfg["asia_feature_set"])
    for c in set(controls + ["vix_level"]):
        if c in df.columns:
            df[c] = df[c].shift(1)
    df["prev_close"] = df["close"].astype(float).shift(1)
    df["nifty_gap"] = df["open"].astype(float) / df["prev_close"] - 1.0
    df = df.dropna(subset=["nifty_gap", "ret_1", "vix_pctile_252d", "sp500_overnight_ret"]).reset_index(drop=True)

    y = df["nifty_gap"].to_numpy(dtype=float)
    folds, _ = expanding_walk_forward_folds(len(df), bars_ahead=1, n_folds=proto.min_folds, purge_gap=2, embargo=1, holdout_frac=proto.holdout_frac, min_train_rows=30, min_val_rows=15, min_test_rows=10)
    preds: dict[str, np.ndarray] = {}
    yt_all: list[np.ndarray] = []
    for label, cols in (("controls_only", controls), ("controls_plus_asia", controls + asia_cols)):
        yt, yp = [], []
        for f in folds:
            trva = np.concatenate([f.train_idx, f.val_idx])
            prep = TrainFoldPreprocessor(0.01, 0.99).fit(df.iloc[trva][cols])
            reg = Ridge(alpha=10.0).fit(prep.transform(df.iloc[trva][cols]), y[trva])
            yt.append(y[f.test_idx])
            yp.append(reg.predict(prep.transform(df.iloc[f.test_idx][cols])))
        if not yt_all:
            yt_all = yt
        preds[label] = np.concatenate(yp)
    ya = np.concatenate(yt_all)
    sp_te = np.concatenate([df["sp500_overnight_ret"].to_numpy(dtype=float)[f.test_idx] for f in folds])

    acc_ctrl = (np.sign(ya) == np.sign(preds["controls_only"])).astype(float) * 100.0
    acc_asia = (np.sign(ya) == np.sign(preds["controls_plus_asia"])).astype(float) * 100.0
    acc_sp = (np.sign(ya) == np.sign(sp_te)).astype(float) * 100.0

    ci_acc_diff = _moving_block_bootstrap_mean_ci(acc_asia - acc_ctrl, block_length=5, n_boot=5000, alpha=0.05, seed=42)
    ci_vs_sp = _moving_block_bootstrap_mean_ci(acc_asia - acc_sp, block_length=5, n_boot=5000, alpha=0.05, seed=43)

    # Paired R2 difference via block bootstrap
    se_ctrl = (ya - preds["controls_only"]) ** 2
    se_asia = (ya - preds["controls_plus_asia"]) ** 2
    sst = float(np.sum((ya - np.mean(ya)) ** 2))
    r2_diff = float(np.sum(se_ctrl - se_asia) / max(sst, 1e-12))
    ci_se_diff = _moving_block_bootstrap_mean_ci(se_ctrl - se_asia, block_length=5, n_boot=5000, alpha=0.05, seed=44)
    scale_r2 = len(ya) / max(sst, 1e-12)

    out = {
        "schema_version": "asia-lead-v1",
        "protocol_version": proto.protocol_version,
        "role": "CONTEXT_ONLY",
        **prov,
        "n_oos": int(len(ya)),
        "controls_plus_asia_minus_controls_only": {
            "accuracy_diff_pct": round(float(np.mean(acc_asia - acc_ctrl)), 4),
            "accuracy_diff_ci_95": [round(ci_acc_diff[0], 4), round(ci_acc_diff[1], 4)],
            "r2_diff": round(r2_diff, 4),
            "r2_diff_ci_95": [round(ci_se_diff[0] * scale_r2, 4), round(ci_se_diff[1] * scale_r2, 4)],
        },
        "controls_plus_asia_minus_naive_sp500": {
            "accuracy_diff_pct": round(float(np.mean(acc_asia - acc_sp)), 4),
            "accuracy_diff_ci_95": [round(ci_vs_sp[0], 4), round(ci_vs_sp[1], 4)],
        },
    }
    (docs_dir / "phase22_asia_t1_ci_report.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> None:
    cfg_paths = [
        SERVICE_ROOT / "config" / "eval_protocol_v1.2.1.yaml",
        SERVICE_ROOT / "config" / "vol_candidates_v3.yaml",
        SERVICE_ROOT / "config" / "option_replay_v2_1.yaml",
        SERVICE_ROOT / "config" / "asia_lead_candidates.yaml",
    ]
    prov = build_run_provenance(cfg_paths, REPO_ROOT)
    docs_dir = SERVICE_ROOT / "docs"
    reg_path = docs_dir / "candidate_registry.json"

    v3 = _run_vol_v3(docs_dir, reg_path, prov)
    print(f"Vol v3 done: verified_vol_skill_any={v3['verified_vol_skill_any']}", flush=True)
    rep = _run_replay_v2_1(docs_dir, prov)
    print(f"Replay v2.1 done: {len(rep['baselines'])} cells", flush=True)
    t1 = _run_asia_t1_ci(docs_dir, prov)
    print(f"Asia T1 CI done: acc_diff={t1['controls_plus_asia_minus_controls_only']['accuracy_diff_pct']:+.2f}%", flush=True)


if __name__ == "__main__":
    main()
