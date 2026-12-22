"""Phase 19 runner (F3, F4, F5, F9): Cost-aware option replay v2 on real cached NSE bhavcopy."""

from __future__ import annotations

import hashlib
import json
import math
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
    apply_holm_bonferroni,
    evaluate_overlay_vs_baseline,
    load_option_replay_config,
    replay_option_strategies,
)
from nifty_fno.calendar_rules import NSEExpiryCalendar
from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.ml.daily_fno_dataset import build_daily_fno_table
from nifty_fno.ml.daily_learners import (
    load_daily_candidates_config,
    nested_fit_predict_logreg_l2,
    resolve_feature_set_cols,
    select_usable_features_by_coverage,
)
from nifty_fno.ml.evaluation import expanding_walk_forward_folds, load_eval_protocol
from nifty_fno.ml.evaluation_vol import garman_klass_bar_variance
from nifty_fno.ml.horizons import fit_deadband_threshold
from nifty_fno.ml.provenance import build_run_provenance
from nifty_fno.storage.parquet_store import ParquetArchiveStore


def _build_oos_dir_v3_1d(daily_df: pd.DataFrame, merged_cfg: dict[str, Any], proto_ver: str) -> pd.DataFrame:
    proto = load_eval_protocol(version=proto_ver)
    df = daily_df.sort_values("trade_date").reset_index(drop=True).copy()
    close = df["close"].astype(float).to_numpy()
    fwd_ret = np.full(len(df), np.nan, dtype=float)
    fwd_ret[:-1] = (close[1:] / close[:-1]) - 1.0
    valid = np.isfinite(fwd_ret)
    df = df.loc[valid].reset_index(drop=True)
    fwd_ret = fwd_ret[valid]

    raw_cols = resolve_feature_set_cols("price_plus_fno_iv_v3", merged_cfg, df)
    usable_cols, _ = select_usable_features_by_coverage(df, raw_cols, min_coverage_frac=0.90)
    lr_cfg = merged_cfg["learners"]["logreg_l2"]
    folds, _ = expanding_walk_forward_folds(
        len(df),
        bars_ahead=1,
        n_folds=proto.min_folds,
        purge_gap=1 + proto.min_purge_offset,
        embargo=proto.min_embargo_bars,
        val_frac_of_dev_fold=proto.val_frac_of_dev_fold,
        holdout_frac=0.0,
    )
    rows = []
    for f in folds:
        if len(f.train_idx) < 40 or len(f.val_idx) < 15 or len(f.test_idx) == 0:
            continue
        db = fit_deadband_threshold(fwd_ret[f.train_idx], quantile=proto.train_abs_return_quantile, min_floor=proto.min_floor_return)
        y_all = np.where(fwd_ret > db, 1, np.where(fwd_ret < -db, -1, 0))
        probs, _ = nested_fit_predict_logreg_l2(
            df.iloc[f.train_idx][usable_cols],
            y_all[f.train_idx],
            df.iloc[f.val_idx][usable_cols],
            y_all[f.val_idx],
            df.iloc[f.test_idx][usable_cols],
            cfg=lr_cfg,
        )
        for ri, gi in enumerate(f.test_idx):
            rows.append(
                {
                    "signal_date": pd.to_datetime(df.iloc[gi]["trade_date"]).date(),
                    "p_down": float(probs[ri, 0]),
                    "p_up": float(probs[ri, 2]),
                }
            )
    return pd.DataFrame(rows)


def _build_oos_har_vs_vix_1d(daily_df: pd.DataFrame) -> pd.DataFrame:
    df = daily_df.sort_values("trade_date").reset_index(drop=True).copy()
    log_gk = pd.Series(np.log(np.maximum(garman_klass_bar_variance(df), 1e-10)))
    vix = pd.to_numeric(df.get("vix_level", np.nan), errors="coerce")
    feat = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(df["trade_date"]).dt.date,
            "f_d": log_gk,
            "f_w": log_gk.rolling(5, min_periods=5).mean(),
            "f_m": log_gk.rolling(22, min_periods=22).mean(),
            "y_next": log_gk.shift(-1),
            "vix_var_1d": ((vix / 100.0) ** 2) / 252.0,
        }
    ).dropna().reset_index(drop=True)
    X = feat[["f_d", "f_w", "f_m"]].to_numpy(dtype=float)
    y = feat["y_next"].to_numpy(dtype=float)
    folds, _ = expanding_walk_forward_folds(len(feat), bars_ahead=1, n_folds=6, purge_gap=2, embargo=1, holdout_frac=0.0)
    rows = []
    for f in folds:
        tr_all = np.concatenate([f.train_idx, f.val_idx]) if len(f.val_idx) else f.train_idx
        if len(tr_all) < 60 or len(f.test_idx) == 0:
            continue
        reg = Ridge(alpha=1.0).fit(X[tr_all], y[tr_all])
        smear = math.exp(0.5 * float(np.var(y[tr_all] - reg.predict(X[tr_all]), ddof=1)))
        pred = np.exp(reg.predict(X[f.test_idx])) * smear
        for ri, gi in enumerate(f.test_idx):
            rows.append(
                {
                    "signal_date": feat.iloc[gi]["trade_date"],
                    "har_var_1d": float(pred[ri]),
                    "vix_var_1d": float(feat.iloc[gi]["vix_var_1d"]),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    cfg_path = SERVICE_ROOT / "config" / "option_replay_v2.yaml"
    cfg_proto = SERVICE_ROOT / "config" / "eval_protocol_v1.2.1.yaml"
    cfg_v3_path = SERVICE_ROOT / "config" / "daily_fno_feature_sets_v3.yaml"
    prov = build_run_provenance([cfg_path, cfg_proto, cfg_v3_path], REPO_ROOT)
    cfg = load_option_replay_config(cfg_path)

    raw_dir = SERVICE_ROOT / "data" / "daily_raw"
    archive_base = SERVICE_ROOT / "data" / "nse_archives"
    docs_dir = SERVICE_ROOT / "docs"
    rules = DatedRuleResolver(SERVICE_ROOT / "config" / "rules")
    calendar = NSEExpiryCalendar(rules)
    store = ParquetArchiveStore(archive_base)

    fo_df = store.read_dataset("fo_bhavcopy")
    spot_df = pd.read_csv(raw_dir / "spot_daily.csv")
    vix_df = pd.read_csv(raw_dir / "vix_daily.csv")
    replay = replay_option_strategies(fo_df=fo_df, spot_daily_df=spot_df, rules=rules, cfg=cfg)

    # Mirror-based cost sanity decomposition
    mirrors: dict[str, dict[str, float]] = {}
    for h in cfg.horizons:
        for base_s in ("atm_call", "atm_put", "atm_straddle"):
            bl = replay["baselines"].get(f"{h}__long_{base_s}") or {}
            bs = replay["baselines"].get(f"{h}__short_{base_s}_info") or {}
            if bl.get("n_trades") and bs.get("n_trades"):
                mirrors[f"{h}__{base_s}"] = {
                    "net_long_pct": bl["net_mean_pct"],
                    "net_short_pct": bs["net_mean_pct"],
                    "sum_net_long_plus_short_pct": round(bl["net_mean_pct"] + bs["net_mean_pct"], 4),
                    "long_roundtrip_cost_pct": round(bl["statutory_mean_pct"] + bl["slippage_mean_pct"], 4),
                }

    # Build daily v3 feature table for OOS selection-effect overlay tests
    po_df = store.read_dataset("participant_oi")
    global_cues = pd.concat(
        [pd.read_csv(raw_dir / "sp500_daily.csv"), pd.read_csv(raw_dir / "usdinr_daily.csv"), pd.read_csv(raw_dir / "brent_daily.csv")],
        ignore_index=True,
    )
    base_df, _ = build_daily_fno_table(
        spot_daily_df=spot_df, fo_daily_df=None, vix_daily_df=vix_df, fii_dii_df=None,
        participant_oi_df=po_df if not po_df.empty else None, global_cues_df=global_cues,
        rules=rules, calendar=calendar, include_pattern_flags=False,
    )
    v3_fo = pd.read_parquet(archive_base / "fo_daily_v3_features.parquet")
    v3_fo["trade_date"] = pd.to_datetime(v3_fo["trade_date"]).dt.date
    overlap = [c for c in v3_fo.columns if c != "trade_date" and c in base_df.columns]
    daily_df = base_df.drop(columns=overlap).merge(v3_fo, on="trade_date", how="left")
    gk_vol_20d = pd.Series(garman_klass_bar_variance(daily_df), index=daily_df.index).rolling(20, min_periods=5).mean().pipe(lambda s: np.sqrt(s * 252.0))
    daily_df["iv_minus_gk_rv_20d_v3"] = daily_df["iv_atm_monthly_v3"] - gk_vol_20d

    v3_cfg = yaml.safe_load(cfg_v3_path.read_text(encoding="utf-8"))
    learner_cfg = load_daily_candidates_config()
    merged_cfg = dict(learner_cfg)
    merged_cfg["feature_sets"] = {**learner_cfg["feature_sets"], **v3_cfg["feature_sets"]}

    ce_t = replay["trades"]["1d__long_atm_call"][["signal_date", "net_return_pct"]].rename(columns={"net_return_pct": "ce_ret"})
    st_t = replay["trades"]["1d__long_atm_straddle"][["signal_date", "net_return_pct"]].rename(columns={"net_return_pct": "st_ret"})

    dir_oos = _build_oos_dir_v3_1d(daily_df, merged_cfg, cfg.protocol_version)
    dir_m = dir_oos.merge(ce_t, on="signal_date", how="inner")
    prob_thr = float(cfg.overlay_rules["direction_overlay_1d_fno_iv_v3_lr"]["prob_threshold"])
    mask_dir = (dir_m["p_up"] > prob_thr).to_numpy(dtype=bool)
    ov_dir = evaluate_overlay_vs_baseline(
        mask_dir,
        dir_m["ce_ret"].to_numpy(dtype=float),
        horizon_k=1,
        seed=cfg.seed,
        min_block_length_floor=cfg.min_block_length,
        min_block_length_multiplier_k=cfg.min_block_length_multiplier_k,
        n_boot_draws=cfg.n_boot_draws,
        placebo_draws=cfg.placebo_draws,
        min_active_trades=cfg.min_active_trades,
        alpha=cfg.alpha_family,
    )
    ov_dir["benchmark_structure"] = "long_atm_call"
    ov_dir["signal_source"] = cfg.overlay_rules["direction_overlay_1d_fno_iv_v3_lr"]["signal_source"]

    vol_oos = _build_oos_har_vs_vix_1d(daily_df)
    vol_m = vol_oos.merge(st_t, on="signal_date", how="inner")
    mask_vol = (vol_m["har_var_1d"] > vol_m["vix_var_1d"]).to_numpy(dtype=bool)
    ov_vol = evaluate_overlay_vs_baseline(
        mask_vol,
        vol_m["st_ret"].to_numpy(dtype=float),
        horizon_k=1,
        seed=cfg.seed,
        min_block_length_floor=cfg.min_block_length,
        min_block_length_multiplier_k=cfg.min_block_length_multiplier_k,
        n_boot_draws=cfg.n_boot_draws,
        placebo_draws=cfg.placebo_draws,
        min_active_trades=cfg.min_active_trades,
        alpha=cfg.alpha_family,
    )
    ov_vol["benchmark_structure"] = "long_atm_straddle"
    ov_vol["signal_source"] = cfg.overlay_rules["vol_filter_straddle_1d_har"]["signal_source"]

    overlays = {
        "direction_overlay_1d_fno_iv_v3_lr": ov_dir,
        "vol_filter_straddle_1d_har": ov_vol,
    }

    # Holm-Bonferroni across ALL 18 baseline cells + 2 overlays (= 20 tests)
    all_pvals = {k: float(v["p_value_raw"]) for k, v in replay["baselines"].items()}
    for ok, ov in overlays.items():
        all_pvals[f"overlay__{ok}"] = float(ov["placebo_p_value"])
    holm = apply_holm_bonferroni(all_pvals, alpha_family=cfg.alpha_family)

    fo_man_path = docs_dir / "manifests" / "nse_fo_bhavcopy.json"
    report = {
        "schema_version": cfg.schema_version,
        "protocol_version": cfg.protocol_version,
        "mode": cfg.mode,
        "data_disclosure": cfg.data_disclosure,
        "claim_option_pnl_as_live_edge": False,
        **prov,
        "data_manifest_hash": {
            "nse_fo_bhavcopy_manifest": hashlib.sha256(fo_man_path.read_bytes()).hexdigest()[:16],
            "spot_daily_csv_sha16": hashlib.sha256((raw_dir / "spot_daily.csv").read_bytes()).hexdigest()[:16],
        },
        "baselines": replay["baselines"],
        "mirror_decomposition": mirrors,
        "overlays": overlays,
        "holm_bonferroni_20_tests": holm,
        "any_selection_skill_verified": any(ov["verdict"] == "VERIFIED_SELECTION_SKILL" for ov in overlays.values()),
    }
    out_path = docs_dir / "phase19_option_replay_v2_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} (any_selection_skill={report['any_selection_skill_verified']})", flush=True)
    for k, b in replay["baselines"].items():
        print(
            f"  {k:28s} n={b['n_trades']} gross={b['gross_mean_pct']:+.2f}% stat={b['statutory_mean_pct']:.2f}% "
            f"slip={b['slippage_mean_pct']:.2f}% net={b['net_mean_pct']:+.2f}% be_slip={b['break_even_slippage_pct_per_side']}% "
            f"dd_cap={b['max_drawdown_pct_of_capital']}% (INR {b['max_drawdown_inr']}) cap_skip={b['n_skipped_concurrency_cap']}"
        )
    for ok, ov in overlays.items():
        print(
            f"  OVERLAY {ok}: active={ov['n_active']}/{ov['n_obs']} sel={ov['selection_effect_pct']:+.4f}% "
            f"ci=[{ov['ci_low_pct']:+.4f}%, {ov['ci_high_pct']:+.4f}%] p_placebo={ov['placebo_p_value']} -> {ov['verdict']}"
        )


if __name__ == "__main__":
    main()
