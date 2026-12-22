"""Phase 16: Cost-aware daily option replay on real cached NSE OPTIDX bhavcopy.

Executes pre-registered `config/option_replay.yaml` baselines and OOS forecast overlays.
Strictly HISTORICAL_OPTION_REPLAY (EOD open->close / expiry settlement; NO bid/ask quotes).
"""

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
sys.path.insert(0, str(SERVICE_ROOT / "src"))

from nifty_fno.backtest.option_bhavcopy_replay import (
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


def _build_oos_direction_probs_1d(
    daily_df: pd.DataFrame,
    *,
    merged_cfg: dict[str, Any],
    protocol_version: str = "1.2.0",
) -> pd.DataFrame:
    """Strictly causal expanding walk-forward OOS probs for 1d price_plus_fno_iv_v2 logreg_l2."""
    proto = load_eval_protocol(version=protocol_version)
    df = daily_df.sort_values("trade_date").reset_index(drop=True).copy()
    close = df["close"].astype(float).to_numpy()
    fwd_ret = np.full(len(df), np.nan, dtype=float)
    fwd_ret[:-1] = (close[1:] / close[:-1]) - 1.0
    valid = np.isfinite(fwd_ret)
    df = df.loc[valid].reset_index(drop=True)
    fwd_ret = fwd_ret[valid]

    raw_cols = resolve_feature_set_cols("price_plus_fno_iv_v2", merged_cfg, df)
    usable_cols, _ = select_usable_features_by_coverage(df, raw_cols, min_coverage_frac=0.90)
    lr_cfg = merged_cfg["learners"]["logreg_l2"]
    n_folds = int(proto.min_folds)
    purge = 1 + proto.min_purge_offset  # bars_ahead + offset

    folds, _holdout_idx = expanding_walk_forward_folds(
        len(df),
        bars_ahead=1,
        n_folds=n_folds,
        purge_gap=purge,
        embargo=proto.min_embargo_bars,
        val_frac_of_dev_fold=proto.val_frac_of_dev_fold,
        holdout_frac=0.0,
    )
    out_rows: list[dict[str, Any]] = []
    for f in folds:
        if len(f.train_idx) < 40 or len(f.val_idx) < 15 or len(f.test_idx) == 0:
            continue
        deadband = fit_deadband_threshold(
            fwd_ret[f.train_idx],
            quantile=proto.train_abs_return_quantile,
            min_floor=proto.min_floor_return,
        )
        y_all = np.where(fwd_ret > deadband, 1, np.where(fwd_ret < -deadband, -1, 0))
        probs_te, _meta = nested_fit_predict_logreg_l2(
            df.iloc[f.train_idx][usable_cols],
            y_all[f.train_idx],
            df.iloc[f.val_idx][usable_cols],
            y_all[f.val_idx],
            df.iloc[f.test_idx][usable_cols],
            cfg=lr_cfg,
        )
        # Align class ordering [-1, 0, 1] -> [DOWN, SIDEWAYS, UP]
        for row_i, global_i in enumerate(f.test_idx):
            out_rows.append(
                {
                    "signal_date": pd.to_datetime(df.iloc[global_i]["trade_date"]).date(),
                    "p_down": float(probs_te[row_i, 0]),
                    "p_flat": float(probs_te[row_i, 1]),
                    "p_up": float(probs_te[row_i, 2]),
                }
            )
    return pd.DataFrame(out_rows)


def _build_oos_har_vs_vix_1d(daily_df: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal expanding walk-forward 1d HAR-RV (smearing-corrected) vs VIX-implied 1d var."""
    df = daily_df.sort_values("trade_date").reset_index(drop=True).copy()
    gk = garman_klass_bar_variance(df)
    log_gk = np.log(np.maximum(gk, 1e-10))
    s_lgk = pd.Series(log_gk)
    f_d = s_lgk
    f_w = s_lgk.rolling(5, min_periods=5).mean()
    f_m = s_lgk.rolling(22, min_periods=22).mean()
    y_next = s_lgk.shift(-1)
    vix = pd.to_numeric(df.get("vix_level", np.nan), errors="coerce")
    vix_var_1d = ((vix / 100.0) ** 2) / 252.0

    feat = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(df["trade_date"]).dt.date,
            "f_d": f_d,
            "f_w": f_w,
            "f_m": f_m,
            "y_next": y_next,
            "vix_var_1d": vix_var_1d,
        }
    ).dropna().reset_index(drop=True)

    X = feat[["f_d", "f_w", "f_m"]].to_numpy(dtype=float)
    y = feat["y_next"].to_numpy(dtype=float)
    folds, _holdout_idx = expanding_walk_forward_folds(
        len(feat),
        bars_ahead=1,
        n_folds=6,
        purge_gap=2,
        embargo=1,
        holdout_frac=0.0,
    )
    out_rows: list[dict[str, Any]] = []
    for f in folds:
        tr_all = np.concatenate([f.train_idx, f.val_idx]) if len(f.val_idx) > 0 else f.train_idx
        if len(tr_all) < 60 or len(f.test_idx) == 0:
            continue
        reg = Ridge(alpha=1.0).fit(X[tr_all], y[tr_all])
        resid = y[tr_all] - reg.predict(X[tr_all])
        smear = math.exp(0.5 * float(np.var(resid, ddof=1)))
        pred_var = np.exp(reg.predict(X[f.test_idx])) * smear
        for row_i, global_i in enumerate(f.test_idx):
            out_rows.append(
                {
                    "signal_date": feat.iloc[global_i]["trade_date"],
                    "har_var_1d": float(pred_var[row_i]),
                    "vix_var_1d": float(feat.iloc[global_i]["vix_var_1d"]),
                }
            )
    return pd.DataFrame(out_rows)


def main() -> None:
    repo_root = SERVICE_ROOT.parents[1]
    cfg_path = SERVICE_ROOT / "config" / "option_replay.yaml"
    prov = build_run_provenance(
        [cfg_path, SERVICE_ROOT / "config" / "eval_protocol_v1.2.0.yaml"],
        repo_root,
    )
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
    print(f"Loaded fo_bhavcopy={len(fo_df)} rows, spot_daily={len(spot_df)} rows", flush=True)

    replay = replay_option_strategies(
        fo_df=fo_df,
        spot_daily_df=spot_df,
        rules=rules,
        cfg=cfg,
    )

    # Build daily feature frame for OOS overlay evaluation (uses cached Phase 14 v2 features)
    po_df = store.read_dataset("participant_oi")
    global_cues = pd.concat(
        [
            pd.read_csv(raw_dir / "sp500_daily.csv"),
            pd.read_csv(raw_dir / "usdinr_daily.csv"),
            pd.read_csv(raw_dir / "brent_daily.csv"),
        ],
        ignore_index=True,
    )
    base_df, _ = build_daily_fno_table(
        spot_daily_df=spot_df,
        fo_daily_df=None,
        vix_daily_df=vix_df,
        fii_dii_df=None,
        participant_oi_df=po_df if not po_df.empty else None,
        global_cues_df=global_cues,
        rules=rules,
        calendar=calendar,
        include_pattern_flags=True,
    )
    v2_cache = archive_base / "fo_daily_v2_features.parquet"
    v2_fo = pd.read_parquet(v2_cache)
    v2_fo["trade_date"] = pd.to_datetime(v2_fo["trade_date"]).dt.date
    overlap = [c for c in v2_fo.columns if c != "trade_date" and c in base_df.columns]
    daily_df = base_df.drop(columns=overlap).merge(v2_fo, on="trade_date", how="left")
    gk_var = garman_klass_bar_variance(daily_df)
    gk_vol_20d = pd.Series(gk_var, index=daily_df.index).rolling(20, min_periods=5).mean().pipe(lambda s: np.sqrt(s * 252.0))
    daily_df["iv_minus_gk_rv_20d"] = daily_df["iv_atm_monthly"] - gk_vol_20d

    v2_cfg = yaml.safe_load((SERVICE_ROOT / "config" / "daily_fno_feature_sets.yaml").read_text(encoding="utf-8"))
    learner_cfg = load_daily_candidates_config()
    merged_cfg = dict(learner_cfg)
    merged_cfg["feature_sets"] = {**learner_cfg["feature_sets"], **v2_cfg["feature_sets"]}

    # Overlay 1: direction_overlay_1d_fno_iv_lr
    ce_t = replay["trades"]["1d__long_atm_call"][["signal_date", "net_return_pct"]].rename(columns={"net_return_pct": "ce_ret"})
    pe_t = replay["trades"]["1d__long_atm_put"][["signal_date", "net_return_pct"]].rename(columns={"net_return_pct": "pe_ret"})
    st_t = replay["trades"]["1d__long_atm_straddle"][["signal_date", "net_return_pct"]].rename(columns={"net_return_pct": "st_ret"})

    dir_oos = _build_oos_direction_probs_1d(daily_df, merged_cfg=merged_cfg, protocol_version=cfg.protocol_version)
    dir_m = dir_oos.merge(ce_t, on="signal_date", how="inner").merge(pe_t, on="signal_date", how="inner")
    prob_thr = float(cfg.overlay_rules["direction_overlay_1d_fno_iv_lr"]["prob_threshold"])
    ov_dir_ret = np.where(
        dir_m["p_up"] > prob_thr,
        dir_m["ce_ret"],
        np.where(dir_m["p_down"] > prob_thr, dir_m["pe_ret"], 0.0),
    )
    res_dir = evaluate_overlay_vs_baseline(
        ov_dir_ret,
        dir_m["ce_ret"].to_numpy(dtype=float),
        seed=cfg.seed,
        min_block_length=cfg.min_block_length,
        n_boot_draws=cfg.n_boot_draws,
        alpha=cfg.alpha_family,
    )
    res_dir["signal_source"] = cfg.overlay_rules["direction_overlay_1d_fno_iv_lr"]["signal_source"]
    res_dir["benchmark_strategy"] = "long_atm_call"

    # Overlay 2: vol_filter_straddle_1d_har
    vol_oos = _build_oos_har_vs_vix_1d(daily_df)
    vol_m = vol_oos.merge(st_t, on="signal_date", how="inner")
    ov_vol_ret = np.where(vol_m["har_var_1d"] > vol_m["vix_var_1d"], vol_m["st_ret"], 0.0)
    res_vol = evaluate_overlay_vs_baseline(
        ov_vol_ret,
        vol_m["st_ret"].to_numpy(dtype=float),
        seed=cfg.seed,
        min_block_length=cfg.min_block_length,
        n_boot_draws=cfg.n_boot_draws,
        alpha=cfg.alpha_family,
    )
    res_vol["signal_source"] = cfg.overlay_rules["vol_filter_straddle_1d_har"]["signal_source"]
    res_vol["benchmark_strategy"] = "long_atm_straddle"

    fo_man_path = docs_dir / "manifests" / "nse_fo_bhavcopy.json"
    fo_man_hash = hashlib.sha256(fo_man_path.read_bytes()).hexdigest()[:16] if fo_man_path.exists() else "missing"
    spot_sha = hashlib.sha256((raw_dir / "spot_daily.csv").read_bytes()).hexdigest()[:16]

    report: dict[str, Any] = {
        "schema_version": cfg.schema_version,
        "protocol_version": cfg.protocol_version,
        "mode": cfg.mode,
        "data_disclosure": cfg.data_disclosure,
        "data_manifest_hash": {"nse_fo_bhavcopy_manifest": fo_man_hash, "spot_daily_csv_sha16": spot_sha},
        "claim_option_pnl_as_live_edge": False,
        "registry_note": "Replays already-registered Phase 13/14 forecasts; zero new candidate search performed.",
        **prov,
        "baselines": replay["baselines"],
        "overlays": {
            "direction_overlay_1d_fno_iv_lr": res_dir,
            "vol_filter_straddle_1d_har": res_vol,
        },
    }
    out_path = docs_dir / "phase16_option_replay_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}", flush=True)
    for k, row in report["baselines"].items():
        print(
            f"  {k}: n={row['n_trades']} skip={row['n_skipped']} "
            f"mean={row['mean_net_return_pct']}% [{row['ci_low_pct']}%, {row['ci_high_pct']}%] "
            f"hit={row['hit_rate_pct']}% dd={row['max_drawdown_pct']}% net_inr={row['total_net_pnl_inr']}",
            flush=True,
        )
    for ok, ov in report["overlays"].items():
        print(
            f"  OVERLAY {ok}: n={ov['n_obs']} active={ov['active_rate_pct']}% (active_mean={ov['active_mean_net_return_pct']}%) "
            f"ov={ov['overlay_mean_net_return_pct']}% (vs_cash=[{ov['vs_cash_ci_low_pct']}%, {ov['vs_cash_ci_high_pct']}%] {ov['beats_cash_verdict']}) "
            f"bl={ov['baseline_mean_net_return_pct']}% delta={ov['mean_delta_pct']}% [{ov['ci_low_pct']}%, {ov['ci_high_pct']}%] -> {ov['verdict']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
