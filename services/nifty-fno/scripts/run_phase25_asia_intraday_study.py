"""Phase 25 runner (G6b): Stronger Japan/Asia intraday morning-return lead tests under Protocol v1.2.1."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import yaml
import yfinance as yf

SERVICE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SERVICE_ROOT.parents[1]
sys.path.insert(0, str(SERVICE_ROOT / "src"))

from nifty_fno.calendar_rules import NSEExpiryCalendar
from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.ml.daily_fno_dataset import build_daily_fno_table
from nifty_fno.ml.daily_learners import (
    TrainFoldPreprocessor,
    load_daily_candidates_config,
    nested_fit_predict_lgbm_small,
    nested_fit_predict_logreg_l2,
)
from nifty_fno.ml.evaluation import (
    climatology_probs,
    evaluate_oos_predictions,
    expanding_walk_forward_folds,
    load_eval_protocol,
    multiclass_brier_sum,
)
from nifty_fno.ml.horizons import fit_deadband_threshold
from nifty_fno.ml.market_clock import (
    assert_asia_features_pit_safe,
    build_asia_feature_frame,
    build_asia_intraday_morning_features,
)
from nifty_fno.ml.provenance import build_run_provenance
from nifty_fno.ml.registry import count_lineage_candidates, register_candidate_evaluation


def _fetch_60m(ticker: str) -> pd.DataFrame:
    df = yf.download(ticker, period="730d", interval="60m", auto_adjust=False, progress=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    df = df.reset_index()
    ts_col = "Datetime" if "Datetime" in df.columns else df.columns[0]
    return pd.DataFrame(
        {
            "event_time": df[ts_col],
            "open": pd.to_numeric(df["Open"], errors="coerce"),
            "close": pd.to_numeric(df["Close"], errors="coerce"),
        }
    ).dropna()


def _eval_dir(df: pd.DataFrame, *, ret_col: str, feat_cols: list[str], learner_name: str, learner_cfg: dict[str, Any], proto: Any, n_cand: int) -> dict[str, Any]:
    ret_arr = df[ret_col].to_numpy(dtype=float)
    folds, _ = expanding_walk_forward_folds(
        len(df), bars_ahead=1, n_folds=proto.min_folds, purge_gap=2, embargo=1,
        val_frac_of_dev_fold=proto.val_frac_of_dev_fold, holdout_frac=proto.holdout_frac,
        min_train_rows=30, min_val_rows=15, min_test_rows=10,
    )
    oof_y, oof_p, oof_c, fold_bss = [], [], [], []
    for f in folds:
        db = fit_deadband_threshold(ret_arr[f.train_idx], quantile=proto.train_abs_return_quantile, min_floor=proto.min_floor_return)
        y_all = np.where(ret_arr > db, 1, np.where(ret_arr < -db, -1, 0))
        fn = nested_fit_predict_logreg_l2 if learner_name == "logreg_l2" else nested_fit_predict_lgbm_small
        p_te, _ = fn(
            df.iloc[f.train_idx][feat_cols], y_all[f.train_idx],
            df.iloc[f.val_idx][feat_cols], y_all[f.val_idx],
            df.iloc[f.test_idx][feat_cols], cfg=learner_cfg[learner_name],
        )
        c_te = climatology_probs(y_all[f.train_idx], n_out=len(f.test_idx))
        fold_bss.append(1.0 - multiclass_brier_sum(y_all[f.test_idx], p_te) / max(multiclass_brier_sum(y_all[f.test_idx], c_te), 1e-12))
        oof_y.append(y_all[f.test_idx])
        oof_p.append(p_te)
        oof_c.append(c_te)
    return evaluate_oos_predictions(
        y_true_dir=np.concatenate(oof_y), probs_model=np.vstack(oof_p), probs_climatology=np.vstack(oof_c),
        bars_ahead=1, fold_bss_values=fold_bss, protocol=proto, n_candidates_tried=n_cand,
    )


def main() -> None:
    cfg_path = SERVICE_ROOT / "config" / "asia_intraday_candidates.yaml"
    cfg_proto = SERVICE_ROOT / "config" / "eval_protocol_v1.2.1.yaml"
    cfg_cands = SERVICE_ROOT / "config" / "daily_candidates.yaml"
    prov = build_run_provenance([cfg_path, cfg_proto, cfg_cands], REPO_ROOT)
    asia_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    learner_cfg = load_daily_candidates_config(cfg_cands)
    proto = load_eval_protocol(version="1.2.1")

    raw_dir = SERVICE_ROOT / "data" / "daily_raw"
    asia_dir = raw_dir / "asia"
    docs_dir = SERVICE_ROOT / "docs"
    reg_path = docs_dir / "candidate_registry.json"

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

    foreign_daily = {k: pd.read_csv(asia_dir / f"{k}_daily.csv") for k in ("n225", "hsi", "ks11", "axjo", "sse")}
    asia_daily_df, pit_d = build_asia_feature_frame(nse_days, foreign_daily)
    assert_asia_features_pit_safe(pit_d)

    intraday_raw = {k: _fetch_60m(v["ticker"]) for k, v in asia_cfg["intraday_morning_sessions"].items()}
    asia_intra_df, pit_i = build_asia_intraday_morning_features(nse_days, intraday_raw)
    assert_asia_features_pit_safe(pit_i)

    df = base_df.merge(asia_daily_df, on="trade_date", how="left").merge(asia_intra_df, on="trade_date", how="left").sort_values("trade_date").reset_index(drop=True)
    controls_gaps = list(asia_cfg["controls_plus_gaps_feature_set"])
    intra_cols = list(asia_cfg["asia_intraday_feature_set"])
    for c in ("ret_1", "vix_pctile_252d", "sp500_overnight_ret"):
        if c in df.columns:
            df[c] = df[c].shift(1)
    df["prev_close"] = df["close"].astype(float).shift(1)
    df["nifty_gap"] = df["open"].astype(float) / df["prev_close"] - 1.0
    df["after_open_ret"] = df["close"].astype(float) / df["open"].astype(float) - 1.0
    df = df.dropna(subset=["nifty_gap", "after_open_ret", "ret_1", "vix_pctile_252d", "sp500_overnight_ret", "n225_morning_ret"]).reset_index(drop=True)

    for fs_name in ("controls_plus_gaps", "controls_plus_gaps_plus_asia_intraday"):
        for l_name in ("logreg_l2", "lgbm_small"):
            register_candidate_evaluation(
                reg_path, lineage="asia_intraday_nsei", horizon="1d_T2_intraday", feature_set=fs_name,
                learner_family=l_name, target="after_open_dir", protocol_version=proto.protocol_version,
                data_manifest_hash="asia_intraday_v1", status="PRIMARY",
            )
    n_cand = max(1, count_lineage_candidates(reg_path, "asia_intraday_nsei"))

    t2: dict[str, Any] = {}
    for fs_name, cols in (("controls_plus_gaps", controls_gaps), ("controls_plus_gaps_plus_asia_intraday", controls_gaps + intra_cols)):
        t2[fs_name] = {}
        for l_name in ("logreg_l2", "lgbm_small"):
            res = _eval_dir(df, ret_col="after_open_ret", feat_cols=cols, learner_name=l_name, learner_cfg=learner_cfg["learners"], proto=proto, n_cand=n_cand)
            t2[fs_name][l_name] = {
                "n_oos": res["n_oos"], "n_eff": res["n_eff"], "bss": res["bss"],
                "bss_ci_low": res["bss_ci_low"], "bss_ci_high": res["bss_ci_high"],
                "mde_bss_80pct": res["mde_bss_80pct"], "skill_verdict": res["skill_verdict"],
            }

    # Conditional tests: |gap| tercile & gap-vs-n225_morning agreement
    abs_g = df["nifty_gap"].abs()
    df["gap_tercile"] = pd.qcut(abs_g, 3, labels=["low", "mid", "high"])
    cond_summary: dict[str, Any] = {}
    for grp, gdf in df.groupby("gap_tercile", observed=False):
        agree = (np.sign(gdf["nifty_gap"]) == np.sign(gdf["n225_morning_ret"]))
        cond_summary[str(grp)] = {
            "n": int(len(gdf)),
            "after_open_mean_agree_pct": round(float(gdf.loc[agree, "after_open_ret"].mean() * 100.0), 4) if bool(agree.any()) else None,
            "after_open_mean_disagree_pct": round(float(gdf.loc[~agree, "after_open_ret"].mean() * 100.0), 4) if bool((~agree).any()) else None,
        }

    # Placebo shifts
    placebo_results: dict[str, Any] = {}
    for sh in asia_cfg["placebo_shifts"]:
        pdf = df.copy()
        for c in intra_cols:
            pdf[c] = pdf[c].shift(int(sh))
        pr = _eval_dir(pdf, ret_col="after_open_ret", feat_cols=controls_gaps + intra_cols, learner_name="logreg_l2", learner_cfg=learner_cfg["learners"], proto=proto, n_cand=n_cand)
        placebo_results[f"shift_{sh:+d}"] = {"bss": pr["bss"], "skill_verdict": pr["skill_verdict"]}

    verdict_any = any(lv["skill_verdict"] == "VERIFIED_SKILL" for fv in t2.values() for lv in fv.values())
    report = {
        "schema_version": asia_cfg["schema_version"],
        "protocol_version": proto.protocol_version,
        "signal_wiring": "NONE",
        "gift_nifty_status": asia_cfg["gift_nifty_status"],
        **prov,
        "n_rows_aligned": int(len(df)),
        "intraday_window": {
            "first_date": str(df["trade_date"].iloc[0]) if not df.empty else None,
            "last_date": str(df["trade_date"].iloc[-1]) if not df.empty else None,
        },
        "pit_records_verified": int(len(pit_d) + len(pit_i)),
        "n_candidates_tried": n_cand,
        "T2_after_open_direction": t2,
        "conditional_gap_tercile_agreement": cond_summary,
        "placebo_shifts_T2_logreg_l2": placebo_results,
        "verified_asia_intraday_edge_any": verdict_any,
    }
    out_path = docs_dir / "phase25_asia_intraday_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} (n_rows={len(df)}, verified={verdict_any})", flush=True)


if __name__ == "__main__":
    main()
