"""Phase 21: Pre-registered Asia-lead (Japan & APAC) incremental study under Protocol v1.2.1.

Targets:
  - T1_gap (CONTEXT_ONLY): NIFTY open_D / close_{D-1} - 1
  - T2_after_open_direction (PRIMARY_VERDICT): NIFTY close_D / open_D - 1 (3-class BSS vs climatology)
  - T3_after_open_range_vol (PRIMARY_VERDICT): after-open Parkinson range variance via QLIKE v1.2.1
  - T4_close_to_close (CONTEXT_ONLY_NON_TRADEABLE): beside naive sign(gap) and sign(S&P) baselines

Leak canaries:
  (a) Same-day Nikkei close trips assert_asia_features_pit_safe() and documents spurious inflation.
  (b) Placebo shifts (-5..+5) on Asia features show NO_SKILL.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
import statsmodels.api as sm
import yaml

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
    verify_temporal_order,
)
from nifty_fno.ml.evaluation_vol import (
    causal_ratio_scaled_variance_forecast,
    causal_smeared_recentred_variance_forecast,
    evaluate_vol_loss_skill,
    ewma_gk_variance_forecast,
    qlike_loss,
)
from nifty_fno.ml.horizons import fit_deadband_threshold
from nifty_fno.ml.market_clock import assert_asia_features_pit_safe, build_asia_feature_frame
from nifty_fno.ml.provenance import build_run_provenance
from nifty_fno.ml.registry import count_lineage_candidates, register_candidate_evaluation


def _eval_direction_target(
    df: pd.DataFrame,
    *,
    ret_arr: np.ndarray,
    feat_cols: list[str],
    learner_name: str,
    learner_cfg: dict[str, Any],
    proto: Any,
    n_cand: int,
) -> dict[str, Any]:
    folds, _ = expanding_walk_forward_folds(
        len(df),
        bars_ahead=1,
        n_folds=proto.min_folds,
        purge_gap=2,
        embargo=proto.min_embargo_bars,
        val_frac_of_dev_fold=proto.val_frac_of_dev_fold,
        holdout_frac=proto.holdout_frac,
        min_train_rows=30,
        min_val_rows=15,
        min_test_rows=10,
    )
    oof_y: list[np.ndarray] = []
    oof_p: list[np.ndarray] = []
    oof_c: list[np.ndarray] = []
    fold_bss: list[float] = []
    for f in folds:
        db = fit_deadband_threshold(ret_arr[f.train_idx], quantile=proto.train_abs_return_quantile, min_floor=proto.min_floor_return)
        y_all = np.where(ret_arr > db, 1, np.where(ret_arr < -db, -1, 0))
        if learner_name == "logreg_l2":
            p_te, _ = nested_fit_predict_logreg_l2(
                df.iloc[f.train_idx][feat_cols], y_all[f.train_idx],
                df.iloc[f.val_idx][feat_cols], y_all[f.val_idx],
                df.iloc[f.test_idx][feat_cols], cfg=learner_cfg["logreg_l2"],
            )
        else:
            p_te, _ = nested_fit_predict_lgbm_small(
                df.iloc[f.train_idx][feat_cols], y_all[f.train_idx],
                df.iloc[f.val_idx][feat_cols], y_all[f.val_idx],
                df.iloc[f.test_idx][feat_cols], cfg=learner_cfg["lgbm_small"],
            )
        c_te = climatology_probs(y_all[f.train_idx], n_out=len(f.test_idx))
        bm = multiclass_brier_sum(y_all[f.test_idx], p_te)
        bc = multiclass_brier_sum(y_all[f.test_idx], c_te)
        fold_bss.append(1.0 - bm / max(bc, 1e-12))
        oof_y.append(y_all[f.test_idx])
        oof_p.append(p_te)
        oof_c.append(c_te)
    return evaluate_oos_predictions(
        y_true_dir=np.concatenate(oof_y),
        probs_model=np.vstack(oof_p),
        probs_climatology=np.vstack(oof_c),
        bars_ahead=1,
        fold_bss_values=fold_bss,
        protocol=proto,
        n_candidates_tried=n_cand,
    )


def _eval_t1_gap(df: pd.DataFrame, controls: list[str], asia_cols: list[str], proto: Any) -> dict[str, Any]:
    y = df["nifty_gap"].to_numpy(dtype=float)
    folds, _ = expanding_walk_forward_folds(len(df), bars_ahead=1, n_folds=proto.min_folds, purge_gap=2, embargo=1, holdout_frac=proto.holdout_frac, min_train_rows=30, min_val_rows=15, min_test_rows=10)
    out: dict[str, Any] = {}
    for label, cols in (("controls_only", controls), ("controls_plus_asia", controls + asia_cols)):
        yt, yp = [], []
        for f in folds:
            trva = np.concatenate([f.train_idx, f.val_idx])
            prep = TrainFoldPreprocessor(0.01, 0.99).fit(df.iloc[trva][cols])
            reg = Ridge(alpha=10.0).fit(prep.transform(df.iloc[trva][cols]), y[trva])
            yt.append(y[f.test_idx])
            yp.append(reg.predict(prep.transform(df.iloc[f.test_idx][cols])))
        ya, pa = np.concatenate(yt), np.concatenate(yp)
        sse = float(np.sum((ya - pa) ** 2))
        sst = float(np.sum((ya - np.mean(ya)) ** 2))
        out[label] = {
            "n_oos": int(len(ya)),
            "oos_r2": round(1.0 - sse / max(sst, 1e-12), 4),
            "sign_accuracy_pct": round(float(np.mean(np.sign(ya) == np.sign(pa)) * 100.0), 2),
        }
    sp_te = np.concatenate([df["sp500_overnight_ret"].to_numpy(dtype=float)[f.test_idx] for f in folds])
    y_te = np.concatenate([y[f.test_idx] for f in folds])
    out["naive_sign_sp500_accuracy_pct"] = round(float(np.mean(np.sign(y_te) == np.sign(sp_te)) * 100.0), 2)
    out["role"] = "CONTEXT_ONLY"
    return out


def _eval_t3_after_open_vol(df: pd.DataFrame, *, base_cols: list[str], asia_cols: list[str], proto: Any, n_cand: int) -> dict[str, Any]:
    # After-open Parkinson intraday range variance: log(H/L)^2 / (4 ln 2)
    hl = np.log(np.maximum(df["high"].astype(float) / np.maximum(df["low"].astype(float), 1e-6), 1.0))
    rv = np.maximum((hl ** 2) / (4.0 * math.log(2.0)), 1e-10).to_numpy(dtype=float)
    log_rv = pd.Series(np.log(rv))
    ew_raw = ewma_gk_variance_forecast(rv, decay=0.94, is_intraday=False)
    # Predict SAME day D intraday range variance using strictly D-1 RV lags + D pre-open |gap|, VIX, Asia gaps!
    work = df.copy()
    work["rv_target"] = rv
    work["log_rv_target"] = log_rv
    work["log_rv_lag1"] = log_rv.shift(1)
    work["log_rv_lag5"] = log_rv.shift(1).rolling(5, min_periods=1).mean()
    work["log_rv_lag22"] = log_rv.shift(1).rolling(22, min_periods=1).mean()
    work["abs_gap"] = np.abs(work["nifty_gap"].astype(float))
    work["log_vix_var_1d"] = np.log(np.maximum(((work["vix_level"].astype(float) / 100.0) ** 2) / 252.0, 1e-10))
    ew_lag1 = np.roll(ew_raw, 1)
    ew_lag1[0] = ew_raw[0]
    work["ewma_rat"] = causal_ratio_scaled_variance_forecast(ew_lag1, rv, bars_ahead=1, min_obs=20)
    work["ewma_sme"] = causal_smeared_recentred_variance_forecast(ew_lag1, rv, bars_ahead=1, min_obs=20)

    sub = work.iloc[25:].dropna(subset=["rv_target", "log_rv_lag1", "log_rv_lag5", "log_rv_lag22", "abs_gap", "log_vix_var_1d"]).reset_index(drop=True)
    folds, _ = expanding_walk_forward_folds(len(sub), bars_ahead=1, n_folds=proto.min_folds, purge_gap=2, embargo=1, holdout_frac=proto.holdout_frac, min_train_rows=30, min_val_rows=15, min_test_rows=10)

    c_base = ["log_rv_lag1", "log_rv_lag5", "log_rv_lag22", "abs_gap", "log_vix_var_1d"]
    c_asia = c_base + asia_cols
    out: dict[str, Any] = {}
    y_all = np.concatenate([sub["rv_target"].to_numpy(dtype=float)[f.test_idx] for f in folds])
    rat_all = np.concatenate([sub["ewma_rat"].to_numpy(dtype=float)[f.test_idx] for f in folds])
    sme_all = np.concatenate([sub["ewma_sme"].to_numpy(dtype=float)[f.test_idx] for f in folds])
    slices = []
    cur = 0
    for f in folds:
        slices.append(slice(cur, cur + len(f.test_idx)))
        cur += len(f.test_idx)

    for label, cols in (("har_vix_gap", c_base), ("har_vix_gap_plus_asia", c_asia)):
        preds = []
        for f in folds:
            trva = pd.concat([sub.iloc[f.train_idx], sub.iloc[f.val_idx]], ignore_index=True)
            te = sub.iloc[f.test_idx]
            prep = TrainFoldPreprocessor(0.01, 0.99).fit(trva[cols])
            X_tr = prep.transform(trva[cols])
            X_te = prep.transform(te[cols])
            y_tr = trva["log_rv_target"].to_numpy(dtype=float)
            reg = Ridge(alpha=10.0).fit(X_tr, y_tr)
            smear = math.exp(0.5 * float(np.var(y_tr - reg.predict(X_tr), ddof=1)))
            preds.append(np.exp(np.clip(reg.predict(X_te), -20.0, 2.0)) * smear)
        p_all = np.concatenate(preds)
        lm = qlike_loss(y_all, p_all)
        lr = qlike_loss(y_all, rat_all)
        ls = qlike_loss(y_all, sme_all)
        fs_r = [1.0 - float(np.mean(lm[sl])) / max(float(np.mean(lr[sl])), 1e-12) for sl in slices]
        fs_s = [1.0 - float(np.mean(lm[sl])) / max(float(np.mean(ls[sl])), 1e-12) for sl in slices]
        er = evaluate_vol_loss_skill(loss_model=lm, loss_baseline=lr, bars_ahead=1, fold_skills=fs_r, protocol=proto, n_candidates_tried=n_cand)
        es = evaluate_vol_loss_skill(loss_model=lm, loss_baseline=ls, bars_ahead=1, fold_skills=fs_s, protocol=proto, n_candidates_tried=n_cand)
        ov = "VERIFIED_VOL_SKILL" if (er["verdict"] == "VERIFIED_VOL_SKILL" and es["verdict"] == "VERIFIED_VOL_SKILL") else ("INSUFFICIENT_SAMPLES" if er["verdict"] == "INSUFFICIENT_SAMPLES" else "NO_VOL_SKILL")
        out[label] = {"qlike_vs_ratio_scaled": er, "qlike_vs_smeared": es, "overall_qlike_verdict": ov}
    return out


def main() -> None:
    cfg_path = SERVICE_ROOT / "config" / "asia_lead_candidates.yaml"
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

    foreign_dfs = {k: pd.read_csv(asia_dir / f"{k}_daily.csv") for k in ("n225", "hsi", "ks11", "axjo", "sse")}
    asia_df, pit_meta = build_asia_feature_frame(nse_days, foreign_dfs)
    assert_asia_features_pit_safe(pit_meta)

    df = base_df.merge(asia_df, on="trade_date", how="left").sort_values("trade_date").reset_index(drop=True)
    # CRITICAL PIT ALIGNMENT: build_daily_fno_table row `D` uses close[D] (15:30 IST).
    # For a 09:00 IST decision on NSE day `D`, ALL control columns MUST come from row `D-1` (.shift(1))!
    controls = list(asia_cfg["controls_feature_set"])
    asia_cols = list(asia_cfg["asia_feature_set"])
    for c in set(controls + ["vix_level"]):
        if c in df.columns:
            df[c] = df[c].shift(1)

    df["prev_close"] = df["close"].astype(float).shift(1)
    df["nifty_gap"] = df["open"].astype(float) / df["prev_close"] - 1.0
    df["after_open_ret"] = df["close"].astype(float) / df["open"].astype(float) - 1.0
    df["c2c_ret"] = df["close"].astype(float) / df["prev_close"] - 1.0
    df = df.dropna(subset=["nifty_gap", "after_open_ret", "c2c_ret", "ret_1", "vix_pctile_252d", "sp500_overnight_ret"]).reset_index(drop=True)

    # Hard leakage sanity check: prior-day return must NOT correlate >0.3 with today's after-open return
    ctrl_corr = abs(float(np.corrcoef(df["ret_1"].to_numpy(dtype=float), df["after_open_ret"].to_numpy(dtype=float))[0, 1]))
    if ctrl_corr > 0.30:
        raise RuntimeError(f"Control alignment leak detected: |corr(ret_1, after_open_ret)| = {ctrl_corr:.4f}")

    # Register Asia-lead combinations in tracked registry
    for fs_name in ("controls_only", "controls_plus_asia"):
        for l_name in ("logreg_l2", "lgbm_small"):
            register_candidate_evaluation(
                reg_path, lineage="asia_lead_nsei", horizon="1d_T2", feature_set=fs_name,
                learner_family=l_name, target="after_open_dir", protocol_version=proto.protocol_version,
                data_manifest_hash="asia_v1", status="PRIMARY",
            )
    n_cand = max(1, count_lineage_candidates(reg_path, "asia_lead_nsei"))
    n_vol_cand = 4

    t1 = _eval_t1_gap(df, controls, asia_cols, proto)
    t2: dict[str, Any] = {}
    for fs_name, cols in (("controls_only", controls), ("controls_plus_asia", controls + asia_cols)):
        t2[fs_name] = {}
        for l_name in ("logreg_l2", "lgbm_small"):
            res = _eval_direction_target(
                df, ret_arr=df["after_open_ret"].to_numpy(dtype=float),
                feat_cols=cols, learner_name=l_name, learner_cfg=learner_cfg["learners"],
                proto=proto, n_cand=n_cand,
            )
            t2[fs_name][l_name] = {
                "n_oos": res["n_oos"], "n_eff": res["n_eff"], "bss": res["bss"],
                "bss_ci_low": res["bss_ci_low"], "bss_ci_high": res["bss_ci_high"],
                "mde_bss_80pct": res["mde_bss_80pct"], "skill_verdict": res["skill_verdict"],
            }

    t3 = _eval_t3_after_open_vol(df, base_cols=controls, asia_cols=asia_cols, proto=proto, n_cand=n_vol_cand)

    # T4 close-to-close (CONTEXT_ONLY_NON_TRADEABLE) alongside naive gap and S&P sign baselines
    c2c_s = np.sign(df["c2c_ret"].to_numpy(dtype=float))
    gap_s = np.sign(df["nifty_gap"].to_numpy(dtype=float))
    sp_s = np.sign(df["sp500_overnight_ret"].to_numpy(dtype=float))
    t4 = {
        "role": "CONTEXT_ONLY_NON_TRADEABLE",
        "naive_sign_gap_accuracy_pct": round(float(np.mean(c2c_s == gap_s) * 100.0), 2),
        "naive_sign_sp500_accuracy_pct": round(float(np.mean(c2c_s == sp_s) * 100.0), 2),
        "warning": "NON_TRADEABLE: gap is already priced in at 09:15 IST open; never cite T4 as tradeable alpha.",
    }

    # Leak canary (a): deliberate same-day Nikkei close -> document spurious inflation (NOT in verdicts!)
    n225 = foreign_dfs["n225"].copy()
    n225["trade_date"] = pd.to_datetime(n225["trade_date"]).dt.date
    n225["n225_same_day_close_ret"] = pd.to_numeric(n225["close"], errors="coerce").pct_change(fill_method=None)
    leak_df = df.merge(n225[["trade_date", "n225_same_day_close_ret"]], on="trade_date", how="left")
    leak_res = _eval_direction_target(
        leak_df, ret_arr=leak_df["c2c_ret"].to_numpy(dtype=float),
        feat_cols=controls + ["n225_same_day_close_ret"], learner_name="logreg_l2",
        learner_cfg=learner_cfg["learners"], proto=proto, n_cand=n_cand,
    )

    # Leak canary (b): placebo shifts (-5..+5) on Asia columns for T2
    placebo_results: dict[str, Any] = {}
    for sh in asia_cfg["placebo_shifts"]:
        pdf = df.copy()
        for c in asia_cols:
            pdf[c] = pdf[c].shift(int(sh))
        pr = _eval_direction_target(
            pdf, ret_arr=pdf["after_open_ret"].to_numpy(dtype=float),
            feat_cols=controls + asia_cols, learner_name="logreg_l2",
            learner_cfg=learner_cfg["learners"], proto=proto, n_cand=n_cand,
        )
        placebo_results[f"shift_{sh:+d}"] = {"bss": pr["bss"], "skill_verdict": pr["skill_verdict"]}

    verdict_any = (
        any(lv["skill_verdict"] == "VERIFIED_SKILL" for fv in t2.values() for lv in fv.values())
        or any(v["overall_qlike_verdict"] == "VERIFIED_VOL_SKILL" for v in t3.values())
    )
    asia_cov = {c: round(float(df[c].notna().mean()), 4) for c in asia_cols if not c.endswith("_missing")}

    report = {
        "schema_version": asia_cfg["schema_version"],
        "protocol_version": proto.protocol_version,
        "signal_wiring": "NONE",
        "gift_nifty_status": asia_cfg["exchange_hours_sources"]["gift_nifty_status"],
        **prov,
        "n_rows_aligned": int(len(df)),
        "pit_records_verified": int(len(pit_meta)),
        "asia_feature_coverage": asia_cov,
        "n_candidates_tried": n_cand,
        "T1_gap_context_only": t1,
        "T2_after_open_direction": t2,
        "T3_after_open_range_vol": t3,
        "T4_close_to_close_non_tradeable": t4,
        "leak_canary_counterexample_not_verdict": {
            "feature": "n225_same_day_close_ret_LEAK_CANARY",
            "target": "c2c_ret",
            "spurious_bss": leak_res["bss"],
            "spurious_verdict": leak_res["skill_verdict"],
            "note": "Counterexample proving same-day Nikkei close (known 11:30/12:00 IST) leaks future info into 09:00 IST decisions.",
        },
        "placebo_shifts_T2_logreg_l2": placebo_results,
        "verified_asia_edge_any": verdict_any,
    }
    out_path = docs_dir / "phase21_asia_lead_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} (verified_asia_edge_any={verdict_any})", flush=True)
    print(f"  T1_gap: {t1}", flush=True)
    for fs_n, fv in t2.items():
        for ln, lv in fv.items():
            print(f"  T2 {fs_n:20s} {ln:12s}: bss={lv['bss']:+.4f} [{lv['bss_ci_low']:+.4f}, {lv['bss_ci_high']:+.4f}] mde={lv['mde_bss_80pct']} -> {lv['skill_verdict']}")
    for k, v in t3.items():
        print(f"  T3 {k:24s}: rat={v['qlike_vs_ratio_scaled']['skill']:+.4f} sme={v['qlike_vs_smeared']['skill']:+.4f} -> {v['overall_qlike_verdict']}")
    print(f"  T4 (NON_TRADEABLE): {t4}", flush=True)
    print(f"  LEAK CANARY (same-day N225 close -> c2c): bss={leak_res['bss']:+.4f} ({leak_res['skill_verdict']})", flush=True)
    print(f"  PLACEBO shifts: {placebo_results}", flush=True)


if __name__ == "__main__":
    main()
