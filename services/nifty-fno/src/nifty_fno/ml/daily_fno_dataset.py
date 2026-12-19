"""Phase 3: Point-in-time Daily NIFTY 50 + F&O Dataset Builder, Manifest & Walk-Forward Comparison."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
import hashlib
import json
from pathlib import Path
from typing import Any, Optional
import numpy as np
import pandas as pd

from nifty_fno.analytics.chart_patterns import CHART_PATTERN_FEATURE_NAMES, compute_chart_pattern_features
from nifty_fno.calendar_rules import NSEExpiryCalendar
from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.loaders.events_loader import load_dated_macro_events
from nifty_fno.ml.evaluation import (
    EvalProtocol,
    climatology_probs,
    evaluate_oos_predictions,
    expanding_walk_forward_folds,
    load_eval_protocol,
    multiclass_brier_sum,
    verify_temporal_order,
)
from nifty_fno.ml.horizons import HORIZON_CONFIGS, fit_deadband_threshold
from nifty_fno.ml.model_direction import DirectionPredictor
from nifty_fno.models.time_contracts import IST, combine_ist
from nifty_fno.storage.parquet_store import ParquetArchiveStore


DAILY_FNO_SCHEMA_VERSION = "daily-fno-v1"

DAILY_PRICE_FEATURES: tuple[str, ...] = (
    "ret_1",
    "ret_3",
    "ret_5",
    "ema_gap_20",
    "rsi_14_z",
    "atr_pct",
)

DAILY_FNO_ONLY_FEATURES: tuple[str, ...] = (
    "fut_basis_pct",
    "fut_oi_chg_pct",
    "fut_buildup_code",
    "pcr_oi",
    "pcr_volume",
    "max_pain_dist_pct",
    "vix_level",
    "vix_pctile_252d",
    "vix_chg_5d",
    "fii_net_cr",
    "dii_net_cr",
    "fii_idx_fut_ls_ratio",
    "dte_days",
    "is_expiry_day",
    "event_within_48h",
    "sp500_overnight_ret",
    "usdinr_ret_1d",
    "brent_ret_1d",
)

# 24 curated features (<= 25 cap per Phase 3 specification)
DAILY_FNO_FEATURES_V1: tuple[str, ...] = DAILY_PRICE_FEATURES + DAILY_FNO_ONLY_FEATURES


@dataclass(frozen=True)
class DailyDatasetManifest:
    schema_version: str
    date_start: Optional[str]
    date_end: Optional[str]
    row_count: int
    feature_columns: list[str]
    missing_pct_by_col: dict[str, float]
    source_hashes: dict[str, str]
    coverage_notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "date_start": self.date_start,
            "date_end": self.date_end,
            "row_count": self.row_count,
            "feature_columns": self.feature_columns,
            "missing_pct_by_col": self.missing_pct_by_col,
            "source_hashes": self.source_hashes,
            "coverage_notes": self.coverage_notes,
        }


def _sha256_frame(df: Optional[pd.DataFrame]) -> str:
    if df is None or df.empty:
        return "EMPTY"
    payload = df.to_csv(index=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _aggregate_fo_bhavcopy_daily(fo_df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Reduce daily NIFTY F&O bhavcopy rows into futures basis/OI buildup, PCR OI/vol, and max pain."""
    if fo_df is None or fo_df.empty:
        return pd.DataFrame(columns=["trade_date", "fut_close", "fut_oi", "fut_oi_chg", "pcr_oi", "pcr_volume", "max_pain"])
    work = fo_df.copy()
    work["trade_date"] = pd.to_datetime(work["trade_date"]).dt.date
    rows: list[dict[str, Any]] = []
    for td, grp in work.groupby("trade_date", sort=True):
        futs = grp[grp["instrument_type"] == "FUTIDX"].sort_values("expiry_date")
        fut_close = float(futs.iloc[0]["close"]) if not futs.empty else np.nan
        fut_oi = float(futs.iloc[0]["open_interest"]) if not futs.empty else np.nan
        fut_oi_chg = float(futs.iloc[0]["change_in_oi"]) if not futs.empty else np.nan

        opts = grp[grp["instrument_type"] == "OPTIDX"]
        ce = opts[opts["option_type"] == "CE"]
        pe = opts[opts["option_type"] == "PE"]
        ce_oi = float(ce["open_interest"].sum()) if not ce.empty else 0.0
        pe_oi = float(pe["open_interest"].sum()) if not pe.empty else 0.0
        ce_vol = float(ce["contracts_traded"].sum()) if not ce.empty else 0.0
        pe_vol = float(pe["contracts_traded"].sum()) if not pe.empty else 0.0
        pcr_oi = (pe_oi / ce_oi) if ce_oi > 0 else np.nan
        pcr_vol = (pe_vol / ce_vol) if ce_vol > 0 else np.nan

        max_pain = np.nan
        strikes = sorted(set(opts["strike"].dropna().astype(float).tolist())) if not opts.empty else []
        if strikes:
            best_loss = float("inf")
            for cand in strikes:
                loss_ce = float(((cand - ce["strike"].astype(float)).clip(lower=0.0) * ce["open_interest"].astype(float)).sum()) if not ce.empty else 0.0
                loss_pe = float(((pe["strike"].astype(float) - cand).clip(lower=0.0) * pe["open_interest"].astype(float)).sum()) if not pe.empty else 0.0
                if loss_ce + loss_pe < best_loss:
                    best_loss = loss_ce + loss_pe
                    max_pain = cand

        rows.append(
            {
                "trade_date": td,
                "fut_close": fut_close,
                "fut_oi": fut_oi,
                "fut_oi_chg": fut_oi_chg,
                "pcr_oi": pcr_oi,
                "pcr_volume": pcr_vol,
                "max_pain": max_pain,
            }
        )
    return pd.DataFrame(rows)


def build_daily_fno_table(
    *,
    spot_daily_df: pd.DataFrame,
    fo_daily_df: Optional[pd.DataFrame] = None,
    vix_daily_df: Optional[pd.DataFrame] = None,
    fii_dii_df: Optional[pd.DataFrame] = None,
    participant_oi_df: Optional[pd.DataFrame] = None,
    global_cues_df: Optional[pd.DataFrame] = None,
    rules: Optional[DatedRuleResolver] = None,
    calendar: Optional[NSEExpiryCalendar] = None,
    include_pattern_flags: bool = True,
) -> tuple[pd.DataFrame, DailyDatasetManifest]:
    """
    Build a strictly PIT daily table indexed by trade date `D`:
    - Decision time is after day `D` inputs close (next session 08:45 IST for overnight cues).
    - Entry price is `OPEN[D+1]` (never `CLOSE[D]`).
    - Forward target `fwd_ret_{k}d = CLOSE[D+k] / OPEN[D+1] - 1`.
    - No forward-fill beyond 1 trading day; missing entries remain `NaN` with `*_missing` indicators.
    """
    coverage_notes: list[str] = []
    if spot_daily_df.empty:
        empty_m = DailyDatasetManifest(DAILY_FNO_SCHEMA_VERSION, None, None, 0, list(DAILY_FNO_FEATURES_V1), {}, {}, ["EMPTY_SPOT_DAILY"])
        return pd.DataFrame(), empty_m

    work = spot_daily_df.copy()
    if "trade_date" not in work.columns:
        work["trade_date"] = pd.to_datetime(work["event_time"]).dt.tz_convert(IST).dt.date if pd.to_datetime(work["event_time"]).dt.tz is not None else pd.to_datetime(work["event_time"]).dt.date
    else:
        work["trade_date"] = pd.to_datetime(work["trade_date"]).dt.date
    work = work.drop_duplicates(subset=["trade_date"]).sort_values("trade_date").reset_index(drop=True)

    close = work["close"].astype(float)
    open_ = work["open"].astype(float)
    high = work["high"].astype(float)
    low = work["low"].astype(float)

    work["ret_1"] = np.log(np.maximum(close, 1e-6) / np.maximum(close.shift(1), 1e-6)) * 100.0
    work["ret_3"] = np.log(np.maximum(close, 1e-6) / np.maximum(close.shift(3), 1e-6)) * 100.0
    work["ret_5"] = np.log(np.maximum(close, 1e-6) / np.maximum(close.shift(5), 1e-6)) * 100.0
    ema20 = close.ewm(span=20, adjust=False).mean()
    work["ema_gap_20"] = (close - ema20) / np.maximum(ema20, 1e-6) * 100.0

    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    rsi = 100.0 - (100.0 / (1.0 + gain / np.maximum(loss, 1e-9)))
    work["rsi_14_z"] = (rsi - 50.0) / 20.0
    tr = pd.concat([(high - low), (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    work["atr_pct"] = tr.rolling(14, min_periods=5).mean() / np.maximum(close, 1e-6) * 100.0

    # Join F&O daily microstructure (max 1-day carry, otherwise NaN)
    fo_agg = _aggregate_fo_bhavcopy_daily(fo_daily_df)
    if fo_agg.empty:
        coverage_notes.append("fo_daily_df unavailable — futures/options microstructure columns remain NaN")
    work = work.merge(fo_agg, on="trade_date", how="left")
    for col in ("fut_close", "fut_oi", "fut_oi_chg", "pcr_oi", "pcr_volume", "max_pain"):
        work[col] = pd.to_numeric(work[col], errors="coerce").ffill(limit=1)

    work["fut_basis_pct"] = (work["fut_close"] - close) / np.maximum(close, 1e-6) * 100.0
    prev_oi = work["fut_oi"].shift(1)
    work["fut_oi_chg_pct"] = (work["fut_oi_chg"] / np.maximum(prev_oi, 1.0)) * 100.0
    fut_ret = work["fut_close"].pct_change(fill_method=None)
    work["fut_buildup_code"] = np.where(
        work["fut_oi_chg"].notna() & fut_ret.notna(),
        np.sign(fut_ret) * np.sign(work["fut_oi_chg"]),
        np.nan,
    )
    work["max_pain_dist_pct"] = (work["max_pain"] - close) / np.maximum(close, 1e-6) * 100.0

    # Join India VIX
    if vix_daily_df is not None and not vix_daily_df.empty:
        vix_w = vix_daily_df.copy()
        vix_w["trade_date"] = pd.to_datetime(vix_w["trade_date"]).dt.date
        vix_w = vix_w.drop_duplicates(subset=["trade_date"])[["trade_date", "close"]].rename(columns={"close": "vix_level"})
        work = work.merge(vix_w, on="trade_date", how="left")
        work["vix_level"] = pd.to_numeric(work["vix_level"], errors="coerce").ffill(limit=1)
    else:
        work["vix_level"] = np.nan
        coverage_notes.append("vix_daily_df unavailable — VIX features remain NaN")
    work["vix_pctile_252d"] = work["vix_level"].rolling(252, min_periods=20).rank(pct=True)
    work["vix_chg_5d"] = work["vix_level"].pct_change(5, fill_method=None) * 100.0

    # Join FII/DII flows & Participant OI
    if fii_dii_df is not None and not fii_dii_df.empty:
        fd = fii_dii_df.copy()
        fd["trade_date"] = pd.to_datetime(fd["trade_date"]).dt.date
        piv = fd.pivot_table(index="trade_date", columns="category", values="net_value_cr", aggfunc="last").reset_index()
        piv = piv.rename(columns={"FII": "fii_net_cr", "DII": "dii_net_cr"})
        work = work.merge(piv, on="trade_date", how="left")
        for c in ("fii_net_cr", "dii_net_cr"):
            if c not in work.columns:
                work[c] = np.nan
            work[c] = pd.to_numeric(work[c], errors="coerce").ffill(limit=1)
    else:
        work["fii_net_cr"] = np.nan
        work["dii_net_cr"] = np.nan
        coverage_notes.append("fii_dii_df unavailable — institutional cash flows remain NaN")

    if participant_oi_df is not None and not participant_oi_df.empty:
        po = participant_oi_df.copy()
        po["trade_date"] = pd.to_datetime(po["trade_date"]).dt.date
        fii_po = po[po["client_type"] == "FII"].drop_duplicates(subset=["trade_date"]).copy()
        denom = (fii_po["fut_idx_long"].astype(float) + fii_po["fut_idx_short"].astype(float)).replace(0.0, np.nan)
        fii_po["fii_idx_fut_ls_ratio"] = fii_po["fut_idx_long"].astype(float) / denom
        work = work.merge(fii_po[["trade_date", "fii_idx_fut_ls_ratio"]], on="trade_date", how="left")
        work["fii_idx_fut_ls_ratio"] = pd.to_numeric(work["fii_idx_fut_ls_ratio"], errors="coerce").ffill(limit=1)
    else:
        work["fii_idx_fut_ls_ratio"] = np.nan
        coverage_notes.append("participant_oi_df unavailable — FII index-futures ratio remains NaN")

    # Calendar features (known strictly ahead of time)
    dte_list: list[float] = []
    exp_list: list[float] = []
    ev48_list: list[float] = []
    for td in work["trade_date"]:
        if calendar is not None:
            w_exp = calendar.get_weekly_expiry(td)
            dte_list.append(float((w_exp - td).days))
            exp_list.append(1.0 if w_exp == td else 0.0)
        else:
            dte_list.append(np.nan)
            exp_list.append(np.nan)
        if rules is not None:
            dt_ref = combine_ist(td, "08:45:00")
            ev_rows = load_dated_macro_events(rules, decision_time=dt_ref)
            within = any(0.0 <= (e.event_time - dt_ref).total_seconds() <= 48 * 3600 for e in ev_rows)
            ev48_list.append(1.0 if within else 0.0)
        else:
            ev48_list.append(0.0)
    work["dte_days"] = dte_list
    work["is_expiry_day"] = exp_list
    work["event_within_48h"] = ev48_list

    # Global cues (strictly pre-08:45 IST known_at on D+1)
    for col in ("sp500_overnight_ret", "usdinr_ret_1d", "brent_ret_1d"):
        work[col] = np.nan
    if global_cues_df is not None and not global_cues_df.empty:
        gc = global_cues_df.copy()
        gc["event_date"] = pd.to_datetime(gc["event_time"]).dt.tz_convert(IST).dt.date if pd.to_datetime(gc["event_time"]).dt.tz is not None else pd.to_datetime(gc["event_time"]).dt.date
        sym_map = {"^GSPC": "sp500_overnight_ret", "USDINR=X": "usdinr_ret_1d", "INR=X": "usdinr_ret_1d", "BZ=F": "brent_ret_1d"}
        for sym, target_col in sym_map.items():
            sub = gc[gc["symbol"] == sym].sort_values("event_date").drop_duplicates(subset=["event_date"])
            if sub.empty:
                continue
            sub_ret = sub[["event_date", "close"]].copy()
            sub_ret[target_col] = pd.to_numeric(sub_ret["close"], errors="coerce").pct_change() * 100.0
            merged = work[["trade_date"]].merge(sub_ret[["event_date", target_col]], left_on="trade_date", right_on="event_date", how="left")
            vals = pd.to_numeric(merged[target_col], errors="coerce").ffill(limit=1)
            work[target_col] = np.where(work[target_col].isna(), vals, work[target_col])
    else:
        coverage_notes.append("global_cues_df unavailable — overnight S&P/USDINR/Brent remain NaN")

    # Optional 22 causal chart pattern flags (for ablation comparison only)
    if include_pattern_flags:
        pat_in = pd.DataFrame(
            {
                "event_time": [combine_ist(td, "15:30:00") for td in work["trade_date"]],
                "known_at": [combine_ist(td, "15:30:00") for td in work["trade_date"]],
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
            }
        )
        pat_df = compute_chart_pattern_features(pat_in)
        for col in CHART_PATTERN_FEATURE_NAMES:
            work[col] = pat_df[col].to_numpy(dtype=float)

    # Missingness indicators for every F&O/price feature (no silent zero imputation!)
    for col in DAILY_FNO_FEATURES_V1:
        work[f"{col}_missing"] = work[col].isna().astype(float)

    # Strict next-open entry (`OPEN[D+1]`) & forward return labels (`CLOSE[D+k] / OPEN[D+1] - 1`)
    work["decision_time"] = [combine_ist(td + timedelta(days=1), "08:45:00") for td in work["trade_date"]]
    work["entry_open_next"] = open_.shift(-1)
    for h_name, k in (("1d", 1), ("3d", 3), ("7d", 5)):
        fut_c = close.shift(-k)
        work[f"fwd_ret_{h_name}"] = (fut_c / work["entry_open_next"].replace(0.0, np.nan)) - 1.0

    missing_pct = {c: round(float(work[c].isna().mean() * 100.0), 2) for c in DAILY_FNO_FEATURES_V1}
    manifest = DailyDatasetManifest(
        schema_version=DAILY_FNO_SCHEMA_VERSION,
        date_start=str(work["trade_date"].iloc[0]),
        date_end=str(work["trade_date"].iloc[-1]),
        row_count=int(len(work)),
        feature_columns=list(DAILY_FNO_FEATURES_V1),
        missing_pct_by_col=missing_pct,
        source_hashes={
            "spot_daily": _sha256_frame(spot_daily_df),
            "fo_daily": _sha256_frame(fo_daily_df),
            "vix_daily": _sha256_frame(vix_daily_df),
            "fii_dii": _sha256_frame(fii_dii_df),
            "participant_oi": _sha256_frame(participant_oi_df),
            "global_cues": _sha256_frame(global_cues_df),
        },
        coverage_notes=coverage_notes,
    )
    return work, manifest


def save_daily_fno_dataset(
    df: pd.DataFrame,
    manifest: DailyDatasetManifest,
    store: ParquetArchiveStore,
    *,
    dataset_name: str = "daily_fno_v1",
) -> Path:
    if not df.empty:
        part_date = df["trade_date"].iloc[-1]
        out_df = df.copy()
        out_df["event_time"] = [combine_ist(td, "15:30:00") for td in out_df["trade_date"]]
        out_df["known_at"] = out_df["decision_time"]
        store.write_partition(dataset_name, part_date, out_df.to_dict(orient="records"))
    manifest_path = store.base_dir / dataset_name / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest.to_dict(), indent=2) + "\n", encoding="utf-8")
    return manifest_path


def compare_daily_feature_sets(
    daily_df: pd.DataFrame,
    *,
    horizons: tuple[str, ...] = ("1d", "3d", "7d"),
    protocol: Optional[EvalProtocol] = None,
) -> dict[str, Any]:
    """
    Compare 3 daily feature sets strictly on walk-forward folds (never holdout):
      1. price_only
      2. price_plus_fno (curated 24 F&O + price features, no patterns)
      3. price_plus_fno_plus_patterns (24 features + 22 chart-pattern flags)
    """
    proto = protocol or load_eval_protocol()
    pattern_cols = [c for c in CHART_PATTERN_FEATURE_NAMES if c in daily_df.columns]
    nse_cols = ("fut_basis_pct", "fut_oi_chg_pct", "fut_buildup_code", "pcr_oi", "pcr_volume", "max_pain_dist_pct", "fii_net_cr", "dii_net_cr", "fii_idx_fut_ls_ratio")
    has_real_fno = any(c in daily_df.columns and daily_df[c].notna().mean() >= 0.90 for c in nse_cols)
    mid_name = "price_plus_fno" if has_real_fno else "price_plus_context"
    pat_name = "price_plus_fno_plus_patterns" if has_real_fno else "price_plus_context_plus_patterns"
    feature_sets: dict[str, list[str]] = {
        "price_only": list(DAILY_PRICE_FEATURES),
        mid_name: list(DAILY_FNO_FEATURES_V1),
        pat_name: list(DAILY_FNO_FEATURES_V1) + pattern_cols,
    }
    report: dict[str, Any] = {
        "schema_version": DAILY_FNO_SCHEMA_VERSION,
        "protocol_version": proto.protocol_version,
        "ts_parity_mode": "python_only_return_unavailable_on_ts",
        "horizons": {},
    }

    for h in horizons:
        spec = HORIZON_CONFIGS[h]
        target_col = f"fwd_ret_{h}"
        if target_col not in daily_df.columns:
            continue
        sub = daily_df.dropna(subset=[target_col]).reset_index(drop=True)
        if len(sub) < 60:
            report["horizons"][h] = {"status": "INSUFFICIENT_SAMPLES", "rows": int(len(sub))}
            continue

        h_out: dict[str, Any] = {}
        purge = max(spec.purge_bars, spec.bars_ahead + proto.min_purge_offset)
        folds, _ = expanding_walk_forward_folds(
            len(sub),
            bars_ahead=spec.bars_ahead,
            n_folds=proto.min_folds,
            purge_gap=purge,
            embargo=max(spec.embargo_bars, proto.min_embargo_bars),
            val_frac_of_dev_fold=proto.val_frac_of_dev_fold,
            holdout_frac=proto.holdout_frac,
            min_train_rows=20,
            min_val_rows=10,
            min_test_rows=8,
        )

        for set_name, fcols in feature_sets.items():
            # Keep only columns with at least some non-NaN observations
            usable = [c for c in fcols if c in sub.columns and sub[c].notna().sum() >= 10]
            if not usable:
                h_out[set_name] = {"status": "NO_USABLE_FEATURES"}
                continue
            oof_y, oof_p, oof_c, f_bss = [], [], [], []
            for fold in folds:
                tr = sub.iloc[fold.train_idx].copy()
                va = sub.iloc[fold.val_idx].copy()
                te = sub.iloc[fold.test_idx].copy()
                verify_temporal_order(tr["decision_time"], va["decision_time"], te["decision_time"])
                thresh = fit_deadband_threshold(tr[target_col].to_numpy(), quantile=proto.train_abs_return_quantile, min_floor=proto.min_floor_return)
                for part in (tr, va, te):
                    r_arr = part[target_col].to_numpy(dtype=float)
                    part["target_return"] = r_arr
                    part["target_range_pct"] = np.abs(r_arr)
                    part["target_direction"] = np.where(r_arr > thresh, 1, np.where(r_arr < -thresh, -1, 0))
                mdl = DirectionPredictor(horizon=h, model_kind="lightgbm", feature_cols=usable)
                mdl.fit(tr)
                probs = mdl.predict_proba_ordered(te)
                y_te = te["target_direction"].astype(int).to_numpy()
                c_te = climatology_probs(tr["target_direction"].astype(int).to_numpy(), len(te))
                f_bss.append(1.0 - multiclass_brier_sum(y_te, probs) / max(multiclass_brier_sum(y_te, c_te), 1e-12))
                oof_y.append(y_te)
                oof_p.append(probs)
                oof_c.append(c_te)
            oos = evaluate_oos_predictions(
                y_true_dir=np.concatenate(oof_y),
                probs_model=np.vstack(oof_p),
                probs_climatology=np.vstack(oof_c),
                bars_ahead=spec.bars_ahead,
                fold_bss_values=f_bss,
                protocol=proto,
                n_horizons_evaluated=len(horizons),
                n_candidates_tried=len(horizons) * len(feature_sets),
            )
            h_out[set_name] = {
                "usable_features": len(usable),
                "n_oos": oos["n_oos"],
                "bss": oos["bss"],
                "bss_ci_low": oos["bss_ci_low"],
                "bss_ci_high": oos["bss_ci_high"],
                "skill_verdict": oos["skill_verdict"],
                "non_flat_accuracy": oos["non_flat"]["accuracy"],
            }
        best_set = max(
            ((k, v) for k, v in h_out.items() if "bss" in v),
            key=lambda kv: kv[1]["bss"],
            default=(None, None),
        )
        report["horizons"][h] = {
            "python_only": True,
            "comparisons": h_out,
            "selected_on_walk_forward": best_set[0],
        }
    return report
