"""Dedicated 15m-60m Short-Term Intraday NIFTY 50 Training, Calibration & JSON Artifact Exporter."""

from __future__ import annotations

from datetime import datetime, timedelta
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Literal, Optional
import urllib.request

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from nifty_fno.analytics.chart_patterns import CHART_PATTERN_FEATURE_NAMES, compute_chart_pattern_features
from nifty_fno.ml.evaluation import (
    EvalProtocol,
    check_feature_leakage_canary,
    climatology_probs,
    compute_artifact_checksum,
    evaluate_oos_predictions,
    evaluate_promotion_decision,
    expanding_walk_forward_folds,
    load_eval_protocol,
    multiclass_brier_sum,
    verify_temporal_order,
)
from nifty_fno.ml.horizons import compute_session_aware_forward_labels, fit_deadband_threshold
from nifty_fno.ml.model_direction import BaselineRepeatYesterday, NoTradeBaseline
from nifty_fno.ml.model_ensemble import CalibrationMetrics, compute_calibration_metrics
from nifty_fno.models.time_contracts import IST, ensure_ist

ShortTermHorizon = Literal["15m", "30m", "60m"]

SHORT_TERM_HORIZONS: tuple[ShortTermHorizon, ...] = ("15m", "30m", "60m")

SHORT_TERM_FEATURES: tuple[str, ...] = (
    "ret_1",
    "ret_3",
    "ret_6",
    "ema_gap_9",
    "ema_gap_20",
    "vwap_gap",
    "rsi_14_z",
    "macd_hist_pct",
    "atr_pct",
    "bb_pos",
    "gk_vol",
    "body_ratio",
    "sin_tod",
    "cos_tod",
    *CHART_PATTERN_FEATURE_NAMES,
)

SHORT_TERM_SCHEMA_HASH = hashlib.sha256(
    json.dumps(list(SHORT_TERM_FEATURES)).encode("utf-8")
).hexdigest()[:16]

SHORT_TERM_SPECS: dict[ShortTermHorizon, dict[str, Any]] = {
    "15m": {"bar_interval": "15m", "bars_ahead": 1, "annual_periods": 252 * 25, "holding_label": "15 minutes"},
    "30m": {"bar_interval": "15m", "bars_ahead": 2, "annual_periods": 252 * 12.5, "holding_label": "30 minutes"},
    "60m": {"bar_interval": "60m", "bars_ahead": 1, "annual_periods": 252 * 6.25, "holding_label": "60 minutes"},
}


def fetch_yahoo_nifty_intraday(interval: Literal["15m", "60m"], range_str: Optional[str] = None) -> pd.DataFrame:
    """Fetch real ^NSEI historical intraday OHLCV bars from Yahoo Finance v8 chart API."""
    rg = range_str or ("60d" if interval == "15m" else "730d")
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/%5ENSEI?interval={interval}&range={rg}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    res = payload["chart"]["result"][0]
    ts_list = res.get("timestamp") or []
    quote = (res.get("indicators") or {}).get("quote", [{}])[0]
    bar_mins = 15 if interval == "15m" else 60
    rows: list[dict[str, Any]] = []
    for idx, ts in enumerate(ts_list):
        c = quote.get("close", [None])[idx]
        o = quote.get("open", [None])[idx]
        h = quote.get("high", [None])[idx]
        l = quote.get("low", [None])[idx]
        v = quote.get("volume", [0])[idx]
        if c is None or not math.isfinite(float(c)) or float(c) <= 0:
            continue
        cf = float(c)
        ev_ist = ensure_ist(datetime.fromtimestamp(int(ts), tz=IST))
        rows.append(
            {
                "event_time": ev_ist,
                "known_at": ev_ist + timedelta(minutes=bar_mins),
                "open": float(o) if o is not None and float(o) > 0 else cf,
                "high": float(h) if h is not None and float(h) > 0 else cf,
                "low": float(l) if l is not None and float(l) > 0 else cf,
                "close": cf,
                "volume": float(v) if v is not None and math.isfinite(float(v)) else 0.0,
            }
        )
    df = pd.DataFrame(rows).drop_duplicates(subset=["event_time"]).sort_values("event_time").reset_index(drop=True)
    return df


def compute_intraday_short_term_features(df: pd.DataFrame, *, annual_periods: float) -> pd.DataFrame:
    """
    Compute the 14 canonical causal intraday features identically in Python and TypeScript.
    No future bar data is accessed at any index `t`.
    """
    work = df.sort_values("event_time").reset_index(drop=True).copy()
    close = work["close"].astype(float)
    high = work["high"].astype(float)
    low = work["low"].astype(float)
    open_ = work["open"].astype(float)
    vol = work["volume"].astype(float).fillna(0.0)

    ev_ist = pd.to_datetime(work["event_time"]).dt.tz_convert(IST)
    session_dates = ev_ist.dt.date

    # Log returns (%)
    work["ret_1"] = np.log(np.maximum(close, 1e-6) / np.maximum(close.shift(1), 1e-6)) * 100.0
    work["ret_3"] = np.log(np.maximum(close, 1e-6) / np.maximum(close.shift(3), 1e-6)) * 100.0
    work["ret_6"] = np.log(np.maximum(close, 1e-6) / np.maximum(close.shift(6), 1e-6)) * 100.0

    # EMA 9 / 20 distances (%)
    ema9 = close.ewm(span=9, adjust=False).mean()
    ema20 = close.ewm(span=20, adjust=False).mean()
    work["ema_gap_9"] = ((close - ema9) / np.maximum(ema9, 1e-6)) * 100.0
    work["ema_gap_20"] = ((close - ema20) / np.maximum(ema20, 1e-6)) * 100.0

    # Session VWAP distance (%, with equal-weight typical price fallback when index volume is 0)
    typ = (high + low + close) / 3.0
    cum_vol = vol.groupby(session_dates).cumsum()
    cum_tp_vol = (typ * vol).groupby(session_dates).cumsum()
    cum_typ = typ.groupby(session_dates).cumsum()
    cum_cnt = work.groupby(session_dates).cumcount() + 1
    vwap = np.where(cum_vol > 0.0, cum_tp_vol / np.maximum(cum_vol, 1e-9), cum_typ / cum_cnt)
    work["vwap_gap"] = ((close - vwap) / np.maximum(vwap, 1e-6)) * 100.0

    # Wilder RSI(14) z-score matching TS recurrence
    delta = close.diff().fillna(0.0).to_numpy()
    rsi_arr = np.full(len(close), 50.0, dtype=float)
    if len(close) > 15:
        gains = np.where(delta[1:15] >= 0.0, delta[1:15], 0.0)
        losses = np.where(delta[1:15] < 0.0, -delta[1:15], 0.0)
        avg_g = float(np.mean(gains))
        avg_l = float(np.mean(losses))
        rsi_arr[14] = 100.0 if avg_l == 0.0 else 100.0 - 100.0 / (1.0 + avg_g / avg_l)
        for i in range(15, len(close)):
            d = delta[i]
            avg_g = (avg_g * 13.0 + (d if d > 0.0 else 0.0)) / 14.0
            avg_l = (avg_l * 13.0 + (-d if d < 0.0 else 0.0)) / 14.0
            rsi_arr[i] = 100.0 if avg_l == 0.0 else 100.0 - 100.0 / (1.0 + avg_g / avg_l)
    work["rsi_14_z"] = (rsi_arr - 50.0) / 20.0

    # Normalized MACD histogram (%)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    macd_sig = macd_line.ewm(span=9, adjust=False).mean()
    work["macd_hist_pct"] = ((macd_line - macd_sig) / np.maximum(close, 1e-6)) * 100.0

    # ATR14 (%)
    prev_c = close.shift(1).fillna(close.iloc[0])
    tr = np.maximum(high - low, np.maximum((high - prev_c).abs(), (low - prev_c).abs()))
    atr14 = tr.rolling(14, min_periods=1).mean()
    work["atr_pct"] = (atr14 / np.maximum(close, 1e-6)) * 100.0

    # Bollinger Band normalized position [-3, 3]
    sma20 = close.rolling(20, min_periods=2).mean()
    std20 = close.rolling(20, min_periods=2).std(ddof=0).fillna(1e-6)
    work["bb_pos"] = np.clip((close - sma20) / (2.0 * np.maximum(std20, 1e-6)), -3.0, 3.0)

    # Garman-Klass annualized volatility (%)
    hl = np.log(np.maximum(high, 1e-6) / np.maximum(low, 1e-6))
    co = np.log(np.maximum(close, 1e-6) / np.maximum(open_, 1e-6))
    gk_bar = np.maximum(0.0, 0.5 * hl * hl - (2.0 * math.log(2.0) - 1.0) * co * co)
    gk_ann = np.sqrt(np.maximum(gk_bar.rolling(20, min_periods=5).mean() * annual_periods, 1e-8))
    work["gk_vol"] = gk_ann * 100.0

    # Candle signed body conviction [-1, 1]
    work["body_ratio"] = np.clip((close - open_) / np.maximum(high - low, 1e-6), -1.0, 1.0)

    # Cyclic IST session clock (09:15 = 0 to 15:30 = 375 mins)
    mins_from_open = np.clip((ev_ist.dt.hour * 60 + ev_ist.dt.minute) - (9 * 60 + 15), 0, 375).to_numpy(dtype=float)
    angle = 2.0 * math.pi * (mins_from_open / 375.0)
    work["sin_tod"] = np.sin(angle)
    work["cos_tod"] = np.cos(angle)

    pat_df = compute_chart_pattern_features(work)
    for col in CHART_PATTERN_FEATURE_NAMES:
        work[col] = pat_df[col]

    return work


def _compact_lgbm_tree(node: dict[str, Any]) -> dict[str, Any]:
    """Strip unused metadata from LightGBM dump_model node for compact portable JSON."""
    if "split_index" in node:
        return {
            "f": int(node["split_feature"]),
            "t": float(node["threshold"]),
            "op": node.get("decision_type", "<="),
            "dl": bool(node.get("default_left", True)),
            "l": _compact_lgbm_tree(node["left_child"]),
            "r": _compact_lgbm_tree(node["right_child"]),
        }
    return {"v": float(node["leaf_value"])}


def _eval_compact_tree(node: dict[str, Any], row: np.ndarray) -> float:
    cur = node
    while "f" in cur:
        val = float(row[cur["f"]])
        if not math.isfinite(val):
            go_left = cur["dl"]
        elif cur["op"] == "<=":
            go_left = val <= cur["t"]
        else:
            go_left = val < cur["t"]
        cur = cur["l"] if go_left else cur["r"]
    return float(cur["v"])


def _eval_compact_trees_multiclass(trees: list[dict[str, Any]], X: np.ndarray, n_classes: int = 3) -> np.ndarray:
    probs = np.zeros((len(X), n_classes), dtype=float)
    for idx in range(len(X)):
        row = X[idx]
        raw = np.zeros(n_classes, dtype=float)
        for t_i, root in enumerate(trees):
            raw[t_i % n_classes] += _eval_compact_tree(root, row)
        raw -= np.max(raw)
        exp_r = np.exp(raw)
        probs[idx] = exp_r / np.maximum(np.sum(exp_r), 1e-12)
    return probs


def _eval_compact_trees_reg(trees: list[dict[str, Any]], X: np.ndarray) -> np.ndarray:
    out = np.zeros(len(X), dtype=float)
    for idx in range(len(X)):
        row = X[idx]
        out[idx] = sum(_eval_compact_tree(root, row) for root in trees)
    return out


def _eval_logreg_dict(lr_dict: dict[str, Any], X: np.ndarray) -> np.ndarray:
    coef = np.asarray(lr_dict["coef"], dtype=float)
    intercept = np.asarray(lr_dict["intercept"], dtype=float)
    logits = X @ coef.T + intercept
    logits -= np.max(logits, axis=1, keepdims=True)
    exp_l = np.exp(logits)
    return exp_l / np.maximum(np.sum(exp_l, axis=1, keepdims=True), 1e-12)


def _apply_isotonic_knots(knots_per_class: list[list[list[float]]], raw_probs: np.ndarray) -> np.ndarray:
    out = np.zeros_like(raw_probs)
    for c in range(3):
        knots = knots_per_class[c]
        xs = np.array([pt[0] for pt in knots], dtype=float)
        ys = np.array([pt[1] for pt in knots], dtype=float)
        out[:, c] = np.interp(raw_probs[:, c], xs, ys)
    row_sum = np.maximum(np.sum(out, axis=1, keepdims=True), 1e-9)
    return np.clip(out / row_sum, 1e-4, 1.0 - 1e-4)


def predict_from_horizon_artifact(artifact: dict[str, Any], feature_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run exact exported LogReg + LightGBM + Meta-Stacking + Isotonic inference identically to TS."""
    mean_v = np.asarray(artifact["scaler_mean"], dtype=float)
    std_v = np.asarray(artifact["scaler_std"], dtype=float)
    X_std = np.clip((feature_matrix - mean_v) / np.maximum(std_v, 1e-8), -5.0, 5.0)

    p_lr = _eval_logreg_dict(artifact["logreg"], X_std)
    p_lgb = _eval_compact_trees_multiclass(artifact["lgbm_trees"], X_std, n_classes=3)
    meta_X = np.hstack([p_lr, p_lgb])
    stacked = _eval_logreg_dict(artifact["meta_logreg"], meta_X)
    calibrated = _apply_isotonic_knots(artifact["isotonic_knots"], stacked)

    pred_ret = _eval_compact_trees_reg(artifact["ret_trees"], X_std)
    pred_rng = np.maximum(0.0005, _eval_compact_trees_reg(artifact["rng_trees"], X_std))
    return calibrated, pred_ret, pred_rng


def _metrics_dict(m: CalibrationMetrics) -> dict[str, Any]:
    return {
        "sample_count": int(m.sample_count),
        "directional_accuracy": float(m.directional_accuracy),
        "brier_score": float(m.brier_score),
        "log_loss": float(m.log_loss_val),
        "ece": float(m.ece),
        "suspected_leakage": bool(m.suspected_leakage),
        "calibration_degraded": bool(m.calibration_degraded),
    }


def _fit_short_term_models(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    *,
    flat_thresh: float,
    purge: int,
    feature_cols: tuple[str, ...],
) -> tuple[StandardScaler, LogisticRegression, lgb.LGBMClassifier, LogisticRegression, list[list[list[float]]], lgb.LGBMRegressor, lgb.LGBMRegressor, np.ndarray]:
    """Fit base models on train_df and strictly chronological stacking + isotonic calibrators on val_df."""
    def _encode_cls(s: pd.Series) -> np.ndarray:
        vals = s.to_numpy(dtype=float)
        return np.where(vals > flat_thresh, 2, np.where(vals < -flat_thresh, 0, 1)).astype(int)

    y_train_cls = _encode_cls(train_df["fwd_ret"])
    y_val_cls = _encode_cls(val_df["fwd_ret"])

    scaler = StandardScaler()
    X_train = np.clip(scaler.fit_transform(train_df[list(feature_cols)].to_numpy(dtype=float)), -5.0, 5.0)
    X_val = np.clip(scaler.transform(val_df[list(feature_cols)].to_numpy(dtype=float)), -5.0, 5.0)

    min_leaf = max(14, len(train_df) // 40)
    lr_clf = LogisticRegression(C=0.25, max_iter=600, random_state=42).fit(X_train, y_train_cls)
    lgb_clf = lgb.LGBMClassifier(
        n_estimators=28,
        max_depth=3,
        num_leaves=6,
        learning_rate=0.05,
        min_child_samples=min_leaf,
        subsample=0.85,
        colsample_bytree=0.75,
        reg_lambda=3.5,
        random_state=42,
        verbose=-1,
    ).fit(X_train, y_train_cls)

    p_lr_val = lr_clf.predict_proba(X_val)
    p_lgb_val = lgb_clf.predict_proba(X_val)
    val_meta_X = np.hstack([p_lr_val, p_lgb_val])
    val_stacked_oof = 0.5 * p_lr_val + 0.5 * p_lgb_val

    # Strictly chronological internal OOF blocks inside val_df (never peek at future val rows)
    n_val = len(val_df)
    if n_val >= max(24, purge * 3 + 12):
        bounds = np.linspace(0, n_val, 4, dtype=int)
        for b_idx in (1, 2):
            s, e = int(bounds[b_idx]), int(bounds[b_idx + 1])
            tr_end = max(0, s - purge)
            if tr_end >= 12 and len(np.unique(y_val_cls[:tr_end])) == 3:
                fold_meta = LogisticRegression(C=0.4, max_iter=300, random_state=42).fit(
                    val_meta_X[:tr_end], y_val_cls[:tr_end]
                )
                val_stacked_oof[s:e] = fold_meta.predict_proba(val_meta_X[s:e])

    meta_clf = LogisticRegression(C=0.4, max_iter=300, random_state=42)
    if len(np.unique(y_val_cls)) >= 2:
        meta_clf.fit(val_meta_X, y_val_cls)
    else:
        meta_clf.coef_ = np.zeros((3, val_meta_X.shape[1]), dtype=float)
        meta_clf.intercept_ = np.zeros(3, dtype=float)

    # Fit per-class isotonic calibrators strictly on chronological OOF validation probabilities
    isotonic_knots: list[list[list[float]]] = []
    for c in range(3):
        y_bin = (y_val_cls == c).astype(float)
        if len(y_bin) >= 2 and len(np.unique(y_bin)) >= 2:
            iso = IsotonicRegression(y_min=0.04, y_max=0.92, out_of_bounds="clip").fit(
                val_stacked_oof[:, c], y_bin
            )
            xs = np.asarray(iso.X_thresholds_, dtype=float)
            ys = np.asarray(iso.y_thresholds_, dtype=float)
        else:
            xs = np.array([0.05, 0.95])
            ys = np.array([float(y_bin.mean()), float(y_bin.mean())])
        if len(xs) < 2:
            xs = np.array([0.05, 0.95])
            ys = np.array([0.05, 0.95])
        isotonic_knots.append([[round(float(x), 6), round(float(y), 6)] for x, y in zip(xs, ys)])

    ret_reg = lgb.LGBMRegressor(
        n_estimators=20, max_depth=3, num_leaves=7, learning_rate=0.05, min_child_samples=min_leaf, reg_lambda=2.0, random_state=42, verbose=-1
    ).fit(X_train, train_df["fwd_ret"].to_numpy(dtype=float))
    rng_reg = lgb.LGBMRegressor(
        n_estimators=20, max_depth=3, num_leaves=7, learning_rate=0.05, min_child_samples=min_leaf, reg_lambda=2.0, random_state=42, verbose=-1
    ).fit(X_train, train_df["fwd_rng"].to_numpy(dtype=float))

    return scaler, lr_clf, lgb_clf, meta_clf, isotonic_knots, ret_reg, rng_reg, val_stacked_oof


def _pack_artifact_weights(
    *,
    horizon: ShortTermHorizon,
    version: str,
    spec: dict[str, Any],
    bars_ahead: int,
    ann_periods: float,
    flat_thresh: float,
    feature_cols: tuple[str, ...],
    scaler: StandardScaler,
    lr_clf: LogisticRegression,
    lgb_clf: lgb.LGBMClassifier,
    meta_clf: LogisticRegression,
    isotonic_knots: list[list[list[float]]],
    ret_reg: lgb.LGBMRegressor,
    rng_reg: lgb.LGBMRegressor,
) -> dict[str, Any]:
    lgb_dump = lgb_clf.booster_.dump_model()
    ret_dump = ret_reg.booster_.dump_model()
    rng_dump = rng_reg.booster_.dump_model()

    raw_imp = lgb_clf.feature_importances_.astype(float) + np.sum(np.abs(lr_clf.coef_), axis=0) * 8.0
    imp_sum = float(np.sum(raw_imp)) or 1.0
    feat_importances = {
        name: round(float(val / imp_sum), 4) for name, val in zip(feature_cols, raw_imp)
    }

    # Ensure meta_logreg always exports 3 rows aligned to [DOWN, SIDEWAYS, UP]
    meta_coef = np.zeros((3, 6), dtype=float)
    meta_int = np.zeros(3, dtype=float)
    if hasattr(meta_clf, "classes_"):
        for r_i, cls_id in enumerate(meta_clf.classes_):
            meta_coef[int(cls_id)] = meta_clf.coef_[r_i]
            meta_int[int(cls_id)] = meta_clf.intercept_[r_i]
    else:
        meta_coef = meta_clf.coef_
        meta_int = meta_clf.intercept_

    return {
        "horizon": horizon,
        "model_version": version,
        "holding_label": spec["holding_label"],
        "bar_interval": spec["bar_interval"],
        "bars_ahead": bars_ahead,
        "annual_periods": ann_periods,
        "flat_threshold_return": round(flat_thresh, 6),
        "feature_schema_version": "short-term-v1",
        "feature_names": list(feature_cols),
        "feature_schema_hash": SHORT_TERM_SCHEMA_HASH,
        "scaler_mean": [round(float(x), 8) for x in scaler.mean_],
        "scaler_std": [round(float(x), 8) for x in scaler.scale_],
        "logreg": {
            "coef": [[round(float(v), 8) for v in row] for row in lr_clf.coef_],
            "intercept": [round(float(v), 8) for v in lr_clf.intercept_],
        },
        "lgbm_trees": [_compact_lgbm_tree(t["tree_structure"]) for t in lgb_dump["tree_info"]],
        "meta_logreg": {
            "coef": [[round(float(v), 8) for v in row] for row in meta_coef],
            "intercept": [round(float(v), 8) for v in meta_int],
        },
        "isotonic_knots": isotonic_knots,
        "ret_trees": [_compact_lgbm_tree(t["tree_structure"]) for t in ret_dump["tree_info"]],
        "rng_trees": [_compact_lgbm_tree(t["tree_structure"]) for t in rng_dump["tree_info"]],
        "feature_importances": feat_importances,
    }


def train_short_term_horizon(
    df: pd.DataFrame,
    *,
    horizon: ShortTermHorizon,
    mlflow_tracking_uri: Optional[str] = None,
    leakage_accuracy_limit: float = 0.60,
    protocol: Optional[EvalProtocol] = None,
    n_horizons_evaluated: int = 3,
    n_candidates_tried: Optional[int] = None,
    data_manifest_hash: Optional[str] = None,
) -> dict[str, Any]:
    """
    Chronologically evaluate via expanding-window purged walk-forward (>=5 folds),
    compare against train-fold climatology with paired moving-block bootstrap BSS CI,
    evaluate quarantined holdout once, then refit deployment weights on all labeled
    bars up to the latest bar while keeping stored `metrics` strictly pre-refit OOS.
    """
    if n_candidates_tried is None or int(n_candidates_tried) < 1:
        raise ValueError(
            "n_candidates_tried (>= 1) is required; load cumulative lineage count from docs/candidate_registry.json."
        )
    proto = protocol or load_eval_protocol()
    spec = SHORT_TERM_SPECS[horizon]
    k = int(spec["bars_ahead"])
    ann_periods = float(spec["annual_periods"])
    # Compute empirical median bars per IST session for adaptive block length (R4)
    ev_ist_s = pd.to_datetime(df["event_time"])
    if ev_ist_s.dt.tz is None:
        ev_ist_s = ev_ist_s.dt.tz_localize(IST)
    else:
        ev_ist_s = ev_ist_s.dt.tz_convert(IST)
    sess_counts = ev_ist_s.dt.date.value_counts()
    med_bars_sess = int(max(1, round(float(sess_counts.median())))) if not sess_counts.empty else 1

    feat_df = compute_intraday_short_term_features(df, annual_periods=ann_periods)
    # Strict session-aware forward labels (drops end-of-day bars crossing 15:30 -> 09:15 IST)
    sess_lbl = compute_session_aware_forward_labels(feat_df, bars_ahead=k, is_intraday=True)
    feat_df["fwd_ret"] = sess_lbl["target_return"].to_numpy(dtype=float)
    feat_df["fwd_rng"] = sess_lbl["target_range_pct"].to_numpy(dtype=float)
    feat_df["target_start_time"] = sess_lbl["target_start_time"]
    feat_df["target_end_time"] = sess_lbl["target_end_time"]
    labeled = feat_df.iloc[26:].dropna(subset=["fwd_ret", "fwd_rng", *SHORT_TERM_FEATURES]).reset_index(drop=True)
    n = len(labeled)
    if n < 120:
        raise ValueError(f"Need at least 120 labeled bars for {horizon}, got {n}")

    purge = max(k + proto.min_purge_offset, k + 2)
    embargo = max(proto.min_embargo_bars, 1)
    folds, holdout_idx = expanding_walk_forward_folds(
        n,
        bars_ahead=k,
        n_folds=proto.min_folds,
        purge_gap=purge,
        embargo=embargo,
        val_frac_of_dev_fold=proto.val_frac_of_dev_fold,
        holdout_frac=proto.holdout_frac,
        min_train_rows=30,
        min_val_rows=18,
        min_test_rows=12,
    )
    dev_end = int(holdout_idx[0]) if len(holdout_idx) > 0 else n
    dev_df = labeled.iloc[:dev_end].copy()
    hold_df = labeled.iloc[holdout_idx].copy()

    # Leakage canary on development matrix only
    canary = check_feature_leakage_canary(
        dev_df[list(SHORT_TERM_FEATURES)].to_numpy(dtype=float),
        dev_df["fwd_ret"].to_numpy(dtype=float),
        list(SHORT_TERM_FEATURES),
        corr_threshold=proto.canary_corr_threshold,
        single_feature_bss_threshold=proto.canary_single_feature_bss_threshold,
    )

    oof_y_parts: list[np.ndarray] = []
    oof_p_parts: list[np.ndarray] = []
    oof_c_parts: list[np.ndarray] = []
    oof_ret1_parts: list[np.ndarray] = []
    fold_metrics: list[dict[str, Any]] = []
    fold_bss_values: list[float] = []
    last_val_y_dir = np.array([], dtype=int)
    last_val_probs = np.zeros((0, 3), dtype=float)
    last_benchmarks: dict[str, Any] = {}

    for fold in folds:
        tr_df = labeled.iloc[fold.train_idx].copy()
        va_df = labeled.iloc[fold.val_idx].copy()
        te_df = labeled.iloc[fold.test_idx].copy()
        verify_temporal_order(tr_df["event_time"], va_df["event_time"], te_df["event_time"])

        # Fit deadband quantile strictly on this fold's training slice via shared helper
        f_thresh = fit_deadband_threshold(tr_df["fwd_ret"].to_numpy(), quantile=proto.train_abs_return_quantile, min_floor=proto.min_floor_return)
        scaler, lr_c, lgb_c, meta_c, iso_k, ret_r, rng_r, val_oof_p = _fit_short_term_models(
            tr_df, va_df, flat_thresh=f_thresh, purge=purge, feature_cols=SHORT_TERM_FEATURES
        )
        fold_art = _pack_artifact_weights(
            horizon=horizon,
            version=f"{horizon}-fold-{fold.fold_index}",
            spec=spec,
            bars_ahead=k,
            ann_periods=ann_periods,
            flat_thresh=f_thresh,
            feature_cols=SHORT_TERM_FEATURES,
            scaler=scaler,
            lr_clf=lr_c,
            lgb_clf=lgb_c,
            meta_clf=meta_c,
            isotonic_knots=iso_k,
            ret_reg=ret_r,
            rng_reg=rng_r,
        )
        te_probs, _, _ = predict_from_horizon_artifact(fold_art, te_df[list(SHORT_TERM_FEATURES)].to_numpy(dtype=float))
        y_te_dir = np.where(te_df["fwd_ret"].to_numpy() > f_thresh, 1, np.where(te_df["fwd_ret"].to_numpy() < -f_thresh, -1, 0))
        y_trva_dir = np.where(
            np.concatenate([tr_df["fwd_ret"].to_numpy(), va_df["fwd_ret"].to_numpy()]) > f_thresh,
            1,
            np.where(np.concatenate([tr_df["fwd_ret"].to_numpy(), va_df["fwd_ret"].to_numpy()]) < -f_thresh, -1, 0),
        )
        c_te = climatology_probs(y_trva_dir, len(te_df))

        bm = multiclass_brier_sum(y_te_dir, te_probs)
        bc = multiclass_brier_sum(y_te_dir, c_te)
        f_bss = float(1.0 - bm / max(bc, 1e-12))
        fold_bss_values.append(f_bss)
        fold_metrics.append(
            {
                "fold": fold.fold_index,
                "n_train": int(len(tr_df)),
                "n_val": int(len(va_df)),
                "n_test": int(len(te_df)),
                "flat_threshold_return": round(f_thresh, 6),
                "brier_model_sum": round(bm, 6),
                "brier_clim_sum": round(bc, 6),
                "bss": round(f_bss, 6),
                "train_end": str(tr_df["event_time"].iloc[-1]),
                "test_start": str(te_df["event_time"].iloc[0]),
                "test_end": str(te_df["event_time"].iloc[-1]),
            }
        )
        oof_y_parts.append(y_te_dir)
        oof_p_parts.append(te_probs)
        oof_c_parts.append(c_te)
        oof_ret1_parts.append(te_df["ret_1"].to_numpy(dtype=float))
        last_val_y_dir = np.where(va_df["fwd_ret"].to_numpy() > f_thresh, 1, np.where(va_df["fwd_ret"].to_numpy() < -f_thresh, -1, 0))
        last_val_probs = val_oof_p

        if fold.fold_index == len(folds) - 1:
            X_tr_last = np.clip(scaler.transform(tr_df[list(SHORT_TERM_FEATURES)].to_numpy(dtype=float)), -5.0, 5.0)
            X_te_last = np.clip(scaler.transform(te_df[list(SHORT_TERM_FEATURES)].to_numpy(dtype=float)), -5.0, 5.0)
            y_tr_cls = np.where(tr_df["fwd_ret"].to_numpy() > f_thresh, 2, np.where(tr_df["fwd_ret"].to_numpy() < -f_thresh, 0, 1)).astype(int)
            min_leaf = max(14, len(tr_df) // 40)
            rf_clf = RandomForestClassifier(n_estimators=60, max_depth=4, min_samples_leaf=min_leaf, random_state=42).fit(X_tr_last, y_tr_cls)
            xgb_clf = xgb.XGBClassifier(
                n_estimators=50, max_depth=3, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0, eval_metric="mlogloss", random_state=42
            ).fit(X_tr_last, y_tr_cls)
            last_benchmarks = {
                "random_forest": _metrics_dict(compute_calibration_metrics(y_te_dir, rf_clf.predict_proba(X_te_last), leakage_accuracy_limit=leakage_accuracy_limit)),
                "xgboost": _metrics_dict(compute_calibration_metrics(y_te_dir, xgb_clf.predict_proba(X_te_last), leakage_accuracy_limit=leakage_accuracy_limit)),
                "lightgbm": _metrics_dict(compute_calibration_metrics(y_te_dir, lgb_c.predict_proba(X_te_last), leakage_accuracy_limit=leakage_accuracy_limit)),
                "logreg": _metrics_dict(compute_calibration_metrics(y_te_dir, lr_c.predict_proba(X_te_last), leakage_accuracy_limit=leakage_accuracy_limit)),
            }

    pooled_y = np.concatenate(oof_y_parts)
    pooled_p = np.vstack(oof_p_parts)
    pooled_c = np.vstack(oof_c_parts)
    pooled_ret1 = np.concatenate(oof_ret1_parts)

    oos_summary = evaluate_oos_predictions(
        y_true_dir=pooled_y,
        probs_model=pooled_p,
        probs_climatology=pooled_c,
        bars_ahead=k,
        fold_bss_values=fold_bss_values,
        protocol=proto,
        n_horizons_evaluated=n_horizons_evaluated,
        n_candidates_tried=int(n_candidates_tried),
        median_bars_per_session=med_bars_sess,
    )

    val_m = compute_calibration_metrics(last_val_y_dir, last_val_probs, brier_degradation_limit=proto.legacy_brier_mean_limit, ece_degradation_limit=proto.legacy_ece_limit, leakage_accuracy_limit=leakage_accuracy_limit)
    test_m = compute_calibration_metrics(pooled_y, pooled_p, brier_degradation_limit=proto.legacy_brier_mean_limit, ece_degradation_limit=proto.legacy_ece_limit, leakage_accuracy_limit=leakage_accuracy_limit)
    base_clim = compute_calibration_metrics(pooled_y, pooled_c, brier_degradation_limit=proto.legacy_brier_mean_limit, ece_degradation_limit=proto.legacy_ece_limit, leakage_accuracy_limit=leakage_accuracy_limit)
    base_uniform = compute_calibration_metrics(pooled_y, np.full((len(pooled_y), 3), 1.0 / 3.0), leakage_accuracy_limit=leakage_accuracy_limit)
    base_no_trade = compute_calibration_metrics(pooled_y, NoTradeBaseline().predict_proba_classes(len(pooled_y)), leakage_accuracy_limit=leakage_accuracy_limit)
    base_repeat = compute_calibration_metrics(pooled_y, BaselineRepeatYesterday().predict_from_last_direction(np.sign(pooled_ret1).astype(int)), leakage_accuracy_limit=leakage_accuracy_limit)

    # Single quarantined holdout evaluation using pre-holdout candidate
    dev_val_len = max(18, int(round(len(dev_df) * proto.val_frac_of_dev_fold)))
    dev_tr_end = max(30, len(dev_df) - purge - dev_val_len)
    dev_tr_df = dev_df.iloc[:dev_tr_end].copy()
    dev_va_df = dev_df.iloc[dev_tr_end + purge :].copy()
    dev_thresh = fit_deadband_threshold(dev_tr_df["fwd_ret"].to_numpy(), quantile=proto.train_abs_return_quantile, min_floor=proto.min_floor_return)
    p_sc, p_lr, p_lgb, p_meta, p_iso, p_ret, p_rng, _ = _fit_short_term_models(
        dev_tr_df, dev_va_df, flat_thresh=dev_thresh, purge=purge, feature_cols=SHORT_TERM_FEATURES
    )
    pre_hold_art = _pack_artifact_weights(
        horizon=horizon,
        version=f"{horizon}-pre-holdout",
        spec=spec,
        bars_ahead=k,
        ann_periods=ann_periods,
        flat_thresh=dev_thresh,
        feature_cols=SHORT_TERM_FEATURES,
        scaler=p_sc,
        lr_clf=p_lr,
        lgb_clf=p_lgb,
        meta_clf=p_meta,
        isotonic_knots=p_iso,
        ret_reg=p_ret,
        rng_reg=p_rng,
    )
    hold_probs, _, _ = predict_from_horizon_artifact(pre_hold_art, hold_df[list(SHORT_TERM_FEATURES)].to_numpy(dtype=float))
    y_hold_dir = np.where(hold_df["fwd_ret"].to_numpy() > dev_thresh, 1, np.where(hold_df["fwd_ret"].to_numpy() < -dev_thresh, -1, 0))
    y_dev_dir = np.where(dev_df["fwd_ret"].to_numpy() > dev_thresh, 1, np.where(dev_df["fwd_ret"].to_numpy() < -dev_thresh, -1, 0))
    c_hold = climatology_probs(y_dev_dir, len(hold_df))
    hold_eval_oos = evaluate_oos_predictions(
        y_true_dir=y_hold_dir,
        probs_model=hold_probs,
        probs_climatology=c_hold,
        bars_ahead=k,
        fold_bss_values=[float(1.0 - multiclass_brier_sum(y_hold_dir, hold_probs) / max(multiclass_brier_sum(y_hold_dir, c_hold), 1e-12))],
        protocol=proto,
        n_horizons_evaluated=n_horizons_evaluated,
        n_candidates_tried=int(n_candidates_tried),
        median_bars_per_session=med_bars_sess,
    )
    hold_m = compute_calibration_metrics(y_hold_dir, hold_probs, brier_degradation_limit=proto.legacy_brier_mean_limit, ece_degradation_limit=proto.legacy_ece_limit, leakage_accuracy_limit=leakage_accuracy_limit)

    # Final deployment artifact refit on ALL labeled bars up to latest bar with frozen hyperparameters
    full_val_len = max(18, int(round(n * proto.val_frac_of_dev_fold)))
    full_tr_end = max(30, n - purge - full_val_len)
    full_tr_df = labeled.iloc[:full_tr_end].copy()
    full_va_df = labeled.iloc[full_tr_end + purge :].copy()
    full_thresh = fit_deadband_threshold(full_tr_df["fwd_ret"].to_numpy(), quantile=proto.train_abs_return_quantile, min_floor=proto.min_floor_return)
    f_sc, f_lr, f_lgb, f_meta, f_iso, f_ret, f_rng, _ = _fit_short_term_models(
        full_tr_df, full_va_df, flat_thresh=full_thresh, purge=purge, feature_cols=SHORT_TERM_FEATURES
    )

    version = f"{horizon}-lgbm-logreg-iso-{datetime.now(tz=IST).strftime('%Y%m%d%H%M')}"
    artifact = _pack_artifact_weights(
        horizon=horizon,
        version=version,
        spec=spec,
        bars_ahead=k,
        ann_periods=ann_periods,
        flat_thresh=full_thresh,
        feature_cols=SHORT_TERM_FEATURES,
        scaler=f_sc,
        lr_clf=f_lr,
        lgb_clf=f_lgb,
        meta_clf=f_meta,
        isotonic_knots=f_iso,
        ret_reg=f_ret,
        rng_reg=f_rng,
    )

    promoted, status, promo_reason = evaluate_promotion_decision(
        oos_summary=oos_summary,
        leakage_detected=bool(canary["leakage_detected"]),
        protocol=proto,
    )

    warnings: list[str] = []
    if test_m.suspected_leakage or hold_m.suspected_leakage:
        warnings.append(
            f"ACCURACY_WARNING: directional_accuracy > {int(leakage_accuracy_limit * 100)}% (test={test_m.directional_accuracy:.2%}, hold={hold_m.directional_accuracy:.2%})"
        )
    if canary["leakage_detected"]:
        warnings.append(f"LEAKAGE_CANARY: flagged {canary['flagged_features']}")

    run_id: Optional[str] = None
    if mlflow_tracking_uri:
        mlflow.set_tracking_uri(mlflow_tracking_uri)
        mlflow.set_experiment(f"nifty_fno_short_term_{horizon}")
        with mlflow.start_run(run_name=version) as run:
            mlflow.log_params(
                {
                    "horizon": horizon,
                    "bars": n,
                    "flat_thresh": full_thresh,
                    "promoted": promoted,
                    "status": status,
                    "skill_verdict": oos_summary["skill_verdict"],
                    "protocol_version": proto.protocol_version,
                    "folds_evaluated": oos_summary["folds_evaluated"],
                }
            )
            mlflow.log_metrics(
                {
                    "test_brier": test_m.brier_score,
                    "test_ece": test_m.ece,
                    "test_accuracy": test_m.directional_accuracy,
                    "holdout_accuracy": hold_m.directional_accuracy,
                    "holdout_brier": hold_m.brier_score,
                    "bss": float(oos_summary["bss"]),
                    "bss_ci_low": float(oos_summary["bss_ci_low"]),
                    "n_oos": float(oos_summary["n_oos"]),
                }
            )
            run_id = run.info.run_id

    full_y_dir = np.where(
        full_tr_df["fwd_ret"].to_numpy(dtype=float) > full_thresh,
        1,
        np.where(full_tr_df["fwd_ret"].to_numpy(dtype=float) < -full_thresh, -1, 0),
    )
    full_n = max(1, len(full_y_dir))
    train_class_freqs = {
        "DOWN": round(float(np.sum(full_y_dir == -1)) / full_n, 8),
        "SIDEWAYS": round(float(np.sum(full_y_dir == 0)) / full_n, 8),
        "UP": round(float(np.sum(full_y_dir == 1)) / full_n, 8),
    }

    now_ist = datetime.now(tz=IST).isoformat()
    artifact["train_class_frequencies"] = train_class_freqs
    artifact["promoted"] = promoted
    artifact["status"] = status
    artifact["skill_verdict"] = oos_summary["skill_verdict"]
    artifact["promotion_reason"] = promo_reason
    artifact["evaluation_protocol_version"] = proto.protocol_version
    artifact["bss"] = oos_summary["bss"]
    artifact["bss_ci_low"] = oos_summary["bss_ci_low"]
    artifact["bss_ci_high"] = oos_summary["bss_ci_high"]
    artifact["n_oos"] = oos_summary["n_oos"]
    artifact["n_eff"] = oos_summary["n_eff"]
    artifact["folds_evaluated"] = oos_summary["folds_evaluated"]
    artifact["fold_metrics"] = fold_metrics
    artifact["non_flat_metrics"] = oos_summary["non_flat"]
    artifact["per_class_ece"] = oos_summary["per_class_ece"]
    artifact["n_candidates_tried"] = int(n_candidates_tried)
    artifact["data_manifest_hash"] = data_manifest_hash
    artifact["median_bars_per_session"] = med_bars_sess
    artifact["warnings"] = warnings
    artifact["leakage_canary"] = canary
    artifact["fit_window"] = {
        "deployment_train_rows": int(len(full_tr_df)),
        "deployment_val_rows": int(len(full_va_df)),
        "start_ist": str(labeled["event_time"].iloc[0]),
        "end_ist": str(labeled["event_time"].iloc[-1]),
        "dev_end_ist": str(dev_df["event_time"].iloc[-1]),
        "holdout_start_ist": str(hold_df["event_time"].iloc[0]),
        "holdout_end_ist": str(hold_df["event_time"].iloc[-1]),
        "purge_gap": purge,
        "embargo": embargo,
    }
    artifact["holdout_evaluations"] = [
        {
            "evaluated_at_ist": now_ist,
            "model_version": version,
            "sample_count": int(len(hold_df)),
            "multiclass_brier_sum": hold_eval_oos["multiclass_brier_sum"],
            "climatology_brier_sum": hold_eval_oos["climatology_brier_sum"],
            "bss": hold_eval_oos["bss"],
            "bss_ci_low": hold_eval_oos["bss_ci_low"],
            "bss_ci_high": hold_eval_oos["bss_ci_high"],
            "directional_accuracy": hold_eval_oos["directional_accuracy"],
            "per_class_ece": hold_eval_oos["per_class_ece"],
            "non_flat": hold_eval_oos["non_flat"],
        }
    ]
    artifact["mlflow_run_id"] = run_id
    artifact["trained_at_ist"] = now_ist
    artifact["data_window"] = {
        "bars_total": int(len(df)),
        "labeled_samples": int(n),
        "start_ist": str(feat_df["event_time"].iloc[0]),
        "end_ist": str(feat_df["event_time"].iloc[-1]),
        "train_count": int(len(full_tr_df)),
        "val_count": int(len(full_va_df)),
        "test_count": int(len(pooled_y)),
        "holdout_count": int(len(hold_df)),
    }
    artifact["metrics"] = {
        "validation": _metrics_dict(val_m),
        "test": _metrics_dict(test_m),
        "holdout": _metrics_dict(hold_m),
        "oos_evaluation": oos_summary,
        "benchmarks": {
            "climatology": _metrics_dict(base_clim),
            "uniform_prior": _metrics_dict(base_uniform),
            "no_trade": _metrics_dict(base_no_trade),
            "repeat_last": _metrics_dict(base_repeat),
            **last_benchmarks,
        },
    }
    artifact["artifact_checksum"] = compute_artifact_checksum(
        {
            "scaler_mean": artifact["scaler_mean"],
            "scaler_std": artifact["scaler_std"],
            "logreg": artifact["logreg"],
            "lgbm_trees": artifact["lgbm_trees"],
            "meta_logreg": artifact["meta_logreg"],
            "isotonic_knots": artifact["isotonic_knots"],
        }
    )
    return artifact


def train_and_export_short_term_bundle(
    *,
    output_dir: Path,
    web_artifact_path: Optional[Path] = None,
    mlflow_tracking_uri: Optional[str] = None,
    df_15m: Optional[pd.DataFrame] = None,
    df_60m: Optional[pd.DataFrame] = None,
    n_candidates_tried: Optional[int] = None,
    protocol: Optional[EvalProtocol] = None,
) -> dict[str, Any]:
    """Fetch (or reuse passed) 15m/60m NIFTY data, train 15m/30m/60m ensembles, and export portable JSON."""
    from nifty_fno.ml.registry import count_lineage_candidates

    output_dir.mkdir(parents=True, exist_ok=True)
    if n_candidates_tried is None:
        reg_path = Path(__file__).resolve().parents[3] / "docs" / "candidate_registry.json"
        if reg_path.exists():
            n_cand = max(1, count_lineage_candidates(reg_path, "intraday_nsei"))
        else:
            raise ValueError("n_candidates_tried required when docs/candidate_registry.json is absent.")
    else:
        n_cand = int(n_candidates_tried)
    proto = protocol or load_eval_protocol()
    bars_15m = df_15m if df_15m is not None else fetch_yahoo_nifty_intraday("15m", "60d")
    bars_60m = df_60m if df_60m is not None else fetch_yahoo_nifty_intraday("60m", "730d")

    # Archive exact fetched training CSVs cleanly with event_time and known_at
    bars_15m.to_csv(output_dir / "nsei_15m_train_archive.csv", index=False)
    bars_60m.to_csv(output_dir / "nsei_60m_train_archive.csv", index=False)

    horizons_out: dict[str, Any] = {
        "15m": train_short_term_horizon(bars_15m, horizon="15m", mlflow_tracking_uri=mlflow_tracking_uri, protocol=proto, n_candidates_tried=n_cand),
        "30m": train_short_term_horizon(bars_15m, horizon="30m", mlflow_tracking_uri=mlflow_tracking_uri, protocol=proto, n_candidates_tried=n_cand),
        "60m": train_short_term_horizon(bars_60m, horizon="60m", mlflow_tracking_uri=mlflow_tracking_uri, protocol=proto, n_candidates_tried=n_cand),
    }

    bundle = {
        "schema_version": "short-term-v1",
        "feature_names": list(SHORT_TERM_FEATURES),
        "feature_schema_hash": SHORT_TERM_SCHEMA_HASH,
        "generated_at_ist": datetime.now(tz=IST).isoformat(),
        "horizons": horizons_out,
    }

    bundle_path = output_dir / "short_term_bundle.json"
    bundle_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")

    if web_artifact_path is not None:
        web_artifact_path.parent.mkdir(parents=True, exist_ok=True)
        web_artifact_path.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")

    return bundle
