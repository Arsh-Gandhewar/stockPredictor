"""Strictly causal point-in-time Technical Analysis & Range Volatility Engine."""

import math
import numpy as np
import pandas as pd

from nifty_fno.analytics.chart_patterns import CHART_PATTERN_FEATURE_NAMES, compute_chart_pattern_features


def compute_range_volatility_estimators(df: pd.DataFrame, window: int = 20, annualize_days: int = 252) -> pd.DataFrame:
    """Compute Close-to-Close, Parkinson, Garman-Klass, and Yang-Zhang annualized volatility."""
    out = pd.DataFrame(index=df.index)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    open_ = df["open"].astype(float)
    close = df["close"].astype(float)

    log_ret = np.log(close / close.shift(1))
    out["rv_cc"] = log_ret.rolling(window, min_periods=max(5, window // 2)).std() * math.sqrt(annualize_days)

    # Parkinson (1980) high-low estimator
    hl_sq = np.log(high / low) ** 2
    park_var = hl_sq.rolling(window, min_periods=max(5, window // 2)).mean() / (4.0 * math.log(2.0))
    out["rv_parkinson"] = np.sqrt(np.maximum(park_var, 0.0) * annualize_days)

    # Garman-Klass (1980) OHLC estimator
    co_sq = np.log(close / open_) ** 2
    gk_daily = 0.5 * hl_sq - (2.0 * math.log(2.0) - 1.0) * co_sq
    gk_var = gk_daily.rolling(window, min_periods=max(5, window // 2)).mean()
    out["rv_garman_klass"] = np.sqrt(np.maximum(gk_var, 0.0) * annualize_days)

    # Yang-Zhang (2000) drift-independent overnight + open-to-close + Rogers-Satchell
    overnight = np.log(open_ / close.shift(1))
    open_to_close = np.log(close / open_)
    rs_daily = np.log(high / close) * np.log(high / open_) + np.log(low / close) * np.log(low / open_)
    k = 0.34 / (1.34 + (window + 1) / max(window - 1, 1))
    sig_o = overnight.rolling(window, min_periods=max(5, window // 2)).var()
    sig_c = open_to_close.rolling(window, min_periods=max(5, window // 2)).var()
    sig_rs = rs_daily.rolling(window, min_periods=max(5, window // 2)).mean()
    yz_var = sig_o + k * sig_c + (1.0 - k) * sig_rs
    out["rv_yang_zhang"] = np.sqrt(np.maximum(yz_var, 0.0) * annualize_days)
    return out


def compute_technical_indicators(
    df: pd.DataFrame,
    *,
    orb_bars: int = 3,
    annualize_days: int = 252,
) -> pd.DataFrame:
    """
    Compute causal technical, momentum, volatility, volume, and price-action indicators.
    Expects columns: ['event_time', 'open', 'high', 'low', 'close', 'volume'] sorted ascending.
    """
    if df.empty:
        return df.copy()

    work = df.sort_values("event_time").reset_index(drop=True).copy()
    close = work["close"].astype(float)
    high = work["high"].astype(float)
    low = work["low"].astype(float)
    open_ = work["open"].astype(float)
    vol = work["volume"].astype(float).fillna(0.0)

    # Trend: EMAs & SMAs
    for span in (9, 20, 50, 100, 200):
        work[f"ema_{span}"] = close.ewm(span=span, adjust=False, min_periods=1).mean()
        work[f"dist_ema_{span}"] = (close - work[f"ema_{span}"]) / work[f"ema_{span}"].replace(0.0, np.nan)
    work["sma_20"] = close.rolling(20, min_periods=1).mean()
    work["sma_50"] = close.rolling(50, min_periods=1).mean()

    # Session VWAP (grouped strictly by IST calendar date)
    ev_series = pd.to_datetime(work["event_time"])
    session_dates = ev_series.dt.date
    typical_px = (high + low + close) / 3.0
    tp_vol = typical_px * vol
    cum_tp_vol = tp_vol.groupby(session_dates).cumsum()
    cum_vol = vol.groupby(session_dates).cumsum().replace(0.0, np.nan)
    work["vwap"] = (cum_tp_vol / cum_vol).fillna(typical_px)
    work["dist_vwap"] = (close - work["vwap"]) / work["vwap"].replace(0.0, np.nan)

    # Momentum: RSI(14), MACD(12,26,9), StochRSI(14), ROC(10), Momentum(10)
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    work["rsi_14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    work["macd_line"] = ema12 - ema26
    work["macd_signal"] = work["macd_line"].ewm(span=9, adjust=False).mean()
    work["macd_hist"] = work["macd_line"] - work["macd_signal"]

    rsi_min = work["rsi_14"].rolling(14, min_periods=14).min()
    rsi_max = work["rsi_14"].rolling(14, min_periods=14).max()
    work["stoch_rsi"] = ((work["rsi_14"] - rsi_min) / (rsi_max - rsi_min).replace(0.0, np.nan)).fillna(0.5)

    work["roc_10"] = close.pct_change(10)
    work["momentum_10"] = close - close.shift(10)

    # Volatility: ATR, ATR%, Bollinger Bands, Range RV
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    work["atr_14"] = tr.rolling(14, min_periods=1).mean()
    work["atr_pct"] = work["atr_14"] / close.replace(0.0, np.nan)

    bb_std = close.rolling(20, min_periods=2).std().fillna(0.0)
    work["bb_upper"] = work["sma_20"] + 2.0 * bb_std
    work["bb_lower"] = work["sma_20"] - 2.0 * bb_std
    work["bb_width"] = (work["bb_upper"] - work["bb_lower"]) / work["sma_20"].replace(0.0, np.nan)
    work["bb_pct_b"] = (close - work["bb_lower"]) / (work["bb_upper"] - work["bb_lower"]).replace(0.0, np.nan)

    rv_df = compute_range_volatility_estimators(work, window=20, annualize_days=annualize_days)
    for col in rv_df.columns:
        work[col] = rv_df[col]

    # Volume spikes, RVOL & volume-price divergence
    vol_ma20 = vol.rolling(20, min_periods=1).mean().replace(0.0, np.nan)
    vol_std20 = vol.rolling(20, min_periods=2).std().replace(0.0, np.nan)
    work["rvol"] = (vol / vol_ma20).fillna(1.0)
    work["volume_zscore"] = ((vol - vol_ma20) / vol_std20).fillna(0.0)
    work["volume_spike_flag"] = (work["rvol"] >= 2.0).astype(float)

    obv_step = np.sign(close.diff().fillna(0.0)) * vol
    obv = obv_step.cumsum()
    price_slope_5 = close.diff(5)
    obv_slope_5 = obv.diff(5)
    work["vp_divergence"] = np.where(
        (price_slope_5 > 0) & (obv_slope_5 < 0),
        -1.0,
        np.where((price_slope_5 < 0) & (obv_slope_5 > 0), 1.0, 0.0),
    )

    # Candlestick structures
    candle_rng = (high - low).replace(0.0, np.nan)
    body = (close - open_).abs()
    upper_wick = high - np.maximum(open_, close)
    lower_wick = np.minimum(open_, close) - low
    work["body_ratio"] = (body / candle_rng).fillna(0.0)
    work["upper_wick_ratio"] = (upper_wick / candle_rng).fillna(0.0)
    work["lower_wick_ratio"] = (lower_wick / candle_rng).fillna(0.0)
    work["bullish_engulfing"] = (
        (close > open_)
        & (close.shift(1) < open_.shift(1))
        & (close >= open_.shift(1))
        & (open_ <= close.shift(1))
    ).astype(float)

    # Previous-Day High/Low (strictly from prior completed date)
    daily_stats = work.assign(_d=session_dates).groupby("_d").agg(day_high=("high", "max"), day_low=("low", "min"))
    daily_stats["pdh"] = daily_stats["day_high"].shift(1)
    daily_stats["pdl"] = daily_stats["day_low"].shift(1)
    work["pdh"] = pd.Series(session_dates).map(daily_stats["pdh"]).values
    work["pdl"] = pd.Series(session_dates).map(daily_stats["pdl"]).values

    # Opening Range Breakout (first `orb_bars` per date, causal after bar `orb_bars` completes)
    bar_idx_in_day = work.groupby(session_dates).cumcount()
    orb_high = high.where(bar_idx_in_day < orb_bars).groupby(session_dates).cummax()
    orb_low = low.where(bar_idx_in_day < orb_bars).groupby(session_dates).cummin()
    work["orb_high"] = orb_high.groupby(session_dates).ffill()
    work["orb_low"] = orb_low.groupby(session_dates).ffill()
    work["orb_breakout_dir"] = np.where(
        (bar_idx_in_day >= orb_bars) & (close > work["orb_high"]),
        1.0,
        np.where((bar_idx_in_day >= orb_bars) & (close < work["orb_low"]), -1.0, 0.0),
    )

    # Rolling support/resistance, breakout & false-breakout detection (causal lag 1)
    res_20 = high.rolling(20, min_periods=5).max().shift(1)
    sup_20 = low.rolling(20, min_periods=5).min().shift(1)
    work["resistance_20"] = res_20
    work["support_20"] = sup_20
    work["breakout_flag"] = (close > res_20).astype(float).fillna(0.0)
    work["breakdown_flag"] = (close < sup_20).astype(float).fillna(0.0)
    work["false_breakout_flag"] = ((high > res_20) & (close < res_20)).astype(float).fillna(0.0)

    # Multi-timeframe trend alignment proxy (9 vs 20 vs 50 vs 200 EMA agreement in [-1, 1])
    align_score = (
        np.sign(work["ema_9"] - work["ema_20"])
        + np.sign(work["ema_20"] - work["ema_50"])
        + np.sign(work["ema_50"] - work["ema_200"])
        + np.sign(close - work["vwap"])
    ) / 4.0
    work["mtf_trend_alignment"] = align_score.fillna(0.0)

    # Full causal candlestick + structural chart pattern suite (22 signals)
    pat_df = compute_chart_pattern_features(work)
    for col in CHART_PATTERN_FEATURE_NAMES:
        work[col] = pat_df[col]
    work["false_breakout_flag"] = (work["pat_false_breakout"].abs() > 0).astype(float)
    return work
