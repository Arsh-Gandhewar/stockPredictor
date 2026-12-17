"""Strictly Causal Candlestick & Multi-Bar Structural Chart Pattern Detection (Python/TS Parity)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any
import numpy as np
import pandas as pd

CHART_PATTERN_FEATURE_NAMES: tuple[str, ...] = (
    "pat_doji",
    "pat_hammer_shooting",
    "pat_marubozu",
    "pat_engulfing",
    "pat_harami",
    "pat_inside_bar",
    "pat_piercing_darkcloud",
    "pat_tweezer",
    "pat_star_3bar",
    "pat_soldiers_crows",
    "pat_double_top_bottom",
    "pat_head_shoulders",
    "pat_triple_top_bottom",
    "pat_triangle",
    "pat_wedge",
    "pat_flag_pennant",
    "pat_cup_handle",
    "pat_channel_breakout",
    "pat_false_breakout",
    "pat_trend_structure",
    "pat_rsi_divergence",
    "pat_compression_ratio",
)


@dataclass(frozen=True)
class DetectedChartPattern:
    name: str
    category: str  # "CANDLESTICK" | "STRUCTURAL"
    bias: str  # "BULLISH" | "BEARISH" | "NEUTRAL"
    strength: float
    bar_index: int
    description: str


def _lin_slope(xs: list[float], ys: list[float]) -> float:
    m = len(xs)
    if m < 2:
        return 0.0
    mx = sum(xs) / m
    my = sum(ys) / m
    num = 0.0
    den = 0.0
    for i in range(m):
        dx = xs[i] - mx
        num += dx * (ys[i] - my)
        den += dx * dx
    return num / den if den > 1e-9 else 0.0


def _compute_rsi_wilder(closes: np.ndarray, period: int = 14) -> np.ndarray:
    n = len(closes)
    rsi = np.full(n, 50.0, dtype=float)
    if n <= period + 1:
        return rsi
    delta = np.diff(closes, prepend=closes[0])
    gains = np.where(delta[1 : period + 1] >= 0.0, delta[1 : period + 1], 0.0)
    losses = np.where(delta[1 : period + 1] < 0.0, -delta[1 : period + 1], 0.0)
    avg_g = float(np.mean(gains))
    avg_l = float(np.mean(losses))
    rsi[period] = 100.0 if avg_l == 0.0 else 100.0 - 100.0 / (1.0 + avg_g / avg_l)
    for i in range(period + 1, n):
        d = float(delta[i])
        avg_g = (avg_g * 13.0 + (d if d > 0.0 else 0.0)) / 14.0
        avg_l = (avg_l * 13.0 + (-d if d < 0.0 else 0.0)) / 14.0
        rsi[i] = 100.0 if avg_l == 0.0 else 100.0 - 100.0 / (1.0 + avg_g / avg_l)
    return rsi


def compute_chart_pattern_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute 22 strictly causal candlestick & structural chart-pattern scores per bar.
    Every index `t` only inspects candles/pivots whose confirmation completed at `<= t`.
    """
    n = len(df)
    out_cols = {k: np.zeros(n, dtype=float) for k in CHART_PATTERN_FEATURE_NAMES}
    out_cols["pat_compression_ratio"] = np.ones(n, dtype=float)
    if n == 0:
        return pd.DataFrame(out_cols, index=df.index)

    o = df["open"].astype(float).to_numpy()
    h = df["high"].astype(float).to_numpy()
    l = df["low"].astype(float).to_numpy()
    c = df["close"].astype(float).to_numpy()

    rsi = _compute_rsi_wilder(c, 14)

    # Causal ATR14 & ATR5
    tr = np.zeros(n, dtype=float)
    tr[0] = max(h[0] - l[0], 1e-6)
    for i in range(1, n):
        tr[i] = max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))

    atr14 = np.zeros(n, dtype=float)
    atr5 = np.zeros(n, dtype=float)
    atr20 = np.zeros(n, dtype=float)
    for i in range(n):
        s14 = max(0, i - 13)
        s5 = max(0, i - 4)
        s20 = max(0, i - 19)
        atr14[i] = max(float(np.mean(tr[s14 : i + 1])), max(c[i] * 0.0005, 1e-6))
        atr5[i] = max(float(np.mean(tr[s5 : i + 1])), 1e-6)
        atr20[i] = max(float(np.mean(tr[s20 : i + 1])), 1e-6)

    # Precompute causal pivot flags (confirmed at index `p + 2`, i.e., left=3, right=2)
    is_piv_hi = np.zeros(n, dtype=bool)
    is_piv_lo = np.zeros(n, dtype=bool)
    for p in range(3, n - 2):
        hi_ok = (
            h[p] > h[p - 1]
            and h[p] > h[p - 2]
            and h[p] > h[p - 3]
            and h[p] >= h[p + 1]
            and h[p] >= h[p + 2]
        )
        lo_ok = (
            l[p] < l[p - 1]
            and l[p] < l[p - 2]
            and l[p] < l[p - 3]
            and l[p] <= l[p + 1]
            and l[p] <= l[p + 2]
        )
        is_piv_hi[p] = hi_ok
        is_piv_lo[p] = lo_ok

    confirmed_hi: list[int] = []
    confirmed_lo: list[int] = []

    for t in range(n):
        # Pivot at p = t - 2 becomes strictly known at index t
        if t >= 5:
            p = t - 2
            if is_piv_hi[p]:
                confirmed_hi.append(p)
                if len(confirmed_hi) > 8:
                    confirmed_hi.pop(0)
            if is_piv_lo[p]:
                confirmed_lo.append(p)
                if len(confirmed_lo) > 8:
                    confirmed_lo.pop(0)

        rng_t = max(h[t] - l[t], 1e-6)
        body_t = abs(c[t] - o[t])
        upper_w = h[t] - max(o[t], c[t])
        lower_w = min(o[t], c[t]) - l[t]
        atr = atr14[t]

        # ── 1. Candlestick patterns (1-bar) ────────────────────────────────
        if body_t <= 0.12 * rng_t:
            out_cols["pat_doji"][t] = 1.0

        # Hammer / Dragonfly (+) vs Shooting Star / Gravestone / Hanging Man (-)
        prior_down = t >= 3 and c[t - 1] < c[max(0, t - 3)]
        prior_up = t >= 3 and c[t - 1] > c[max(0, t - 3)]
        if lower_w >= max(2.0 * body_t, 0.55 * rng_t) and upper_w <= 0.25 * rng_t:
            out_cols["pat_hammer_shooting"][t] = 1.0 if prior_down else (0.5 if c[t] >= o[t] else -0.6)
        elif upper_w >= max(2.0 * body_t, 0.55 * rng_t) and lower_w <= 0.25 * rng_t:
            out_cols["pat_hammer_shooting"][t] = -1.0 if prior_up else -0.5

        if body_t >= 0.78 * rng_t and rng_t >= 0.7 * atr:
            out_cols["pat_marubozu"][t] = 1.0 if c[t] > o[t] else -1.0

        # ── 2. Candlestick patterns (2-bar) ────────────────────────────────
        if t >= 1:
            body_1 = abs(c[t - 1] - o[t - 1])
            rng_1 = max(h[t - 1] - l[t - 1], 1e-6)

            # Inside Bar (NR / coil)
            if h[t] <= h[t - 1] and l[t] >= l[t - 1]:
                out_cols["pat_inside_bar"][t] = 1.0

            # Bullish / Bearish Engulfing
            if c[t - 1] < o[t - 1] and c[t] > o[t] and o[t] <= c[t - 1] and c[t] >= o[t - 1] and body_t > body_1:
                out_cols["pat_engulfing"][t] = 1.0
            elif c[t - 1] > o[t - 1] and c[t] < o[t] and o[t] >= c[t - 1] and c[t] <= o[t - 1] and body_t > body_1:
                out_cols["pat_engulfing"][t] = -1.0

            # Harami
            if (
                c[t - 1] < o[t - 1]
                and c[t] > o[t]
                and min(o[t], c[t]) >= c[t - 1]
                and max(o[t], c[t]) <= o[t - 1]
                and body_1 > body_t
            ):
                out_cols["pat_harami"][t] = 1.0
            elif (
                c[t - 1] > o[t - 1]
                and c[t] < o[t]
                and min(o[t], c[t]) >= o[t - 1]
                and max(o[t], c[t]) <= c[t - 1]
                and body_1 > body_t
            ):
                out_cols["pat_harami"][t] = -1.0

            # Piercing Line (+) & Dark Cloud Cover (-)
            mid_1 = 0.5 * (o[t - 1] + c[t - 1])
            if c[t - 1] < o[t - 1] and body_1 > 0.4 * rng_1 and c[t] > o[t] and o[t] <= l[t - 1] and c[t] > mid_1 and c[t] < o[t - 1]:
                out_cols["pat_piercing_darkcloud"][t] = 1.0
            elif c[t - 1] > o[t - 1] and body_1 > 0.4 * rng_1 and c[t] < o[t] and o[t] >= h[t - 1] and c[t] < mid_1 and c[t] > o[t - 1]:
                out_cols["pat_piercing_darkcloud"][t] = -1.0

            # Tweezer Bottom (+) & Tweezer Top (-)
            if abs(l[t] - l[t - 1]) <= 0.2 * atr and c[t - 1] < o[t - 1] and c[t] > o[t]:
                out_cols["pat_tweezer"][t] = 1.0
            elif abs(h[t] - h[t - 1]) <= 0.2 * atr and c[t - 1] > o[t - 1] and c[t] < o[t]:
                out_cols["pat_tweezer"][t] = -1.0

        # ── 3. Candlestick patterns (3-bar) ────────────────────────────────
        if t >= 2:
            b0 = c[t - 2] - o[t - 2]
            b1 = abs(c[t - 1] - o[t - 1])
            b2 = c[t] - o[t]
            r0 = max(h[t - 2] - l[t - 2], 1e-6)
            r1 = max(h[t - 1] - l[t - 1], 1e-6)
            mid0 = 0.5 * (o[t - 2] + c[t - 2])

            # Morning Star (+) & Evening Star (-)
            if b0 < -0.45 * r0 and b1 <= 0.35 * r1 and b2 > 0.4 * rng_t and c[t] >= mid0:
                out_cols["pat_star_3bar"][t] = 1.0
            elif b0 > 0.45 * r0 and b1 <= 0.35 * r1 and b2 < -0.4 * rng_t and c[t] <= mid0:
                out_cols["pat_star_3bar"][t] = -1.0

            # Three White Soldiers (+) & Three Black Crows (-)
            if (
                c[t - 2] > o[t - 2]
                and c[t - 1] > o[t - 1]
                and c[t] > o[t]
                and c[t] > c[t - 1] > c[t - 2]
                and min(abs(b0), abs(c[t - 1] - o[t - 1]), body_t) > 0.35 * atr
            ):
                out_cols["pat_soldiers_crows"][t] = 1.0
            elif (
                c[t - 2] < o[t - 2]
                and c[t - 1] < o[t - 1]
                and c[t] < o[t]
                and c[t] < c[t - 1] < c[t - 2]
                and min(abs(b0), abs(c[t - 1] - o[t - 1]), body_t) > 0.35 * atr
            ):
                out_cols["pat_soldiers_crows"][t] = -1.0

        # Volatility contraction ratio
        out_cols["pat_compression_ratio"][t] = min(3.0, atr5[t] / atr20[t])

        # Filter confirmed pivots inside trailing 65-bar structural window
        rec_hi = [idx for idx in confirmed_hi if t - idx <= 65]
        rec_lo = [idx for idx in confirmed_lo if t - idx <= 65]

        # ── 4. Double Top (M) & Double Bottom (W) ──────────────────────────
        if len(rec_lo) >= 2:
            p1, p2 = rec_lo[-2], rec_lo[-1]
            if p2 - p1 >= 4 and abs(l[p2] - l[p1]) <= 0.9 * atr:
                neckline = float(np.max(h[p1 : p2 + 1]))
                if neckline - min(l[p1], l[p2]) >= 1.2 * atr:
                    if c[t] > neckline:
                        out_cols["pat_double_top_bottom"][t] = 1.0
                    elif c[t] > l[p2] and t - p2 <= 10:
                        out_cols["pat_double_top_bottom"][t] = 0.6

        if len(rec_hi) >= 2 and out_cols["pat_double_top_bottom"][t] == 0.0:
            p1, p2 = rec_hi[-2], rec_hi[-1]
            if p2 - p1 >= 4 and abs(h[p2] - h[p1]) <= 0.9 * atr:
                neckline = float(np.min(l[p1 : p2 + 1]))
                if max(h[p1], h[p2]) - neckline >= 1.2 * atr:
                    if c[t] < neckline:
                        out_cols["pat_double_top_bottom"][t] = -1.0
                    elif c[t] < h[p2] and t - p2 <= 10:
                        out_cols["pat_double_top_bottom"][t] = -0.6

        # ── 5. Triple Top & Triple Bottom ──────────────────────────────────
        if len(rec_lo) >= 3:
            a, b_i, d = rec_lo[-3], rec_lo[-2], rec_lo[-1]
            lo_span = max(l[a], l[b_i], l[d]) - min(l[a], l[b_i], l[d])
            if d - a >= 8 and lo_span <= 1.1 * atr and t - d <= 12:
                out_cols["pat_triple_top_bottom"][t] = 1.0
        if len(rec_hi) >= 3 and out_cols["pat_triple_top_bottom"][t] == 0.0:
            a, b_i, d = rec_hi[-3], rec_hi[-2], rec_hi[-1]
            hi_span = max(h[a], h[b_i], h[d]) - min(h[a], h[b_i], h[d])
            if d - a >= 8 and hi_span <= 1.1 * atr and t - d <= 12:
                out_cols["pat_triple_top_bottom"][t] = -1.0

        # ── 6. Head & Shoulders / Inverse Head & Shoulders ─────────────────
        if len(rec_hi) >= 3:
            ls, hd, rs = rec_hi[-3], rec_hi[-2], rec_hi[-1]
            if (
                h[hd] > h[ls] + 0.4 * atr
                and h[hd] > h[rs] + 0.4 * atr
                and abs(h[ls] - h[rs]) <= 1.2 * atr
            ):
                nl_l = float(np.min(l[ls : hd + 1]))
                nl_r = float(np.min(l[hd : rs + 1]))
                neck = 0.5 * (nl_l + nl_r)
                out_cols["pat_head_shoulders"][t] = -1.0 if c[t] <= neck else (-0.65 if t - rs <= 10 else 0.0)

        if len(rec_lo) >= 3 and out_cols["pat_head_shoulders"][t] == 0.0:
            ls, hd, rs = rec_lo[-3], rec_lo[-2], rec_lo[-1]
            if (
                l[hd] < l[ls] - 0.4 * atr
                and l[hd] < l[rs] - 0.4 * atr
                and abs(l[ls] - l[rs]) <= 1.2 * atr
            ):
                nl_l = float(np.max(h[ls : hd + 1]))
                nl_r = float(np.max(h[hd : rs + 1]))
                neck = 0.5 * (nl_l + nl_r)
                out_cols["pat_head_shoulders"][t] = 1.0 if c[t] >= neck else (0.65 if t - rs <= 10 else 0.0)

        # ── 7. Triangles (Ascending / Descending / Symmetrical) & Wedges ───
        if len(rec_hi) >= 2 and len(rec_lo) >= 2:
            sh = rec_hi[-4:]
            sl = rec_lo[-4:]
            s_hi = _lin_slope([float(x) for x in sh], [float(h[x]) / atr for x in sh])
            s_lo = _lin_slope([float(x) for x in sl], [float(l[x]) / atr for x in sl])
            flat_tol = 0.04
            converging = s_lo > s_hi + 0.02

            # Triangles
            if abs(s_hi) <= flat_tol and s_lo > flat_tol:
                out_cols["pat_triangle"][t] = 1.0  # Ascending triangle (bullish pressure)
            elif abs(s_lo) <= flat_tol and s_hi < -flat_tol:
                out_cols["pat_triangle"][t] = -1.0  # Descending triangle (bearish pressure)
            elif s_hi < -flat_tol and s_lo > flat_tol:
                # Symmetrical triangle breakout bias when piercing trendline else compression +0.5
                last_res = h[rec_hi[-1]]
                last_sup = l[rec_lo[-1]]
                out_cols["pat_triangle"][t] = 0.8 if c[t] > last_res else (-0.8 if c[t] < last_sup else 0.5)

            # Wedges (both boundaries sloped same direction & converging)
            if converging:
                if s_hi < -flat_tol and s_lo < -flat_tol:
                    out_cols["pat_wedge"][t] = 1.0  # Falling wedge (bullish)
                elif s_hi > flat_tol and s_lo > flat_tol and abs(s_hi) < abs(s_lo):
                    out_cols["pat_wedge"][t] = -1.0  # Rising wedge (bearish)

            # Market structure HH/HL (+1) vs LH/LL (-1)
            hh = h[rec_hi[-1]] > h[rec_hi[-2]]
            hl_up = l[rec_lo[-1]] > l[rec_lo[-2]]
            lh = h[rec_hi[-1]] < h[rec_hi[-2]]
            ll = l[rec_lo[-1]] < l[rec_lo[-2]]
            if hh and hl_up:
                out_cols["pat_trend_structure"][t] = 1.0
            elif lh and ll:
                out_cols["pat_trend_structure"][t] = -1.0

        # ── 8. Bull/Bear Flag & Pennant ────────────────────────────────────
        if t >= 15:
            pole_ret = c[t - 6] - c[t - 12]
            pole_abs = abs(pole_ret)
            cons_hi = float(np.max(h[t - 5 : t + 1]))
            cons_lo = float(np.min(l[t - 5 : t + 1]))
            cons_span = cons_hi - cons_lo
            if pole_abs >= 2.2 * atr and cons_span <= 0.45 * pole_abs:
                if pole_ret > 0 and cons_lo >= c[t - 6] - 0.38 * pole_abs:
                    out_cols["pat_flag_pennant"][t] = 1.0 if c[t] >= cons_hi - 0.25 * cons_span else 0.65
                elif pole_ret < 0 and cons_hi <= c[t - 6] + 0.38 * pole_abs:
                    out_cols["pat_flag_pennant"][t] = -1.0 if c[t] <= cons_lo + 0.25 * cons_span else -0.65

        # ── 9. Cup & Handle ────────────────────────────────────────────────
        if t >= 30:
            left_rim = float(np.max(h[t - 30 : t - 20]))
            cup_bot = float(np.min(l[t - 22 : t - 8]))
            right_rim = float(np.max(h[t - 10 : t - 3]))
            depth = min(left_rim, right_rim) - cup_bot
            if (
                depth >= 2.5 * atr
                and abs(left_rim - right_rim) <= 1.1 * atr
                and float(np.min(l[t - 5 : t + 1])) >= right_rim - 0.42 * depth
                and c[t] >= right_rim - 0.35 * depth
            ):
                out_cols["pat_cup_handle"][t] = 1.0 if c[t] > right_rim else 0.7

        # ── 10. Channel / Range Breakout & False Breakout (Traps) ──────────
        if t >= 20:
            prev_res = float(np.max(h[t - 20 : t]))
            prev_sup = float(np.min(l[t - 20 : t]))
            if c[t] > prev_res:
                out_cols["pat_channel_breakout"][t] = 1.0
            elif c[t] < prev_sup:
                out_cols["pat_channel_breakout"][t] = -1.0

            # Bull Trap (-1): wicked above resistance then rejected inside
            if h[t] > prev_res and c[t] < prev_res:
                out_cols["pat_false_breakout"][t] = -1.0
            # Bear Trap (+1): wicked below support then reclaimed above support
            elif l[t] < prev_sup and c[t] > prev_sup:
                out_cols["pat_false_breakout"][t] = 1.0

        # ── 11. Causal Swing RSI Divergence ────────────────────────────────
        if len(rec_lo) >= 2:
            a, b_i = rec_lo[-2], rec_lo[-1]
            if b_i - a >= 4 and l[b_i] < l[a] and rsi[b_i] > rsi[a] + 2.0 and t - b_i <= 10:
                out_cols["pat_rsi_divergence"][t] = 1.0
        if len(rec_hi) >= 2 and out_cols["pat_rsi_divergence"][t] == 0.0:
            a, b_i = rec_hi[-2], rec_hi[-1]
            if b_i - a >= 4 and h[b_i] > h[a] and rsi[b_i] < rsi[a] - 2.0 and t - b_i <= 10:
                out_cols["pat_rsi_divergence"][t] = -1.0

    return pd.DataFrame(out_cols, index=df.index)


def summarize_active_chart_patterns(df: pd.DataFrame, *, lookback_bars: int = 8) -> list[dict[str, Any]]:
    """Return human-readable active candlestick & structural patterns on the trailing completed bars."""
    pat_df = compute_chart_pattern_features(df)
    if pat_df.empty:
        return []

    n = len(pat_df)
    start = max(0, n - lookback_bars)
    latest_time_col = "event_time" if "event_time" in df.columns else None

    mapping: list[tuple[str, str, str, str, str]] = [
        ("pat_doji", "Doji", "CANDLESTICK", "Indecision candle — potential pause/inflection", "Indecision candle"),
        ("pat_hammer_shooting", "Hammer / Pinbar", "CANDLESTICK", "Long rejection lower shadow at trailing swing", "Shooting Star / Rejection wick"),
        ("pat_marubozu", "Bullish Marubozu", "CANDLESTICK", "Strong full-body upward candle", "Bearish Marubozu"),
        ("pat_engulfing", "Bullish Engulfing", "CANDLESTICK", "2-bar bullish reversal engulfing prior body", "Bearish Engulfing"),
        ("pat_harami", "Bullish Harami", "CANDLESTICK", "Contraction bar inside prior bearish range", "Bearish Harami"),
        ("pat_inside_bar", "Inside Bar (Coil)", "CANDLESTICK", "Volatility contraction inside prior bar range", "Inside Bar (Coil)"),
        ("pat_piercing_darkcloud", "Piercing Line", "CANDLESTICK", "2-bar bullish close above midpoint of prior red bar", "Dark Cloud Cover"),
        ("pat_tweezer", "Tweezer Bottom", "CANDLESTICK", "Double bar rejection off identical support low", "Tweezer Top"),
        ("pat_star_3bar", "Morning Star", "CANDLESTICK", "3-bar bullish exhaustion reversal", "Evening Star"),
        ("pat_soldiers_crows", "Three White Soldiers", "CANDLESTICK", "3-bar persistent upward progression", "Three Black Crows"),
        ("pat_double_top_bottom", "Double Bottom (W)", "STRUCTURAL", "Twin trailing lows with intervening neckline", "Double Top (M)"),
        ("pat_head_shoulders", "Inverse Head & Shoulders", "STRUCTURAL", "3-trough bottom formation below neckline", "Head & Shoulders"),
        ("pat_triple_top_bottom", "Triple Bottom", "STRUCTURAL", "3-test support base holding within ATR band", "Triple Top"),
        ("pat_triangle", "Ascending / Symmetrical Triangle", "STRUCTURAL", "Converging highs & rising swing lows", "Descending Triangle"),
        ("pat_wedge", "Falling Wedge", "STRUCTURAL", "Converging downward channel favoring upward break", "Rising Wedge"),
        ("pat_flag_pennant", "Bull Flag / Pennant", "STRUCTURAL", "Impulse advance followed by tight consolidation", "Bear Flag / Pennant"),
        ("pat_cup_handle", "Cup & Handle", "STRUCTURAL", "Rounded trailing base + shallow right handle", "Cup & Handle"),
        ("pat_channel_breakout", "20-Bar Resistance Breakout", "STRUCTURAL", "Close broke above trailing 20-bar high", "20-Bar Support Breakdown"),
        ("pat_false_breakout", "Bear Trap (Reclaimed Support)", "STRUCTURAL", "Swept 20-bar low and rejected sharply back above", "Bull Trap (Rejected High)"),
        ("pat_trend_structure", "HH-HL Uptrend Structure", "STRUCTURAL", "Confirmed higher swing highs & higher swing lows", "LH-LL Downtrend Structure"),
        ("pat_rsi_divergence", "Bullish RSI Divergence", "STRUCTURAL", "Lower price swing low paired with higher RSI low", "Bearish RSI Divergence"),
    ]

    found: dict[str, dict[str, Any]] = {}
    for t in range(n - 1, start - 1, -1):
        bar_ts = str(df[latest_time_col].iloc[t]) if latest_time_col else str(t)
        for col, pos_name, cat, pos_desc, neg_name in mapping:
            val = float(pat_df[col].iloc[t])
            if abs(val) < 0.25:
                continue
            if col == "pat_doji" or col == "pat_inside_bar":
                bias = "NEUTRAL"
                name = pos_name
                desc = pos_desc
            elif val > 0:
                bias = "BULLISH"
                name = pos_name
                desc = pos_desc
            else:
                bias = "BEARISH"
                name = neg_name
                desc = f"{neg_name} confirmed on trailing causal bars"

            if name not in found:
                found[name] = {
                    "name": name,
                    "feature": col,
                    "category": cat,
                    "bias": bias,
                    "strength": round(min(1.0, abs(val)), 2),
                    "bar_index": t,
                    "timestamp": bar_ts,
                    "description": desc,
                }
    return list(found.values())
