/**
 * Strictly Causal Candlestick & Multi-Bar Structural Chart Pattern Detection
 * Exact 1:1 parity mirror of `services/nifty-fno/src/nifty_fno/analytics/chart_patterns.py`.
 */

export interface PatternOhlcBar {
  time: number | string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume?: number;
}

export const CHART_PATTERN_FEATURE_NAMES = [
  'pat_doji',
  'pat_hammer_shooting',
  'pat_marubozu',
  'pat_engulfing',
  'pat_harami',
  'pat_inside_bar',
  'pat_piercing_darkcloud',
  'pat_tweezer',
  'pat_star_3bar',
  'pat_soldiers_crows',
  'pat_double_top_bottom',
  'pat_head_shoulders',
  'pat_triple_top_bottom',
  'pat_triangle',
  'pat_wedge',
  'pat_flag_pennant',
  'pat_cup_handle',
  'pat_channel_breakout',
  'pat_false_breakout',
  'pat_trend_structure',
  'pat_rsi_divergence',
  'pat_compression_ratio',
] as const;

export interface ActiveChartPatternOut {
  name: string;
  feature: string;
  category: 'CANDLESTICK' | 'STRUCTURAL';
  bias: 'BULLISH' | 'BEARISH' | 'NEUTRAL';
  strength: number;
  bar_index: number;
  timestamp: string;
  description: string;
}

function linSlope(xs: number[], ys: number[]): number {
  const m = xs.length;
  if (m < 2) return 0;
  const mx = xs.reduce((a, b) => a + b, 0) / m;
  const my = ys.reduce((a, b) => a + b, 0) / m;
  let num = 0;
  let den = 0;
  for (let i = 0; i < m; i++) {
    const dx = xs[i] - mx;
    num += dx * (ys[i] - my);
    den += dx * dx;
  }
  return den > 1e-9 ? num / den : 0;
}

function computeRsiWilder(closes: number[], period = 14): number[] {
  const n = closes.length;
  const rsi = new Array<number>(n).fill(50);
  if (n <= period + 1) return rsi;
  let gainSum = 0;
  let lossSum = 0;
  for (let i = 1; i <= period; i++) {
    const d = closes[i] - closes[i - 1];
    if (d >= 0) gainSum += d;
    else lossSum += -d;
  }
  let avgG = gainSum / period;
  let avgL = lossSum / period;
  rsi[period] = avgL === 0 ? 100 : 100 - 100 / (1 + avgG / avgL);
  for (let i = period + 1; i < n; i++) {
    const d = closes[i] - closes[i - 1];
    avgG = (avgG * 13 + (d > 0 ? d : 0)) / 14;
    avgL = (avgL * 13 + (d < 0 ? -d : 0)) / 14;
    rsi[i] = avgL === 0 ? 100 : 100 - 100 / (1 + avgG / avgL);
  }
  return rsi;
}

function maxRange(arr: number[], start: number, endExclusive: number): number {
  let m = -Infinity;
  for (let i = start; i < endExclusive; i++) {
    if (arr[i] > m) m = arr[i];
  }
  return m;
}

function minRange(arr: number[], start: number, endExclusive: number): number {
  let m = Infinity;
  for (let i = start; i < endExclusive; i++) {
    if (arr[i] < m) m = arr[i];
  }
  return m;
}

function meanRange(arr: number[], start: number, endExclusive: number): number {
  let s = 0;
  const cnt = Math.max(1, endExclusive - start);
  for (let i = start; i < endExclusive; i++) s += arr[i];
  return s / cnt;
}

export function computeChartPatternMatrix(bars: PatternOhlcBar[]): number[][] {
  const n = bars.length;
  const numCols = CHART_PATTERN_FEATURE_NAMES.length;
  const out: number[][] = Array.from({ length: n }, () => {
    const row = new Array<number>(numCols).fill(0);
    row[21] = 1.0; // pat_compression_ratio default
    return row;
  });
  if (n === 0) return out;

  const o = bars.map((b) => b.open);
  const h = bars.map((b) => b.high);
  const l = bars.map((b) => b.low);
  const c = bars.map((b) => b.close);
  const rsi = computeRsiWilder(c, 14);

  const tr = new Array<number>(n);
  tr[0] = Math.max(h[0] - l[0], 1e-6);
  for (let i = 1; i < n; i++) {
    tr[i] = Math.max(h[i] - l[i], Math.abs(h[i] - c[i - 1]), Math.abs(l[i] - c[i - 1]));
  }

  const atr14 = new Array<number>(n);
  const atr5 = new Array<number>(n);
  const atr20 = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    atr14[i] = Math.max(meanRange(tr, Math.max(0, i - 13), i + 1), Math.max(c[i] * 0.0005, 1e-6));
    atr5[i] = Math.max(meanRange(tr, Math.max(0, i - 4), i + 1), 1e-6);
    atr20[i] = Math.max(meanRange(tr, Math.max(0, i - 19), i + 1), 1e-6);
  }

  const isPivHi = new Array<boolean>(n).fill(false);
  const isPivLo = new Array<boolean>(n).fill(false);
  for (let p = 3; p < n - 2; p++) {
    isPivHi[p] =
      h[p] > h[p - 1] &&
      h[p] > h[p - 2] &&
      h[p] > h[p - 3] &&
      h[p] >= h[p + 1] &&
      h[p] >= h[p + 2];
    isPivLo[p] =
      l[p] < l[p - 1] &&
      l[p] < l[p - 2] &&
      l[p] < l[p - 3] &&
      l[p] <= l[p + 1] &&
      l[p] <= l[p + 2];
  }

  const confirmedHi: number[] = [];
  const confirmedLo: number[] = [];

  for (let t = 0; t < n; t++) {
    if (t >= 5) {
      const p = t - 2;
      if (isPivHi[p]) {
        confirmedHi.push(p);
        if (confirmedHi.length > 8) confirmedHi.shift();
      }
      if (isPivLo[p]) {
        confirmedLo.push(p);
        if (confirmedLo.length > 8) confirmedLo.shift();
      }
    }

    const row = out[t];
    const rngT = Math.max(h[t] - l[t], 1e-6);
    const bodyT = Math.abs(c[t] - o[t]);
    const upperW = h[t] - Math.max(o[t], c[t]);
    const lowerW = Math.min(o[t], c[t]) - l[t];
    const atr = atr14[t];

    // 1-bar candlestick patterns
    if (bodyT <= 0.12 * rngT) row[0] = 1.0;

    const priorDown = t >= 3 && c[t - 1] < c[Math.max(0, t - 3)];
    const priorUp = t >= 3 && c[t - 1] > c[Math.max(0, t - 3)];
    if (lowerW >= Math.max(2.0 * bodyT, 0.55 * rngT) && upperW <= 0.25 * rngT) {
      row[1] = priorDown ? 1.0 : c[t] >= o[t] ? 0.5 : -0.6;
    } else if (upperW >= Math.max(2.0 * bodyT, 0.55 * rngT) && lowerW <= 0.25 * rngT) {
      row[1] = priorUp ? -1.0 : -0.5;
    }

    if (bodyT >= 0.78 * rngT && rngT >= 0.7 * atr) {
      row[2] = c[t] > o[t] ? 1.0 : -1.0;
    }

    // 2-bar candlestick patterns
    if (t >= 1) {
      const body1 = Math.abs(c[t - 1] - o[t - 1]);
      const rng1 = Math.max(h[t - 1] - l[t - 1], 1e-6);

      if (h[t] <= h[t - 1] && l[t] >= l[t - 1]) row[5] = 1.0;

      if (c[t - 1] < o[t - 1] && c[t] > o[t] && o[t] <= c[t - 1] && c[t] >= o[t - 1] && bodyT > body1) {
        row[3] = 1.0;
      } else if (c[t - 1] > o[t - 1] && c[t] < o[t] && o[t] >= c[t - 1] && c[t] <= o[t - 1] && bodyT > body1) {
        row[3] = -1.0;
      }

      if (
        c[t - 1] < o[t - 1] &&
        c[t] > o[t] &&
        Math.min(o[t], c[t]) >= c[t - 1] &&
        Math.max(o[t], c[t]) <= o[t - 1] &&
        body1 > bodyT
      ) {
        row[4] = 1.0;
      } else if (
        c[t - 1] > o[t - 1] &&
        c[t] < o[t] &&
        Math.min(o[t], c[t]) >= o[t - 1] &&
        Math.max(o[t], c[t]) <= c[t - 1] &&
        body1 > bodyT
      ) {
        row[4] = -1.0;
      }

      const mid1 = 0.5 * (o[t - 1] + c[t - 1]);
      if (
        c[t - 1] < o[t - 1] &&
        body1 > 0.4 * rng1 &&
        c[t] > o[t] &&
        o[t] <= l[t - 1] &&
        c[t] > mid1 &&
        c[t] < o[t - 1]
      ) {
        row[6] = 1.0;
      } else if (
        c[t - 1] > o[t - 1] &&
        body1 > 0.4 * rng1 &&
        c[t] < o[t] &&
        o[t] >= h[t - 1] &&
        c[t] < mid1 &&
        c[t] > o[t - 1]
      ) {
        row[6] = -1.0;
      }

      if (Math.abs(l[t] - l[t - 1]) <= 0.2 * atr && c[t - 1] < o[t - 1] && c[t] > o[t]) {
        row[7] = 1.0;
      } else if (Math.abs(h[t] - h[t - 1]) <= 0.2 * atr && c[t - 1] > o[t - 1] && c[t] < o[t]) {
        row[7] = -1.0;
      }
    }

    // 3-bar candlestick patterns
    if (t >= 2) {
      const b0 = c[t - 2] - o[t - 2];
      const b1 = Math.abs(c[t - 1] - o[t - 1]);
      const b2 = c[t] - o[t];
      const r0 = Math.max(h[t - 2] - l[t - 2], 1e-6);
      const r1 = Math.max(h[t - 1] - l[t - 1], 1e-6);
      const mid0 = 0.5 * (o[t - 2] + c[t - 2]);

      if (b0 < -0.45 * r0 && b1 <= 0.35 * r1 && b2 > 0.4 * rngT && c[t] >= mid0) {
        row[8] = 1.0;
      } else if (b0 > 0.45 * r0 && b1 <= 0.35 * r1 && b2 < -0.4 * rngT && c[t] <= mid0) {
        row[8] = -1.0;
      }

      if (
        c[t - 2] > o[t - 2] &&
        c[t - 1] > o[t - 1] &&
        c[t] > o[t] &&
        c[t] > c[t - 1] &&
        c[t - 1] > c[t - 2] &&
        Math.min(Math.abs(b0), Math.abs(c[t - 1] - o[t - 1]), bodyT) > 0.35 * atr
      ) {
        row[9] = 1.0;
      } else if (
        c[t - 2] < o[t - 2] &&
        c[t - 1] < o[t - 1] &&
        c[t] < o[t] &&
        c[t] < c[t - 1] &&
        c[t - 1] < c[t - 2] &&
        Math.min(Math.abs(b0), Math.abs(c[t - 1] - o[t - 1]), bodyT) > 0.35 * atr
      ) {
        row[9] = -1.0;
      }
    }

    row[21] = Math.min(3.0, atr5[t] / atr20[t]);

    const recHi = confirmedHi.filter((idx) => t - idx <= 65);
    const recLo = confirmedLo.filter((idx) => t - idx <= 65);

    // Double Bottom / Double Top
    if (recLo.length >= 2) {
      const p1 = recLo[recLo.length - 2];
      const p2 = recLo[recLo.length - 1];
      if (p2 - p1 >= 4 && Math.abs(l[p2] - l[p1]) <= 0.9 * atr) {
        const neckline = maxRange(h, p1, p2 + 1);
        if (neckline - Math.min(l[p1], l[p2]) >= 1.2 * atr) {
          if (c[t] > neckline) row[10] = 1.0;
          else if (c[t] > l[p2] && t - p2 <= 10) row[10] = 0.6;
        }
      }
    }
    if (recHi.length >= 2 && row[10] === 0) {
      const p1 = recHi[recHi.length - 2];
      const p2 = recHi[recHi.length - 1];
      if (p2 - p1 >= 4 && Math.abs(h[p2] - h[p1]) <= 0.9 * atr) {
        const neckline = minRange(l, p1, p2 + 1);
        if (Math.max(h[p1], h[p2]) - neckline >= 1.2 * atr) {
          if (c[t] < neckline) row[10] = -1.0;
          else if (c[t] < h[p2] && t - p2 <= 10) row[10] = -0.6;
        }
      }
    }

    // Triple Bottom / Triple Top
    if (recLo.length >= 3) {
      const a = recLo[recLo.length - 3];
      const bi = recLo[recLo.length - 2];
      const d = recLo[recLo.length - 1];
      const loSpan = Math.max(l[a], l[bi], l[d]) - Math.min(l[a], l[bi], l[d]);
      if (d - a >= 8 && loSpan <= 1.1 * atr && t - d <= 12) row[12] = 1.0;
    }
    if (recHi.length >= 3 && row[12] === 0) {
      const a = recHi[recHi.length - 3];
      const bi = recHi[recHi.length - 2];
      const d = recHi[recHi.length - 1];
      const hiSpan = Math.max(h[a], h[bi], h[d]) - Math.min(h[a], h[bi], h[d]);
      if (d - a >= 8 && hiSpan <= 1.1 * atr && t - d <= 12) row[12] = -1.0;
    }

    // Head & Shoulders / Inverse H&S
    if (recHi.length >= 3) {
      const ls = recHi[recHi.length - 3];
      const hd = recHi[recHi.length - 2];
      const rs = recHi[recHi.length - 1];
      if (
        h[hd] > h[ls] + 0.4 * atr &&
        h[hd] > h[rs] + 0.4 * atr &&
        Math.abs(h[ls] - h[rs]) <= 1.2 * atr
      ) {
        const nlL = minRange(l, ls, hd + 1);
        const nlR = minRange(l, hd, rs + 1);
        const neck = 0.5 * (nlL + nlR);
        row[11] = c[t] <= neck ? -1.0 : t - rs <= 10 ? -0.65 : 0;
      }
    }
    if (recLo.length >= 3 && row[11] === 0) {
      const ls = recLo[recLo.length - 3];
      const hd = recLo[recLo.length - 2];
      const rs = recLo[recLo.length - 1];
      if (
        l[hd] < l[ls] - 0.4 * atr &&
        l[hd] < l[rs] - 0.4 * atr &&
        Math.abs(l[ls] - l[rs]) <= 1.2 * atr
      ) {
        const nlL = maxRange(h, ls, hd + 1);
        const nlR = maxRange(h, hd, rs + 1);
        const neck = 0.5 * (nlL + nlR);
        row[11] = c[t] >= neck ? 1.0 : t - rs <= 10 ? 0.65 : 0;
      }
    }

    // Triangles, Wedges, HH-HL Structure
    if (recHi.length >= 2 && recLo.length >= 2) {
      const sh = recHi.slice(-4);
      const sl = recLo.slice(-4);
      const sHi = linSlope(
        sh,
        sh.map((x) => h[x] / atr)
      );
      const sLo = linSlope(
        sl,
        sl.map((x) => l[x] / atr)
      );
      const flatTol = 0.04;
      const converging = sLo > sHi + 0.02;

      if (Math.abs(sHi) <= flatTol && sLo > flatTol) {
        row[13] = 1.0;
      } else if (Math.abs(sLo) <= flatTol && sHi < -flatTol) {
        row[13] = -1.0;
      } else if (sHi < -flatTol && sLo > flatTol) {
        const lastRes = h[recHi[recHi.length - 1]];
        const lastSup = l[recLo[recLo.length - 1]];
        row[13] = c[t] > lastRes ? 0.8 : c[t] < lastSup ? -0.8 : 0.5;
      }

      if (converging) {
        if (sHi < -flatTol && sLo < -flatTol) row[14] = 1.0;
        else if (sHi > flatTol && sLo > flatTol && Math.abs(sHi) < Math.abs(sLo)) row[14] = -1.0;
      }

      const hh = h[recHi[recHi.length - 1]] > h[recHi[recHi.length - 2]];
      const hlUp = l[recLo[recLo.length - 1]] > l[recLo[recLo.length - 2]];
      const lh = h[recHi[recHi.length - 1]] < h[recHi[recHi.length - 2]];
      const ll = l[recLo[recLo.length - 1]] < l[recLo[recLo.length - 2]];
      if (hh && hlUp) row[19] = 1.0;
      else if (lh && ll) row[19] = -1.0;
    }

    // Flag & Pennant
    if (t >= 15) {
      const poleRet = c[t - 6] - c[t - 12];
      const poleAbs = Math.abs(poleRet);
      const consHi = maxRange(h, t - 5, t + 1);
      const consLo = minRange(l, t - 5, t + 1);
      const consSpan = consHi - consLo;
      if (poleAbs >= 2.2 * atr && consSpan <= 0.45 * poleAbs) {
        if (poleRet > 0 && consLo >= c[t - 6] - 0.38 * poleAbs) {
          row[15] = c[t] >= consHi - 0.25 * consSpan ? 1.0 : 0.65;
        } else if (poleRet < 0 && consHi <= c[t - 6] + 0.38 * poleAbs) {
          row[15] = c[t] <= consLo + 0.25 * consSpan ? -1.0 : -0.65;
        }
      }
    }

    // Cup & Handle
    if (t >= 30) {
      const leftRim = maxRange(h, t - 30, t - 20);
      const cupBot = minRange(l, t - 22, t - 8);
      const rightRim = maxRange(h, t - 10, t - 3);
      const depth = Math.min(leftRim, rightRim) - cupBot;
      if (
        depth >= 2.5 * atr &&
        Math.abs(leftRim - rightRim) <= 1.1 * atr &&
        minRange(l, t - 5, t + 1) >= rightRim - 0.42 * depth &&
        c[t] >= rightRim - 0.35 * depth
      ) {
        row[16] = c[t] > rightRim ? 1.0 : 0.7;
      }
    }

    // Channel Breakout & False Breakout (Traps)
    if (t >= 20) {
      const prevRes = maxRange(h, t - 20, t);
      const prevSup = minRange(l, t - 20, t);
      if (c[t] > prevRes) row[17] = 1.0;
      else if (c[t] < prevSup) row[17] = -1.0;

      if (h[t] > prevRes && c[t] < prevRes) row[18] = -1.0;
      else if (l[t] < prevSup && c[t] > prevSup) row[18] = 1.0;
    }

    // Swing RSI Divergence
    if (recLo.length >= 2) {
      const a = recLo[recLo.length - 2];
      const bi = recLo[recLo.length - 1];
      if (bi - a >= 4 && l[bi] < l[a] && rsi[bi] > rsi[a] + 2.0 && t - bi <= 10) {
        row[20] = 1.0;
      }
    }
    if (recHi.length >= 2 && row[20] === 0) {
      const a = recHi[recHi.length - 2];
      const bi = recHi[recHi.length - 1];
      if (bi - a >= 4 && h[bi] > h[a] && rsi[bi] < rsi[a] - 2.0 && t - bi <= 10) {
        row[20] = -1.0;
      }
    }
  }

  return out;
}

const PATTERN_CATALOG: Array<[number, string, 'CANDLESTICK' | 'STRUCTURAL', string, string]> = [
  [0, 'Doji', 'CANDLESTICK', 'Indecision candle — potential pause/inflection', 'Doji'],
  [1, 'Hammer / Pinbar', 'CANDLESTICK', 'Long rejection lower shadow at trailing swing', 'Shooting Star / Rejection wick'],
  [2, 'Bullish Marubozu', 'CANDLESTICK', 'Strong full-body upward candle', 'Bearish Marubozu'],
  [3, 'Bullish Engulfing', 'CANDLESTICK', '2-bar bullish reversal engulfing prior body', 'Bearish Engulfing'],
  [4, 'Bullish Harami', 'CANDLESTICK', 'Contraction bar inside prior bearish range', 'Bearish Harami'],
  [5, 'Inside Bar (Coil)', 'CANDLESTICK', 'Volatility contraction inside prior bar range', 'Inside Bar (Coil)'],
  [6, 'Piercing Line', 'CANDLESTICK', '2-bar bullish close above midpoint of prior red bar', 'Dark Cloud Cover'],
  [7, 'Tweezer Bottom', 'CANDLESTICK', 'Double bar rejection off identical support low', 'Tweezer Top'],
  [8, 'Morning Star', 'CANDLESTICK', '3-bar bullish exhaustion reversal', 'Evening Star'],
  [9, 'Three White Soldiers', 'CANDLESTICK', '3-bar persistent upward progression', 'Three Black Crows'],
  [10, 'Double Bottom (W)', 'STRUCTURAL', 'Twin trailing lows with intervening neckline', 'Double Top (M)'],
  [11, 'Inverse Head & Shoulders', 'STRUCTURAL', '3-trough bottom formation below neckline', 'Head & Shoulders'],
  [12, 'Triple Bottom', 'STRUCTURAL', '3-test support base holding within ATR band', 'Triple Top'],
  [13, 'Ascending / Symmetrical Triangle', 'STRUCTURAL', 'Converging highs & rising swing lows', 'Descending Triangle'],
  [14, 'Falling Wedge', 'STRUCTURAL', 'Converging downward channel favoring upward break', 'Rising Wedge'],
  [15, 'Bull Flag / Pennant', 'STRUCTURAL', 'Impulse advance followed by tight consolidation', 'Bear Flag / Pennant'],
  [16, 'Cup & Handle', 'STRUCTURAL', 'Rounded trailing base + shallow right handle', 'Cup & Handle'],
  [17, '20-Bar Resistance Breakout', 'STRUCTURAL', 'Close broke above trailing 20-bar high', '20-Bar Support Breakdown'],
  [18, 'Bear Trap (Reclaimed Support)', 'STRUCTURAL', 'Swept 20-bar low and rejected sharply back above', 'Bull Trap (Rejected High)'],
  [19, 'HH-HL Uptrend Structure', 'STRUCTURAL', 'Confirmed higher swing highs & higher swing lows', 'LH-LL Downtrend Structure'],
  [20, 'Bullish RSI Divergence', 'STRUCTURAL', 'Lower price swing low paired with higher RSI low', 'Bearish RSI Divergence'],
];

export function summarizeActiveChartPatterns(bars: PatternOhlcBar[], lookbackBars = 8): ActiveChartPatternOut[] {
  const mat = computeChartPatternMatrix(bars);
  if (mat.length === 0) return [];
  const n = mat.length;
  const start = Math.max(0, n - lookbackBars);
  const found = new Map<string, ActiveChartPatternOut>();

  for (let t = n - 1; t >= start; t--) {
    const rawTime = bars[t].time;
    const ts =
      typeof rawTime === 'number'
        ? new Date(rawTime * 1000).toISOString()
        : String(rawTime);

    for (const [colIdx, posName, cat, posDesc, negName] of PATTERN_CATALOG) {
      const val = mat[t][colIdx];
      if (Math.abs(val) < 0.25) continue;
      let bias: 'BULLISH' | 'BEARISH' | 'NEUTRAL';
      let name: string;
      let desc: string;
      if (colIdx === 0 || colIdx === 5) {
        bias = 'NEUTRAL';
        name = posName;
        desc = posDesc;
      } else if (val > 0) {
        bias = 'BULLISH';
        name = posName;
        desc = posDesc;
      } else {
        bias = 'BEARISH';
        name = negName;
        desc = `${negName} confirmed on trailing causal bars`;
      }

      if (!found.has(name)) {
        found.set(name, {
          name,
          feature: CHART_PATTERN_FEATURE_NAMES[colIdx],
          category: cat,
          bias,
          strength: +Math.min(1.0, Math.abs(val)).toFixed(2),
          bar_index: t,
          timestamp: ts,
          description: desc,
        });
      }
    }
  }
  return Array.from(found.values());
}
