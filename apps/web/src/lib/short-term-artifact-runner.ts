import shortTermBundleRaw from '@/lib/short-term-artifact.json';
import { computeChartPatternMatrix } from '@/lib/chart-patterns';
import type { OhlcBar } from '@/lib/fno-vercel-engine';

export type ShortTermHorizon = '15m' | '30m' | '60m';

interface TreeNode {
  f?: number;
  t?: number;
  op?: string;
  dl?: boolean;
  l?: TreeNode;
  r?: TreeNode;
  v?: number;
}

interface CalMetricsJson {
  sample_count: number;
  directional_accuracy: number;
  brier_score: number;
  log_loss: number;
  ece: number;
  suspected_leakage: boolean;
  calibration_degraded: boolean;
}

interface HorizonArtifactJson {
  horizon: ShortTermHorizon;
  model_version: string;
  holding_label: string;
  bar_interval: '15m' | '60m';
  bars_ahead: number;
  annual_periods: number;
  flat_threshold_return: number;
  feature_names: string[];
  feature_schema_hash: string;
  scaler_mean: number[];
  scaler_std: number[];
  logreg: { coef: number[][]; intercept: number[] };
  lgbm_trees: TreeNode[];
  meta_logreg: { coef: number[][]; intercept: number[] };
  isotonic_knots: number[][][];
  ret_trees: TreeNode[];
  rng_trees: TreeNode[];
  feature_importances: Record<string, number>;
  promoted: boolean;
  status?: 'PROMOTED' | 'REJECTED' | 'DEGRADED' | 'INSUFFICIENT_EVIDENCE';
  skill_verdict?: 'VERIFIED_SKILL' | 'NO_SKILL' | 'INSUFFICIENT_SAMPLES';
  promotion_reason: string;
  evaluation_protocol_version?: string;
  bss?: number;
  bss_ci_low?: number;
  bss_ci_high?: number;
  n_oos?: number;
  n_eff?: number;
  folds_evaluated?: number;
  n_candidates_tried?: number;
  artifact_checksum?: string;
  warnings?: string[];
  fit_window?: Record<string, unknown>;
  holdout_evaluations?: Array<Record<string, unknown>>;
  non_flat_metrics?: Record<string, unknown>;
  per_class_ece?: Record<string, number>;
  trained_at_ist: string;
  data_window: {
    bars_total: number;
    labeled_samples: number;
    start_ist: string;
    end_ist: string;
    train_count: number;
    val_count: number;
    test_count: number;
    holdout_count: number;
  };
  metrics: {
    validation: CalMetricsJson;
    test: CalMetricsJson;
    holdout: CalMetricsJson;
    oos_evaluation?: Record<string, unknown>;
    benchmarks?: Record<string, CalMetricsJson>;
  };
}

interface ShortTermBundleJson {
  schema_version: string;
  feature_names: string[];
  feature_schema_hash: string;
  generated_at_ist: string;
  horizons: Record<ShortTermHorizon, HorizonArtifactJson>;
}

const SHORT_TERM_BUNDLE = shortTermBundleRaw as unknown as ShortTermBundleJson;

export function getShortTermArtifact(horizon: ShortTermHorizon): HorizonArtifactJson | null {
  return SHORT_TERM_BUNDLE?.horizons?.[horizon] ?? null;
}

export function getShortTermBundleProvenance(): {
  schema_version: string;
  feature_schema_hash: string;
  generated_at_ist: string;
} {
  return {
    schema_version: SHORT_TERM_BUNDLE?.schema_version ?? 'unknown',
    feature_schema_hash: SHORT_TERM_BUNDLE?.feature_schema_hash ?? 'unknown',
    generated_at_ist: SHORT_TERM_BUNDLE?.generated_at_ist ?? 'unknown',
  };
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function ewma(arr: number[], span: number): number[] {
  const k = 2 / (span + 1);
  const out = new Array<number>(arr.length);
  if (arr.length === 0) return out;
  out[0] = arr[0];
  for (let i = 1; i < arr.length; i++) {
    out[i] = arr[i] * k + out[i - 1] * (1 - k);
  }
  return out;
}

export interface ShortTermFeatureRow {
  idx: number;
  time: number;
  close: number;
  vector: number[];
  gkAnnualVol: number;
  regime: string;
  atr: number;
}

/**
 * Computes the exact 14 causal intraday features matching Python `compute_intraday_short_term_features`.
 */
export function computeShortTermFeatureRows(bars: OhlcBar[], annualPeriods: number): ShortTermFeatureRow[] {
  if (bars.length < 28) return [];
  const sorted = [...bars].sort((a, b) => a.time - b.time);
  const n = sorted.length;
  const closes = sorted.map((b) => b.close);
  const highs = sorted.map((b) => b.high);
  const lows = sorted.map((b) => b.low);
  const opens = sorted.map((b) => b.open);
  const vols = sorted.map((b) => (Number.isFinite(b.volume) ? b.volume : 0));

  const ema9 = ewma(closes, 9);
  const ema20 = ewma(closes, 20);
  const ema12 = ewma(closes, 12);
  const ema26 = ewma(closes, 26);
  const macdLine = ema12.map((v, i) => v - ema26[i]);
  const macdSig = ewma(macdLine, 9);

  // Wilder RSI(14) matching Python recurrence
  const rsi = new Array<number>(n).fill(50);
  let gainSum = 0;
  let lossSum = 0;
  for (let i = 1; i <= 14; i++) {
    const d = closes[i] - closes[i - 1];
    if (d >= 0) gainSum += d;
    else lossSum += -d;
  }
  let avgG = gainSum / 14;
  let avgL = lossSum / 14;
  rsi[14] = avgL === 0 ? 100 : 100 - 100 / (1 + avgG / avgL);
  for (let i = 15; i < n; i++) {
    const d = closes[i] - closes[i - 1];
    avgG = (avgG * 13 + (d > 0 ? d : 0)) / 14;
    avgL = (avgL * 13 + (d < 0 ? -d : 0)) / 14;
    rsi[i] = avgL === 0 ? 100 : 100 - 100 / (1 + avgG / avgL);
  }

  // Session VWAP grouped strictly by IST date (UTC + 19800s)
  const vwap = new Array<number>(n);
  const sinTod = new Array<number>(n);
  const cosTod = new Array<number>(n);
  let curDate = '';
  let cumVol = 0;
  let cumTpVol = 0;
  let cumTyp = 0;
  let cumCnt = 0;

  for (let i = 0; i < n; i++) {
    const istDateObj = new Date(sorted[i].time * 1000 + 19_800_000);
    const istDate = istDateObj.toISOString().slice(0, 10);
    if (istDate !== curDate) {
      curDate = istDate;
      cumVol = 0;
      cumTpVol = 0;
      cumTyp = 0;
      cumCnt = 0;
    }
    const typ = (highs[i] + lows[i] + closes[i]) / 3;
    cumVol += vols[i];
    cumTpVol += typ * vols[i];
    cumTyp += typ;
    cumCnt += 1;
    vwap[i] = cumVol > 0 ? cumTpVol / Math.max(cumVol, 1e-9) : cumTyp / cumCnt;

    const mins = istDateObj.getUTCHours() * 60 + istDateObj.getUTCMinutes();
    const minsOpen = clamp(mins - (9 * 60 + 15), 0, 375);
    const angle = 2 * Math.PI * (minsOpen / 375);
    sinTod[i] = Math.sin(angle);
    cosTod[i] = Math.cos(angle);
  }

  const tr = sorted.map((b, i) => {
    const prevC = i === 0 ? b.close : sorted[i - 1].close;
    return Math.max(b.high - b.low, Math.abs(b.high - prevC), Math.abs(b.low - prevC));
  });

  const gkBar = sorted.map((b) => {
    const hl = Math.log(Math.max(b.high, 1e-6) / Math.max(b.low, 1e-6));
    const co = Math.log(Math.max(b.close, 1e-6) / Math.max(b.open, 1e-6));
    return Math.max(0, 0.5 * hl * hl - (2 * Math.LN2 - 1) * co * co);
  });

  const patMatrix = computeChartPatternMatrix(sorted);

  const rows: ShortTermFeatureRow[] = [];
  for (let i = 26; i < n; i++) {
    const c = closes[i];
    const ret1 = Math.log(Math.max(c, 1e-6) / Math.max(closes[i - 1], 1e-6)) * 100;
    const ret3 = Math.log(Math.max(c, 1e-6) / Math.max(closes[i - 3], 1e-6)) * 100;
    const ret6 = Math.log(Math.max(c, 1e-6) / Math.max(closes[i - 6], 1e-6)) * 100;
    const emaGap9 = ((c - ema9[i]) / Math.max(ema9[i], 1e-6)) * 100;
    const emaGap20 = ((c - ema20[i]) / Math.max(ema20[i], 1e-6)) * 100;
    const vwapGap = ((c - vwap[i]) / Math.max(vwap[i], 1e-6)) * 100;
    const rsiZ = (rsi[i] - 50) / 20;
    const macdHistPct = ((macdLine[i] - macdSig[i]) / Math.max(c, 1e-6)) * 100;

    let trSum = 0;
    const trStart = Math.max(0, i - 13);
    for (let j = trStart; j <= i; j++) trSum += tr[j];
    const atr = trSum / (i - trStart + 1);
    const atrPct = (atr / Math.max(c, 1e-6)) * 100;

    const bbSlice = closes.slice(i - 19, i + 1);
    const bbMean = bbSlice.reduce((s, v) => s + v, 0) / 20;
    const bbVar = bbSlice.reduce((s, v) => s + (v - bbMean) ** 2, 0) / 20;
    const bbStd = Math.max(Math.sqrt(Math.max(0, bbVar)), 1e-6);
    const bbPos = clamp((c - bbMean) / (2 * bbStd), -3, 3);

    let gkSum = 0;
    for (let j = i - 19; j <= i; j++) gkSum += gkBar[j];
    const gkAnn = Math.sqrt(Math.max((gkSum / 20) * annualPeriods, 1e-8));
    const gkVolPct = gkAnn * 100;

    const bodyRatio = clamp((c - opens[i]) / Math.max(highs[i] - lows[i], 1e-6), -1, 1);

    const regime =
      gkAnn > 0.22
        ? 'HIGH_VOLATILITY'
        : emaGap20 > 0.4
          ? 'BULLISH_TRENDING'
          : emaGap20 < -0.4
            ? 'BEARISH_TRENDING'
            : 'SIDEWAYS';

    rows.push({
      idx: i,
      time: sorted[i].time,
      close: c,
      vector: [
        ret1,
        ret3,
        ret6,
        emaGap9,
        emaGap20,
        vwapGap,
        rsiZ,
        macdHistPct,
        atrPct,
        bbPos,
        gkVolPct,
        bodyRatio,
        sinTod[i],
        cosTod[i],
        ...(patMatrix[i] ?? []),
      ],
      gkAnnualVol: gkAnn,
      regime,
      atr,
    });
  }

  return rows;
}

function evalTree(node: TreeNode, x: number[]): number {
  let cur: TreeNode = node;
  while (cur.f !== undefined) {
    const val = x[cur.f];
    const thresh = cur.t ?? 0;
    const goLeft = !Number.isFinite(val)
      ? Boolean(cur.dl)
      : cur.op === '<='
        ? val <= thresh
        : val < thresh;
    cur = (goLeft ? cur.l : cur.r) ?? cur;
  }
  return cur.v ?? 0;
}

function evalLogReg(lr: { coef: number[][]; intercept: number[] }, x: number[]): [number, number, number] {
  const logits = [0, 1, 2].map((c) => {
    let s = lr.intercept[c] ?? 0;
    const row = lr.coef[c] ?? [];
    for (let j = 0; j < row.length; j++) s += row[j] * x[j];
    return s;
  });
  const m = Math.max(logits[0], logits[1], logits[2]);
  const e = logits.map((v) => Math.exp(v - m));
  const sum = e[0] + e[1] + e[2] || 1;
  return [e[0] / sum, e[1] / sum, e[2] / sum];
}

function evalLgbmMulticlass(trees: TreeNode[], x: number[]): [number, number, number] {
  const raw = [0, 0, 0];
  for (let i = 0; i < trees.length; i++) {
    raw[i % 3] += evalTree(trees[i], x);
  }
  const m = Math.max(raw[0], raw[1], raw[2]);
  const e = raw.map((v) => Math.exp(v - m));
  const sum = e[0] + e[1] + e[2] || 1;
  return [e[0] / sum, e[1] / sum, e[2] / sum];
}

function evalTreesReg(trees: TreeNode[], x: number[]): number {
  let s = 0;
  for (let i = 0; i < trees.length; i++) s += evalTree(trees[i], x);
  return s;
}

function interp1d(knots: number[][], x: number): number {
  if (knots.length === 0) return x;
  if (x <= knots[0][0]) return knots[0][1];
  const last = knots[knots.length - 1];
  if (x >= last[0]) return last[1];
  for (let i = 0; i < knots.length - 1; i++) {
    const [x0, y0] = knots[i];
    const [x1, y1] = knots[i + 1];
    if (x >= x0 && x <= x1) {
      if (x1 === x0) return y0;
      return y0 + ((x - x0) / (x1 - x0)) * (y1 - y0);
    }
  }
  return x;
}

export function predictVectorFromArtifact(
  art: HorizonArtifactJson,
  rawVector: number[]
): { probs: [number, number, number]; expectedReturn: number; expectedRangePct: number } {
  const xStd = rawVector.map((v, j) => {
    const m = art.scaler_mean[j] ?? 0;
    const s = Math.max(art.scaler_std[j] ?? 1, 1e-8);
    return clamp((v - m) / s, -5, 5);
  });

  const pLr = evalLogReg(art.logreg, xStd);
  const pLgb = evalLgbmMulticlass(art.lgbm_trees, xStd);
  const stacked = evalLogReg(art.meta_logreg, [...pLr, ...pLgb]);
  const cal = [0, 1, 2].map((c) => interp1d(art.isotonic_knots[c] ?? [], stacked[c]));
  const sum = Math.max(cal[0] + cal[1] + cal[2], 1e-9);
  const probs: [number, number, number] = [
    clamp(cal[0] / sum, 1e-4, 1 - 1e-4),
    clamp(cal[1] / sum, 1e-4, 1 - 1e-4),
    clamp(cal[2] / sum, 1e-4, 1 - 1e-4),
  ];

  const expectedReturn = evalTreesReg(art.ret_trees, xStd);
  const expectedRangePct = Math.max(0.0005, evalTreesReg(art.rng_trees, xStd));
  return { probs, expectedReturn, expectedRangePct };
}
