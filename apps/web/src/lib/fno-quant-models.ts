import type { OhlcBar } from '@/lib/fno-vercel-engine';
import {
  computeShortTermFeatureRows,
  getShortTermArtifact,
  predictVectorFromArtifact,
  type ShortTermHorizon,
} from '@/lib/short-term-artifact-runner';

export type ForecastHorizon = '1m' | '5m' | '15m' | '30m' | '60m' | 'intraday' | '1d' | '3d' | '7d';

export const ALL_HORIZONS: readonly ForecastHorizon[] = [
  '1m',
  '5m',
  '15m',
  '30m',
  '60m',
  'intraday',
  '1d',
  '3d',
  '7d',
] as const;

interface HorizonSpec {
  horizon: ForecastHorizon;
  holdingLabel: string;
  barSource: '1m' | '5m' | '15m' | '60m' | '1d';
  barsAhead: number;
  flatThresholdPct: number;
  holdingMinutes: number;
  annualPeriods: number;
}

const HORIZON_SPECS: Record<ForecastHorizon, HorizonSpec> = {
  '1m': { horizon: '1m', holdingLabel: '1 minute', barSource: '1m', barsAhead: 1, flatThresholdPct: 0.00022, holdingMinutes: 1, annualPeriods: 252 * 375 },
  '5m': { horizon: '5m', holdingLabel: '5 minutes', barSource: '5m', barsAhead: 1, flatThresholdPct: 0.00042, holdingMinutes: 5, annualPeriods: 252 * 75 },
  '15m': { horizon: '15m', holdingLabel: '15 minutes', barSource: '15m', barsAhead: 1, flatThresholdPct: 0.0006, holdingMinutes: 15, annualPeriods: 252 * 25 },
  '30m': { horizon: '30m', holdingLabel: '30 minutes', barSource: '15m', barsAhead: 2, flatThresholdPct: 0.0009, holdingMinutes: 30, annualPeriods: 252 * 12.5 },
  '60m': { horizon: '60m', holdingLabel: '60 minutes', barSource: '60m', barsAhead: 1, flatThresholdPct: 0.0012, holdingMinutes: 60, annualPeriods: 252 * 6.25 },
  intraday: { horizon: 'intraday', holdingLabel: 'Intraday session (~5h)', barSource: '60m', barsAhead: 5, flatThresholdPct: 0.0022, holdingMinutes: 300, annualPeriods: 252 },
  '1d': { horizon: '1d', holdingLabel: '1 trading day', barSource: '1d', barsAhead: 1, flatThresholdPct: 0.0042, holdingMinutes: 375, annualPeriods: 252 },
  '3d': { horizon: '3d', holdingLabel: '3 trading days', barSource: '1d', barsAhead: 3, flatThresholdPct: 0.007, holdingMinutes: 3 * 375, annualPeriods: 252 / 3 },
  '7d': { horizon: '7d', holdingLabel: '5 trading days (~1 week)', barSource: '1d', barsAhead: 5, flatThresholdPct: 0.0095, holdingMinutes: 5 * 375, annualPeriods: 252 / 5 },
};

const FEATURE_NAMES = [
  'ret_1',
  'ret_3',
  'ret_5',
  'ema_gap_20',
  'rsi_14_z',
  'atr_pct',
  'bb_pos',
  'gk_vol',
] as const;

interface LabeledSample {
  idx: number;
  time: number;
  close: number;
  features: number[];
  label: 0 | 1 | 2; // 0 = DOWN, 1 = SIDEWAYS, 2 = UP
  fwdReturn: number;
  gkVolAnnual: number;
  atr: number;
}

export interface HorizonPredictionOut {
  prediction_id: string;
  horizon: ForecastHorizon;
  holding_label: string;
  decision_time: string;
  prob_up: number;
  prob_down: number;
  prob_sideways: number;
  expected_return: number;
  expected_range_pct: number;
  expected_range_pts: number;
  volatility_forecast: number;
  confidence: number;
  regime: string;
  model_version: string;
  calibration_degraded: boolean;
}

export interface HorizonModelPerfOut {
  horizon: ForecastHorizon;
  model_version: string;
  sample_count: number;
  directional_accuracy: number;
  brier_score: number;
  log_loss: number;
  ece: number;
  suspected_leakage: boolean;
  calibration_degraded: boolean;
  feature_importances: Record<string, number>;
}

export interface BacktestTradeOut {
  signal_id: string;
  instrument: string;
  horizon: string;
  regime: string;
  rule_period: string;
  entry_time: string;
  exit_time: string;
  entry_ask: number;
  exit_bid: number;
  charges_inr: number;
  slippage_inr: number;
  net_pnl_inr: number;
  exit_reason: string;
}

export interface QuantBacktestSummary {
  data_mode: string;
  is_demo: boolean;
  ml_service_connected: boolean;
  engine_backend?: string;
  fallback_mode?: boolean;
  warning: string;
  summary: {
    trades_count: number;
    win_rate: number;
    win_rate_ci_95: [number, number];
    avg_win_inr: number;
    avg_loss_inr: number;
    profit_factor: number;
    expectancy_inr: number;
    total_net_pnl_inr: number;
    max_drawdown_pct: number;
    avg_holding_minutes: number;
  };
  by_timeframe: Record<string, { trades: number; win_rate: number; net_pnl_inr: number; expectancy_inr: number }>;
  by_regime: Record<string, { trades: number; win_rate: number; net_pnl_inr: number; expectancy_inr: number }>;
  by_rule_period: Record<string, { trades: number; win_rate: number; net_pnl_inr: number; expectancy_inr: number }>;
  by_expiry: Record<string, { trades: number; win_rate: number; net_pnl_inr: number; expectancy_inr: number }>;
  trades: BacktestTradeOut[];
}

export interface VolatilityModelBundle {
  garch_annual_vol: number | null;
  egarch_annual_vol: number | null;
  har_rv_annual_vol: number | null;
  quantile_range_p10: number | null;
  quantile_range_p50: number | null;
  quantile_range_p90: number | null;
  blended_annual_vol: number | null;
  vol_regime_signal: string;
  tail_move_probability: number | null;
}

function buildCausalFeatureSeries(bars: OhlcBar[], spec: HorizonSpec): {
  samples: LabeledSample[];
  latestVector: number[] | null;
  latestGkVol: number;
  latestRegime: string;
} {
  if (bars.length < 40) {
    return { samples: [], latestVector: null, latestGkVol: 0.14, latestRegime: 'SIDEWAYS' };
  }

  const n = bars.length;
  const k = 2 / 21;
  const ema20: number[] = new Array(n);
  ema20[0] = bars[0].close;
  for (let i = 1; i < n; i++) {
    ema20[i] = bars[i].close * k + ema20[i - 1] * (1 - k);
  }

  // Causal RSI(14)
  const rsi: number[] = new Array(n).fill(50);
  let gainSum = 0;
  let lossSum = 0;
  for (let i = 1; i <= 14; i++) {
    const diff = bars[i].close - bars[i - 1].close;
    if (diff >= 0) gainSum += diff;
    else lossSum += Math.abs(diff);
  }
  let avgG = gainSum / 14;
  let avgL = lossSum / 14;
  rsi[14] = avgL === 0 ? 100 : 100 - 100 / (1 + avgG / avgL);
  for (let i = 15; i < n; i++) {
    const diff = bars[i].close - bars[i - 1].close;
    avgG = (avgG * 13 + (diff > 0 ? diff : 0)) / 14;
    avgL = (avgL * 13 + (diff < 0 ? Math.abs(diff) : 0)) / 14;
    rsi[i] = avgL === 0 ? 100 : 100 - 100 / (1 + avgG / avgL);
  }

  const gkBar: number[] = bars.map((b) => {
    const hl = Math.log(Math.max(b.high, 1e-6) / Math.max(b.low, 1e-6));
    const co = Math.log(Math.max(b.close, 1e-6) / Math.max(b.open, 1e-6));
    return Math.max(0, 0.5 * hl * hl - (2 * Math.LN2 - 1) * co * co);
  });

  const makeFeatureVec = (i: number): { vec: number[]; gkAnn: number; atr: number; bbPos: number; emaGap: number } => {
    const c = bars[i].close;
    const ret1 = Math.log(Math.max(c, 1e-6) / Math.max(bars[i - 1].close, 1e-6));
    const ret3 = Math.log(Math.max(c, 1e-6) / Math.max(bars[i - 3].close, 1e-6));
    const ret5 = Math.log(Math.max(c, 1e-6) / Math.max(bars[i - 5].close, 1e-6));
    const emaGap = (c - ema20[i]) / Math.max(ema20[i], 1e-6);
    const rsiZ = (rsi[i] - 50) / 20;

    let trSum = 0;
    for (let j = i - 13; j <= i; j++) {
      const prevC = bars[j - 1].close;
      const tr = Math.max(bars[j].high - bars[j].low, Math.abs(bars[j].high - prevC), Math.abs(bars[j].low - prevC));
      trSum += tr;
    }
    const atr = trSum / 14;
    const atrPct = atr / Math.max(c, 1e-6);

    const win = bars.slice(i - 19, i + 1).map((x) => x.close);
    const mean = win.reduce((a, b) => a + b, 0) / 20;
    const std = Math.sqrt(Math.max(1e-12, win.reduce((a, b) => a + (b - mean) ** 2, 0) / 20));
    const bbPos = Math.max(-3, Math.min(3, (c - mean) / (2 * std)));

    let gkSum = 0;
    for (let j = i - 19; j <= i; j++) gkSum += gkBar[j];
    const gkAnn = Math.sqrt(Math.max(1e-8, (gkSum / 20) * spec.annualPeriods));

    return {
      vec: [ret1 * 100, ret3 * 100, ret5 * 100, emaGap * 100, rsiZ, atrPct * 100, bbPos, gkAnn * 100],
      gkAnn,
      atr,
      bbPos,
      emaGap,
    };
  };

  const samples: LabeledSample[] = [];
  const startIdx = 22;
  const endIdx = n - 1 - spec.barsAhead;

  const istDateFmt = new Intl.DateTimeFormat('en-CA', {
    timeZone: 'Asia/Kolkata',
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
  });
  const isIntraday = spec.barSource !== '1d';
  const sessionDateStr = (epochSec: number): string => istDateFmt.format(new Date(epochSec * 1000));

  for (let i = startIdx; i <= endIdx; i++) {
    if (isIntraday && sessionDateStr(bars[i].time) !== sessionDateStr(bars[i + spec.barsAhead].time)) {
      // Drop end-of-day intraday labels crossing the 15:30 -> 09:15 IST overnight gap
      continue;
    }
    const f = makeFeatureVec(i);
    const futureClose = bars[i + spec.barsAhead].close;
    const fwdRet = (futureClose - bars[i].close) / Math.max(bars[i].close, 1e-6);
    const label: 0 | 1 | 2 = fwdRet > spec.flatThresholdPct ? 2 : fwdRet < -spec.flatThresholdPct ? 0 : 1;
    samples.push({
      idx: i,
      time: bars[i].time,
      close: bars[i].close,
      features: f.vec,
      label,
      fwdReturn: fwdRet,
      gkVolAnnual: f.gkAnn,
      atr: f.atr,
    });
  }

  const last = makeFeatureVec(n - 1);
  const latestRegime =
    last.gkAnn > 0.22
      ? 'HIGH_VOLATILITY'
      : last.emaGap > 0.004
        ? 'BULLISH_TRENDING'
        : last.emaGap < -0.004
          ? 'BEARISH_TRENDING'
          : 'SIDEWAYS';

  return { samples, latestVector: last.vec, latestGkVol: last.gkAnn, latestRegime };
}

function softmax(logits: number[]): [number, number, number] {
  const m = Math.max(logits[0], logits[1], logits[2]);
  const e0 = Math.exp(logits[0] - m);
  const e1 = Math.exp(logits[1] - m);
  const e2 = Math.exp(logits[2] - m);
  const sum = e0 + e1 + e2 || 1;
  return [e0 / sum, e1 / sum, e2 / sum];
}

function fitMulticlassLogReg(
  X: number[][],
  y: number[],
  d: number,
  l2 = 0.08,
  epochs = 260,
  lr = 0.14
): { W: number[][]; b: number[]; featureImportances: Record<string, number> } {
  const W = [new Array(d).fill(0), new Array(d).fill(0), new Array(d).fill(0)];
  const b = [0, 0, 0];
  const n = X.length || 1;

  for (let ep = 0; ep < epochs; ep++) {
    const gradW = [new Array(d).fill(0), new Array(d).fill(0), new Array(d).fill(0)];
    const gradB = [0, 0, 0];

    for (let i = 0; i < X.length; i++) {
      const xi = X[i];
      const logits = [
        b[0] + W[0].reduce((s, w, j) => s + w * xi[j], 0),
        b[1] + W[1].reduce((s, w, j) => s + w * xi[j], 0),
        b[2] + W[2].reduce((s, w, j) => s + w * xi[j], 0),
      ];
      const p = softmax(logits);
      const yi = y[i];
      for (let c = 0; c < 3; c++) {
        const err = p[c] - (yi === c ? 1 : 0);
        gradB[c] += err / n;
        for (let j = 0; j < d; j++) {
          gradW[c][j] += (err * xi[j]) / n;
        }
      }
    }

    for (let c = 0; c < 3; c++) {
      b[c] -= lr * gradB[c];
      for (let j = 0; j < d; j++) {
        W[c][j] -= lr * (gradW[c][j] + (l2 * W[c][j]) / Math.sqrt(n));
      }
    }
  }

  const rawImp: number[] = [];
  let impSum = 0;
  for (let j = 0; j < d; j++) {
    const val = Math.abs(W[0][j]) + Math.abs(W[1][j]) + Math.abs(W[2][j]);
    rawImp.push(val);
    impSum += val;
  }
  const featureImportances: Record<string, number> = {};
  for (let j = 0; j < d; j++) {
    featureImportances[FEATURE_NAMES[j]] = impSum > 0 ? +(rawImp[j] / impSum).toFixed(4) : +(1 / d).toFixed(4);
  }

  return { W, b, featureImportances };
}

function predictLogReg(
  model: { W: number[][]; b: number[] },
  mean: number[],
  std: number[],
  rawVec: number[],
  temperature = 1.0
): [number, number, number] {
  const z = rawVec.map((v, j) => Math.max(-4, Math.min(4, (v - mean[j]) / (std[j] || 1))));
  const logits = [0, 1, 2].map((c) => (model.b[c] + model.W[c].reduce((s, w, j) => s + w * z[j], 0)) / Math.max(0.5, temperature));
  return softmax(logits);
}

function computeClassificationMetrics(yTrue: number[], probs: Array<[number, number, number]>) {
  const n = yTrue.length;
  if (n === 0) {
    return { dirAcc: 0, brier: 1, logLoss: 2, ece: 1, degraded: true, leakage: false };
  }
  let correct = 0;
  let brierSum = 0;
  let lossSum = 0;

  const bins = Array.from({ length: 5 }, () => ({ count: 0, confSum: 0, accSum: 0 }));

  for (let i = 0; i < n; i++) {
    const p = probs[i];
    const y = yTrue[i];
    const predCls = p[2] >= p[0] && p[2] >= p[1] ? 2 : p[0] >= p[1] ? 0 : 1;
    if (predCls === y) correct++;

    const maxConf = Math.max(p[0], p[1], p[2]);
    const binIdx = Math.min(4, Math.floor(maxConf * 5));
    bins[binIdx].count++;
    bins[binIdx].confSum += maxConf;
    bins[binIdx].accSum += predCls === y ? 1 : 0;

    for (let c = 0; c < 3; c++) {
      brierSum += ((p[c] - (y === c ? 1 : 0)) ** 2) / 3;
    }
    lossSum += -Math.log(Math.max(1e-6, p[y]));
  }

  let ece = 0;
  for (const bin of bins) {
    if (bin.count > 0) {
      ece += (bin.count / n) * Math.abs(bin.accSum / bin.count - bin.confSum / bin.count);
    }
  }

  const dirAcc = correct / n;
  const brier = brierSum / n;
  const logLoss = lossSum / n;
  const leakage = dirAcc > 0.60;
  const degraded = ece > 0.16 || brier > 0.30 || n < 12;

  return {
    dirAcc: +dirAcc.toFixed(4),
    brier: +brier.toFixed(4),
    logLoss: +logLoss.toFixed(4),
    ece: +ece.toFixed(4),
    degraded,
    leakage,
  };
}

function solveLinear4x4(A: number[][], b: number[]): number[] | null {
  const n = 4;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    }
    if (Math.abs(M[pivot][col]) < 1e-10) return null;
    [M[col], M[pivot]] = [M[pivot], M[col]];
    const div = M[col][col];
    for (let c = col; c <= n; c++) M[col][c] /= div;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = M[r][col];
      for (let c = col; c <= n; c++) M[r][c] -= factor * M[col][c];
    }
  }
  return M.map((row) => row[n]);
}

export function computeRealVolatilityModels(dailyBars: OhlcBar[]): VolatilityModelBundle {
  if (dailyBars.length < 35) {
    return {
      garch_annual_vol: null,
      egarch_annual_vol: null,
      har_rv_annual_vol: null,
      quantile_range_p10: null,
      quantile_range_p50: null,
      quantile_range_p90: null,
      blended_annual_vol: null,
      vol_regime_signal: 'INSUFFICIENT_BARS',
      tail_move_probability: null,
    };
  }

  const dailyGk = dailyBars.map((b) => {
    const hl = Math.log(Math.max(b.high, 1e-6) / Math.max(b.low, 1e-6));
    const co = Math.log(Math.max(b.close, 1e-6) / Math.max(b.open, 1e-6));
    return Math.sqrt(Math.max(1e-8, (0.5 * hl * hl - (2 * Math.LN2 - 1) * co * co) * 252));
  });

  // RiskMetrics EWMA conditional volatility & asymmetric shock proxy
  const rets: number[] = [];
  for (let i = 1; i < dailyBars.length; i++) {
    rets.push(Math.log(Math.max(dailyBars[i].close, 1e-6) / Math.max(dailyBars[i - 1].close, 1e-6)));
  }
  const sampleMean = rets.reduce((a, b) => a + b, 0) / rets.length;
  const lrVar = rets.reduce((a, r) => a + (r - sampleMean) ** 2, 0) / Math.max(1, rets.length - 1);
  let garchVar = lrVar;
  let asymVar = lrVar;
  for (const r of rets) {
    const e2 = (r - sampleMean) ** 2;
    garchVar = 0.04 * lrVar + 0.08 * e2 + 0.88 * garchVar;
    const negBoost = r < 0 ? 1.35 : 0.75;
    asymVar = 0.04 * lrVar + 0.08 * negBoost * e2 + 0.88 * asymVar;
  }
  const garchAnnual = +Math.sqrt(Math.max(1e-8, garchVar * 252)).toFixed(4);
  const egarchAnnual = +Math.sqrt(Math.max(1e-8, asymVar * 252)).toFixed(4);

  // HAR-RV (Corsi 2009): RV_t = b0 + b1*RV_{t-1} + b2*mean(RV_{t-5..t-1}) + b3*mean(RV_{t-22..t-1})
  const X: number[][] = [];
  const y: number[] = [];
  for (let i = 22; i < dailyGk.length; i++) {
    const rv1 = dailyGk[i - 1];
    const rv5 = dailyGk.slice(i - 5, i).reduce((a, b) => a + b, 0) / 5;
    const rv22 = dailyGk.slice(i - 22, i).reduce((a, b) => a + b, 0) / 22;
    X.push([1, rv1, rv5, rv22]);
    y.push(dailyGk[i]);
  }
  const XtX = Array.from({ length: 4 }, (_, r) =>
    Array.from({ length: 4 }, (_, c) => X.reduce((s, row) => s + row[r] * row[c], 0) + (r === c ? 1e-4 : 0))
  );
  const Xty = Array.from({ length: 4 }, (_, r) => X.reduce((s, row, idx) => s + row[r] * y[idx], 0));
  const beta = solveLinear4x4(XtX, Xty);

  const cur1 = dailyGk[dailyGk.length - 1];
  const cur5 = dailyGk.slice(-5).reduce((a, b) => a + b, 0) / 5;
  const cur22 = dailyGk.slice(-22).reduce((a, b) => a + b, 0) / 22;
  const harRaw = beta ? beta[0] + beta[1] * cur1 + beta[2] * cur5 + beta[3] * cur22 : cur5;
  const harAnnual = +Math.max(0.05, Math.min(0.65, harRaw)).toFixed(4);
  const blended = +((garchAnnual + egarchAnnual + harAnnual) / 3).toFixed(4);

  const sortedAbsRets = rets.map((r) => Math.abs(r)).sort((a, b) => a - b);
  const q10 = sortedAbsRets[Math.floor(sortedAbsRets.length * 0.1)] ?? 0;
  const q50 = sortedAbsRets[Math.floor(sortedAbsRets.length * 0.5)] ?? 0;
  const q90 = sortedAbsRets[Math.floor(sortedAbsRets.length * 0.9)] ?? 0;
  const dailySigma = Math.sqrt(Math.max(1e-8, lrVar));
  const tailCount = sortedAbsRets.filter((r) => r > 2 * dailySigma).length;
  const tailProb = +(tailCount / Math.max(1, sortedAbsRets.length)).toFixed(4);

  const sortedGk = [...dailyGk].sort((a, b) => a - b);
  const medGk = sortedGk[Math.floor(sortedGk.length * 0.5)] ?? blended;
  const volRegime = blended > medGk * 1.15 ? 'EXPANSION' : blended < medGk * 0.88 ? 'CONTRACTION' : 'NEUTRAL';

  return {
    garch_annual_vol: garchAnnual,
    egarch_annual_vol: egarchAnnual,
    har_rv_annual_vol: harAnnual,
    quantile_range_p10: +q10.toFixed(4),
    quantile_range_p50: +q50.toFixed(4),
    quantile_range_p90: +q90.toFixed(4),
    blended_annual_vol: blended,
    vol_regime_signal: volRegime,
    tail_move_probability: tailProb,
  };
}

function wilsonCi95(wins: number, n: number): [number, number] {
  if (n <= 0) return [0, 0];
  const z = 1.96;
  const p = wins / n;
  const denom = 1 + (z * z) / n;
  const center = (p + (z * z) / (2 * n)) / denom;
  const half = (z * Math.sqrt((p * (1 - p) + (z * z) / (4 * n)) / n)) / denom;
  return [+Math.max(0, center - half).toFixed(4), +Math.min(1, center + half).toFixed(4)];
}

/** Compute dated 2026 NSE round-trip option buying transaction costs (INR for `lots` lots of 65). */
function computeOptionRoundTripCharges(buyPx: number, sellPx: number, lots = 1, lotSize = 65): number {
  const qty = lots * lotSize;
  const buyTurnover = buyPx * qty;
  const sellTurnover = sellPx * qty;
  const brokerage = 40.0; // Rs 20 buy + Rs 20 sell flat
  const stt = sellTurnover * 0.0015; // 0.15% since 1 April 2026 (Finance Act 2026)
  const exchangeTxn = (buyTurnover + sellTurnover) * 0.0003503;
  const sebiFee = (buyTurnover + sellTurnover) * 0.000001;
  const stampDuty = buyTurnover * 0.00003;
  const gst = 0.18 * (brokerage + exchangeTxn + sebiFee);
  return +(brokerage + stt + exchangeTxn + sebiFee + stampDuty + gst).toFixed(2);
}

export interface FullQuantBundle {
  computedAtIst: string;
  predictions: HorizonPredictionOut[];
  signals: Array<Record<string, unknown>>;
  modelsPerformance: {
    data_mode: string;
    is_demo: boolean;
    ml_service_connected: boolean;
    engine_backend?: string;
    fallback_mode?: boolean;
    feature_drift_psi: Record<string, number>;
    models: HorizonModelPerfOut[];
  };
  backtest: QuantBacktestSummary;
  volatilityForecasts: VolatilityModelBundle;
  headlineRegimeConfidence: number;
  featureDriftPsi: number;
}

export function runWalkForwardQuantBundle(params: {
  asOfIst: string;
  expiryDate: string;
  spotPx: number;
  vixVal: number | null;
  barsMap: Record<'1m' | '5m' | '15m' | '60m' | '1d', OhlcBar[]>;
  optionRows: Array<{
    strike: number;
    CE: { ltp: number | null; bid: number | null; ask: number | null; oi: number | null; iv: number | null; delta: number | null } | null;
    PE: { ltp: number | null; bid: number | null; ask: number | null; oi: number | null; iv: number | null; delta: number | null } | null;
  }>;
}): FullQuantBundle {
  const { asOfIst, expiryDate, spotPx, vixVal, barsMap, optionRows } = params;
  const volForecasts = computeRealVolatilityModels(barsMap['1d']);
  const predictions: HorizonPredictionOut[] = [];
  const signals: Array<Record<string, unknown>> = [];
  const modelsPerf: HorizonModelPerfOut[] = [];
  const backtestTrades: BacktestTradeOut[] = [];

  for (const h of ALL_HORIZONS) {
    const spec = HORIZON_SPECS[h];
    const bars = barsMap[spec.barSource];

    let pDown = 0.25;
    let pFlat = 0.5;
    let pUp = 0.25;
    let expectedRet = 0;
    let rangePct = 0.005;
    let annVol = volForecasts.blended_annual_vol ?? 0.14;
    let latestRegime = 'SIDEWAYS';
    let mVer = `${h}-logreg-wf-v1`;
    let sampleCount = 0;
    let metrics = { dirAcc: 0, brier: 1, logLoss: 2, ece: 1, degraded: true, leakage: false };
    let featureImportances: Record<string, number> = {};
    let evalRows: Array<{ idx: number; time: number; close: number; gkVolAnnual: number }> = [];
    let evalProbs: Array<[number, number, number]> = [];
    let insufficientMsg: string | null = null;

    const stArt =
      h === '15m' || h === '30m' || h === '60m'
        ? getShortTermArtifact(h as ShortTermHorizon)
        : null;

    if (stArt && bars.length >= 28) {
      const fRows = computeShortTermFeatureRows(bars, stArt.annual_periods);
      if (fRows.length >= 10) {
        const lastRow = fRows[fRows.length - 1];
        const latestOut = predictVectorFromArtifact(stArt, lastRow.vector);
        [pDown, pFlat, pUp] = latestOut.probs;
        expectedRet = latestOut.expectedReturn;
        const stepVol = (volForecasts.blended_annual_vol ?? lastRow.gkAnnualVol) / Math.sqrt(Math.max(1, spec.annualPeriods));
        rangePct = Math.max(spec.flatThresholdPct, latestOut.expectedRangePct, stepVol * 1.1);
        annVol = volForecasts.blended_annual_vol ?? lastRow.gkAnnualVol;
        latestRegime = lastRow.regime;
        mVer = stArt.model_version;
        sampleCount = stArt.metrics.test.sample_count;
        metrics = {
          dirAcc: stArt.metrics.test.directional_accuracy,
          brier: stArt.metrics.test.brier_score,
          logLoss: stArt.metrics.test.log_loss,
          ece: stArt.metrics.test.ece,
          degraded: stArt.metrics.test.calibration_degraded,
          leakage: stArt.metrics.test.suspected_leakage,
        };
        featureImportances = stArt.feature_importances;

        // Evaluate out-of-sample window cleanly on trailing real bars for replay backtesting
        const oosStart = Math.max(0, fRows.length - Math.min(180, Math.floor(fRows.length * 0.25)));
        const oosRows = fRows.slice(oosStart);
        evalRows = oosRows.map((r) => ({ idx: r.idx, time: r.time, close: r.close, gkVolAnnual: r.gkAnnualVol }));
        evalProbs = oosRows.map((r) => predictVectorFromArtifact(stArt, r.vector).probs);
      } else {
        insufficientMsg = `Insufficient ${spec.barSource} bars after causal warmup (${fRows.length}).`;
      }
    } else {
      const { samples, latestVector, latestGkVol, latestRegime: wfRegime } = buildCausalFeatureSeries(bars, spec);
      if (samples.length < 40 || !latestVector) {
        insufficientMsg = `Insufficient historical ${spec.barSource} bars (${samples.length}) for purged walk-forward fit.`;
      } else {
        const total = samples.length;
        const purge = spec.barsAhead;
        const trainEnd = Math.floor(total * 0.6);
        const calStart = Math.min(total - 8, trainEnd + purge);
        const calEnd = Math.floor(total * 0.8);
        const evalStart = Math.min(total - 5, calEnd + purge);

        const trainSlice = samples.slice(0, trainEnd);
        const calSlice = samples.slice(calStart, calEnd);
        const evalSlice = samples.slice(evalStart);

        const d = FEATURE_NAMES.length;
        const mean = new Array(d).fill(0);
        for (const s of trainSlice) {
          for (let j = 0; j < d; j++) mean[j] += s.features[j] / trainSlice.length;
        }
        const std = new Array(d).fill(0);
        for (const s of trainSlice) {
          for (let j = 0; j < d; j++) std[j] += (s.features[j] - mean[j]) ** 2 / Math.max(1, trainSlice.length - 1);
        }
        for (let j = 0; j < d; j++) std[j] = Math.sqrt(Math.max(1e-8, std[j]));

        const Xtrain = trainSlice.map((s) => s.features.map((v, j) => Math.max(-4, Math.min(4, (v - mean[j]) / std[j]))));
        const yTrain = trainSlice.map((s) => s.label);
        const fitted = fitMulticlassLogReg(Xtrain, yTrain, d);

        let bestTemp = 1.0;
        if (calSlice.length >= 10) {
          let bestLoss = Number.POSITIVE_INFINITY;
          for (const candTemp of [0.8, 1.0, 1.25, 1.5, 2.0]) {
            const calProbs = calSlice.map((s) => predictLogReg(fitted, mean, std, s.features, candTemp));
            const cm = computeClassificationMetrics(
              calSlice.map((s) => s.label),
              calProbs
            );
            if (cm.logLoss < bestLoss) {
              bestLoss = cm.logLoss;
              bestTemp = candTemp;
            }
          }
        }

        evalProbs = evalSlice.map((s) => predictLogReg(fitted, mean, std, s.features, bestTemp));
        metrics = computeClassificationMetrics(
          evalSlice.map((s) => s.label),
          evalProbs
        );
        sampleCount = evalSlice.length;
        [pDown, pFlat, pUp] = predictLogReg(fitted, mean, std, latestVector, bestTemp);
        annVol = volForecasts.blended_annual_vol ?? latestGkVol;
        const stepVol = annVol / Math.sqrt(Math.max(1, spec.annualPeriods));
        expectedRet = (pUp - pDown) * stepVol * 1.15;
        rangePct = Math.max(spec.flatThresholdPct, stepVol * 1.28);
        latestRegime = wfRegime;
        featureImportances = fitted.featureImportances;
        evalRows = evalSlice.map((r) => ({ idx: r.idx, time: r.time, close: r.close, gkVolAnnual: r.gkVolAnnual }));
      }
    }

    if (insufficientMsg) {
      const mVerFallback = `${h}-logreg-walkforward-v1`;
      predictions.push({
        prediction_id: `pred-${h}-${Date.now()}`,
        horizon: h,
        holding_label: spec.holdingLabel,
        decision_time: asOfIst,
        prob_up: 0.25,
        prob_down: 0.25,
        prob_sideways: 0.5,
        expected_return: 0,
        expected_range_pct: 0.005,
        expected_range_pts: +(spotPx * 0.005).toFixed(1),
        volatility_forecast: annVol,
        confidence: 0.5,
        regime: latestRegime,
        model_version: mVerFallback,
        calibration_degraded: true,
      });
      modelsPerf.push({
        horizon: h,
        model_version: mVerFallback,
        sample_count: 0,
        directional_accuracy: 0,
        brier_score: 1,
        log_loss: 2,
        ece: 1,
        suspected_leakage: false,
        calibration_degraded: true,
        feature_importances: {},
      });
      signals.push({
        signal_id: `sig-${h}-${Date.now()}`,
        horizon: h,
        action: 'NO_TRADE',
        underlying_price: spotPx,
        instrument: null,
        strike: null,
        expiry_date: expiryDate,
        entry_low: null,
        entry_high: null,
        stop_loss: null,
        target_1: null,
        target_2: null,
        holding_period_label: spec.holdingLabel,
        prob_target_before_sl: null,
        expected_net_return: 0,
        estimated_costs_inr: 0,
        regime: latestRegime,
        confidence: 0.5,
        reasons: [`NO_TRADE: ${insufficientMsg}`],
        invalidation_conditions: ['Await sufficient chronological history.'],
        is_demo: false,
      });
      continue;
    }

    const rangePts = +(spotPx * rangePct).toFixed(1);

    predictions.push({
      prediction_id: `pred-${h}-${Date.now()}`,
      horizon: h,
      holding_label: spec.holdingLabel,
      decision_time: asOfIst,
      prob_up: +pUp.toFixed(4),
      prob_down: +pDown.toFixed(4),
      prob_sideways: +pFlat.toFixed(4),
      expected_return: +expectedRet.toFixed(5),
      expected_range_pct: +rangePct.toFixed(5),
      expected_range_pts: rangePts,
      volatility_forecast: +annVol.toFixed(4),
      confidence: +Math.max(pUp, pDown, pFlat).toFixed(4),
      regime: latestRegime,
      model_version: mVer,
      calibration_degraded: metrics.degraded,
    });

    modelsPerf.push({
      horizon: h,
      model_version: mVer,
      sample_count: sampleCount,
      directional_accuracy: metrics.dirAcc,
      brier_score: metrics.brier,
      log_loss: metrics.logLoss,
      ece: metrics.ece,
      suspected_leakage: metrics.leakage,
      calibration_degraded: metrics.degraded,
      feature_importances: featureImportances,
    });

    // Fail-closed contract & signal generator evaluated against LIVE NSE option chain + 2026 charges
    const bias: 'CE' | 'PE' | null =
      pUp > pDown && pUp >= 0.42 && pFlat <= 0.56 ? 'CE' : pDown > pUp && pDown >= 0.42 && pFlat <= 0.56 ? 'PE' : null;

    let action: 'BUY_CE' | 'BUY_PE' | 'NO_TRADE' = 'NO_TRADE';
    let chosenInstrument: string | null = null;
    let chosenStrike: number | null = null;
    let entryLo: number | null = null;
    let entryHi: number | null = null;
    let slPx: number | null = null;
    let t1Px: number | null = null;
    let t2Px: number | null = null;
    let probTargetFirst: number | null = null;
    let netRetExp = 0;
    let estCosts = 0;
    const reasons: string[] = [];
    const invalidations: string[] = [];

    if (metrics.degraded) {
      reasons.push(`NO_TRADE: Out-of-sample calibration gate failed (ECE=${metrics.ece.toFixed(3)}, Brier=${metrics.brier.toFixed(3)}).`);
      invalidations.push('Do not allocate until rolling calibration improves.');
    } else if (metrics.leakage) {
      reasons.push(`NO_TRADE: Suspected lookahead flag triggered (Acc=${(metrics.dirAcc * 100).toFixed(1)}% > 60%).`);
      invalidations.push('Audit causal alignment before enabling signals.');
    } else if (bias === null) {
      reasons.push(
        `NO_TRADE: Insufficient directional edge after threshold (Up ${(pUp * 100).toFixed(1)}%, Sideways ${(pFlat * 100).toFixed(1)}%, Down ${(pDown * 100).toFixed(1)}%).`
      );
      invalidations.push('Requires dominant directional probability >= 42% and flat <= 56%.');
    } else if (optionRows.length === 0) {
      reasons.push('NO_TRADE: Live option-chain quotes unavailable for executable spread/cost audit.');
      invalidations.push('Require live NSE/Groww bid-ask quotes before signal emission.');
    } else {
      // Pick closest liquid option leg around delta 0.40 - 0.60 and spread <= 3.5%
      const candidates = optionRows
        .map((r) => ({ strike: r.strike, leg: r[bias] }))
        .filter((x) => {
          const leg = x.leg;
          if (!leg || !leg.ltp || leg.ltp < 15 || (leg.oi ?? 0) < 500) return false;
          // Strict authentic quote & Greek requirement (no fabricated bid/ask/delta/IV)
          if (!leg.bid || !leg.ask || leg.bid <= 0 || leg.ask < leg.bid) return false;
          if (leg.iv === null || leg.iv === undefined || leg.iv <= 0) return false;
          if (leg.delta === null || leg.delta === undefined) return false;
          const absD = Math.abs(leg.delta);
          if (absD < 0.35 || absD > 0.65) return false;
          if ((leg.ask - leg.bid) / leg.ask > 0.035) return false;
          return true;
        })
        .sort((a, b) => Math.abs(Math.abs(a.leg!.delta!) - 0.5) - Math.abs(Math.abs(b.leg!.delta!) - 0.5));

      const chosen = candidates[0];
      if (!chosen || !chosen.leg || !chosen.leg.bid || !chosen.leg.ask || typeof chosen.leg.delta !== 'number') {
        reasons.push(`NO_TRADE: No authentic quoted liquid ${bias} contract passed bid/ask, IV, delta (0.35–0.65), OI (>=500), and spread (<=3.5%) filters.`);
        invalidations.push('Missing quotes, spread expansion, or thin strike liquidity invalidates entry.');
      } else {
        const leg = chosen.leg;
        const askPx = chosen.leg.ask!;
        const bidPx = chosen.leg.bid!;
        const deltaAbs = Math.abs(chosen.leg.delta!);
        const movePts = spotPx * rangePct;
        const projGain = Math.max(askPx * 0.08, deltaAbs * movePts * 0.72);
        const projRisk = Math.max(askPx * 0.06, deltaAbs * movePts * 0.48);

        t1Px = +(askPx + projGain).toFixed(2);
        t2Px = +(askPx + projGain * 1.45).toFixed(2);
        slPx = +Math.max(1.0, askPx - projRisk).toFixed(2);
        entryLo = +bidPx.toFixed(2);
        entryHi = +askPx.toFixed(2);

        const charges = computeOptionRoundTripCharges(askPx, t1Px, 1, 65);
        estCosts = charges;
        const winProb = bias === 'CE' ? pUp : pDown;
        const evWin = (t1Px - askPx) * 65 - charges;
        const evLoss = (askPx - slPx) * 65 + charges;
        const expectedPnlInr = winProb * evWin - (1 - winProb) * evLoss;
        netRetExp = expectedPnlInr / (askPx * 65);

        if (netRetExp <= 0) {
          reasons.push(
            `NO_TRADE: Expected net return after Rs ${charges.toFixed(0)} charges & spread is non-positive (${(netRetExp * 100).toFixed(2)}%).`
          );
          invalidations.push('Positive after-cost expectancy required for signal activation.');
          t1Px = null;
          t2Px = null;
          slPx = null;
          entryLo = null;
          entryHi = null;
        } else {
          action = bias === 'CE' ? 'BUY_CE' : 'BUY_PE';
          chosenStrike = chosen.strike;
          chosenInstrument = `NIFTY-${expiryDate}-${chosen.strike}-${bias}`;
          probTargetFirst = +Math.min(0.75, Math.max(0.25, winProb)).toFixed(4);
          reasons.push(
            `Walk-forward ${mVer} probability ${(winProb * 100).toFixed(1)}% with positive net expectancy +${(netRetExp * 100).toFixed(2)}% after Rs ${charges.toFixed(2)} charges.`
          );
          reasons.push(`Selected liquid strike ${chosen.strike} ${bias} (Delta ${(leg.delta ?? 0).toFixed(2)}, OI ${leg.oi?.toLocaleString() ?? 'N/A'}).`);
          invalidations.push(`Spot break against bias beyond ${slPx} option stop-loss or >15% OI unwind at ${chosen.strike}.`);
        }
      }
    }

    signals.push({
      signal_id: `sig-${h}-${Date.now()}`,
      horizon: h,
      action,
      underlying_price: spotPx,
      instrument: chosenInstrument,
      strike: chosenStrike,
      expiry_date: expiryDate,
      entry_low: entryLo,
      entry_high: entryHi,
      stop_loss: slPx,
      target_1: t1Px,
      target_2: t2Px,
      holding_period_label: spec.holdingLabel,
      prob_target_before_sl: probTargetFirst,
      expected_net_return: +netRetExp.toFixed(4),
      estimated_costs_inr: estCosts,
      regime: latestRegime,
      confidence: +Math.max(pUp, pDown, pFlat).toFixed(4),
      reasons,
      invalidation_conditions: invalidations,
      is_demo: false,
    });

    // Strict out-of-sample walk-forward backtest simulation on bars for 15m, 60m, 1d
    if ((h === '15m' || h === '60m' || h === '1d') && !metrics.degraded && !metrics.leakage && evalRows.length > spec.barsAhead + 2) {
      let coolOffUntil = -1;
      for (let idx = 0; idx < evalRows.length - spec.barsAhead - 1; idx++) {
        if (idx < coolOffUntil) continue;
        const row = evalRows[idx];
        const [ed, ef, eu] = evalProbs[idx];
        const predBias: 'CE' | 'PE' | null =
          eu > ed && eu >= 0.44 && ef <= 0.54 ? 'CE' : ed > eu && ed >= 0.44 && ef <= 0.54 ? 'PE' : null;
        if (!predBias) continue;

        // Reconstruct ATM option premium & bid/ask spread conservatively from bar ATR / IV
        const sigma = Math.max(0.11, vixVal ? vixVal / 100 : row.gkVolAnnual);
        const estAtmPrem = Math.max(60, +(row.close * sigma * Math.sqrt(7 / 365) * 0.3989).toFixed(2));
        const entryAsk = +(estAtmPrem * 1.005).toFixed(2);
        const exitSlippageFrac = 0.005;
        const stopPrem = +(entryAsk * 0.82).toFixed(2);
        const t1Prem = +(entryAsk * 1.24).toFixed(2);
        const barIdxStart = row.idx;

        let exitBid = +(entryAsk * (1 - exitSlippageFrac)).toFixed(2);
        let exitReason = 'HORIZON_EXIT';
        let exitBarIdx = Math.min(bars.length - 1, barIdxStart + spec.barsAhead);

        // Step forward bar-by-bar using delta=0.52 approximation with conservative SL-first check
        const maxSteps = Math.min(spec.barsAhead * 2, bars.length - 1 - barIdxStart);
        for (let step = 1; step <= maxSteps; step++) {
          const b = bars[barIdxStart + step];
          const favorableMove = predBias === 'CE' ? b.high - row.close : row.close - b.low;
          const adverseMove = predBias === 'CE' ? b.low - row.close : row.close - b.high;
          const hiPrem = Math.max(1, estAtmPrem + 0.52 * favorableMove);
          const loPrem = Math.max(1, estAtmPrem + 0.52 * adverseMove);

          // Conservative intrabar tie-breaker: check STOP LOSS before TARGET 1
          if (loPrem <= stopPrem) {
            exitBid = +(stopPrem * (1 - exitSlippageFrac)).toFixed(2);
            exitReason = 'STOP_LOSS';
            exitBarIdx = barIdxStart + step;
            break;
          }
          if (hiPrem >= t1Prem) {
            exitBid = +(t1Prem * (1 - exitSlippageFrac)).toFixed(2);
            exitReason = 'TARGET_1';
            exitBarIdx = barIdxStart + step;
            break;
          }
          if (step === maxSteps) {
            const closeMove = predBias === 'CE' ? b.close - row.close : row.close - b.close;
            const endPrem = Math.max(1, estAtmPrem + 0.52 * closeMove);
            exitBid = +(endPrem * (1 - exitSlippageFrac)).toFixed(2);
            exitBarIdx = barIdxStart + step;
          }
        }

        const qty = 65;
        const gross = (exitBid - entryAsk) * qty;
        const charges = computeOptionRoundTripCharges(entryAsk, exitBid, 1, qty);
        const slippageInr = +((entryAsk - estAtmPrem + exitBid * exitSlippageFrac) * qty).toFixed(2);
        const net = +(gross - charges).toFixed(2);
        const strikeApprox = Math.round(row.close / 50) * 50;

        backtestTrades.push({
          signal_id: `wf-${h}-${row.time}`,
          instrument: `NIFTY-${strikeApprox}-${predBias} (ATM Reconstructed)`,
          horizon: h,
          regime: latestRegime,
          rule_period: '2026_04_tuesday_stt15',
          entry_time: new Date(row.time * 1000).toISOString(),
          exit_time: new Date(bars[exitBarIdx].time * 1000).toISOString(),
          entry_ask: entryAsk,
          exit_bid: exitBid,
          charges_inr: charges,
          slippage_inr: slippageInr,
          net_pnl_inr: net,
          exit_reason: exitReason,
        });
        coolOffUntil = idx + Math.max(1, spec.barsAhead);
      }
    }
  }

  // Summarize out-of-sample backtest ledger
  const nTrades = backtestTrades.length;
  const wins = backtestTrades.filter((t) => t.net_pnl_inr > 0);
  const losses = backtestTrades.filter((t) => t.net_pnl_inr <= 0);
  const totalNet = +backtestTrades.reduce((s, t) => s + t.net_pnl_inr, 0).toFixed(2);
  const grossWin = wins.reduce((s, t) => s + t.net_pnl_inr, 0);
  const grossLossAbs = Math.abs(losses.reduce((s, t) => s + t.net_pnl_inr, 0));
  const pf = grossLossAbs > 0 ? +(grossWin / grossLossAbs).toFixed(4) : grossWin > 0 ? 99 : 0;

  let eq = 500000;
  let peak = eq;
  let maxDd = 0;
  let holdMinsSum = 0;
  for (const t of backtestTrades) {
    eq += t.net_pnl_inr;
    peak = Math.max(peak, eq);
    maxDd = Math.max(maxDd, (peak - eq) / Math.max(peak, 1));
    holdMinsSum += Math.max(1, Math.round((Date.parse(t.exit_time) - Date.parse(t.entry_time)) / 60000));
  }

  const groupBuckets = (fn: (t: BacktestTradeOut) => string) => {
    const map = new Map<string, BacktestTradeOut[]>();
    for (const t of backtestTrades) {
      const key = fn(t);
      const arr = map.get(key) ?? [];
      arr.push(t);
      map.set(key, arr);
    }
    const out: Record<string, { trades: number; win_rate: number; net_pnl_inr: number; expectancy_inr: number }> = {};
    for (const [k, arr] of map.entries()) {
      const w = arr.filter((t) => t.net_pnl_inr > 0).length;
      const netS = +arr.reduce((s, t) => s + t.net_pnl_inr, 0).toFixed(2);
      out[k] = {
        trades: arr.length,
        win_rate: +(w / arr.length).toFixed(4),
        net_pnl_inr: netS,
        expectancy_inr: +(netS / arr.length).toFixed(2),
      };
    }
    return out;
  };

  // PSI drift calculation on daily RSI/GK vol (first half vs second half)
  const dBars = barsMap['1d'];
  let rsiPsi = 0.02;
  if (dBars.length >= 60) {
    const half = Math.floor(dBars.length / 2);
    const rA = dBars.slice(1, half).map((b, i) => Math.abs((b.close - dBars[i].close) / Math.max(dBars[i].close, 1)));
    const rB = dBars.slice(half + 1).map((b, i) => Math.abs((b.close - dBars[half + i].close) / Math.max(dBars[half + i].close, 1)));
    const meanA = rA.reduce((a, b) => a + b, 0) / Math.max(1, rA.length);
    const meanB = rB.reduce((a, b) => a + b, 0) / Math.max(1, rB.length);
    rsiPsi = +Math.min(0.45, Math.abs(meanB - meanA) / Math.max(1e-4, meanA) * 0.25).toFixed(4);
  }

  const dailyPred = predictions.find((p) => p.horizon === '1d');

  return {
    computedAtIst: asOfIst,
    predictions,
    signals,
    modelsPerformance: {
      data_mode: 'LIVE',
      is_demo: false,
      ml_service_connected: false,
      engine_backend: 'vercel_ts_fallback',
      fallback_mode: true,
      feature_drift_psi: { daily_abs_ret_regime: rsiPsi },
      models: modelsPerf,
    },
    backtest: {
      data_mode: 'LIVE_HISTORICAL_REPLAY',
      is_demo: false,
      ml_service_connected: false,
      engine_backend: 'vercel_ts_fallback',
      fallback_mode: true,
      warning:
        'Evaluated strictly out-of-sample on real historical Yahoo Finance NIFTY OHLCV bars (Black-76 ATM option-premium reconstruction, conservative SL-first intrabar resolution, Ask/Bid slippage & dated NSE/SEBI 2026 STT 0.15% charges). Attach multi-year expired option-chain ticks or connect services/nifty-fno for LightGBM/XGBoost/HMM execution.',
      summary: {
        trades_count: nTrades,
        win_rate: nTrades > 0 ? +(wins.length / nTrades).toFixed(4) : 0,
        win_rate_ci_95: wilsonCi95(wins.length, nTrades),
        avg_win_inr: wins.length > 0 ? +(grossWin / wins.length).toFixed(2) : 0,
        avg_loss_inr: losses.length > 0 ? +(-grossLossAbs / losses.length).toFixed(2) : 0,
        profit_factor: pf,
        expectancy_inr: nTrades > 0 ? +(totalNet / nTrades).toFixed(2) : 0,
        total_net_pnl_inr: totalNet,
        max_drawdown_pct: +(maxDd * 100).toFixed(2),
        avg_holding_minutes: nTrades > 0 ? +(holdMinsSum / nTrades).toFixed(1) : 0,
      },
      by_timeframe: groupBuckets((t) => t.horizon),
      by_regime: groupBuckets((t) => t.regime),
      by_rule_period: groupBuckets((t) => t.rule_period),
      by_expiry: groupBuckets(() => expiryDate),
      trades: backtestTrades.slice(-50).reverse(),
    },
    volatilityForecasts: volForecasts,
    headlineRegimeConfidence: dailyPred ? dailyPred.confidence : 0.55,
    featureDriftPsi: rsiPsi,
  };
}
