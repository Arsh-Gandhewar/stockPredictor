import type {
  DataQuality,
  Decision,
  HorizonPrediction,
  MarketRegime,
  RiskAssessment,
  SignalQuality,
  StockPrediction,
} from '@/lib/api';

interface UniverseMeta {
  ticker: string;
  name: string;
  sector: string;
}

const SCREENING_UNIVERSE: UniverseMeta[] = [
  { ticker: 'RELIANCE.NS', name: 'Reliance Industries Limited', sector: 'Energy' },
  { ticker: 'TCS.NS', name: 'Tata Consultancy Services Limited', sector: 'Technology' },
  { ticker: 'HDFCBANK.NS', name: 'HDFC Bank Limited', sector: 'Finance' },
  { ticker: 'ICICIBANK.NS', name: 'ICICI Bank Limited', sector: 'Finance' },
  { ticker: 'INFY.NS', name: 'Infosys Limited', sector: 'Technology' },
  { ticker: 'ITC.NS', name: 'ITC Limited', sector: 'Consumer' },
  { ticker: 'HINDUNILVR.NS', name: 'Hindustan Unilever Limited', sector: 'Consumer' },
  { ticker: 'SUNPHARMA.NS', name: 'Sun Pharmaceutical Industries Limited', sector: 'Healthcare' },
  { ticker: 'BHARTIARTL.NS', name: 'Bharti Airtel Limited', sector: 'Telecom' },
  { ticker: 'LT.NS', name: 'Larsen & Toubro Limited', sector: 'Capital Goods' },
  { ticker: 'ASIANPAINT.NS', name: 'Asian Paints Limited', sector: 'Materials' },
  { ticker: 'MARUTI.NS', name: 'Maruti Suzuki India Limited', sector: 'Automobile' },
  { ticker: 'SBIN.NS', name: 'State Bank of India', sector: 'Finance' },
  { ticker: 'BAJFINANCE.NS', name: 'Bajaj Finance Limited', sector: 'Finance' },
  { ticker: 'AXISBANK.NS', name: 'Axis Bank Limited', sector: 'Finance' },
  { ticker: 'TATASTEEL.NS', name: 'Tata Steel Limited', sector: 'Metals & Mining' },
  { ticker: 'HINDALCO.NS', name: 'Hindalco Industries Limited', sector: 'Metals & Mining' },
  { ticker: 'ADANIENT.NS', name: 'Adani Enterprises Limited', sector: 'Metals & Mining' },
  { ticker: 'JSWSTEEL.NS', name: 'JSW Steel Limited', sector: 'Metals & Mining' },
  { ticker: 'TRENT.NS', name: 'Trent Limited', sector: 'Consumer' },
  { ticker: 'BEL.NS', name: 'Bharat Electronics Limited', sector: 'Capital Goods' },
  { ticker: 'HAL.NS', name: 'Hindustan Aeronautics Limited', sector: 'Capital Goods' },
  { ticker: 'M&M.NS', name: 'Mahindra & Mahindra Limited', sector: 'Automobile' },
  { ticker: 'INDIGO.NS', name: 'InterGlobe Aviation Limited', sector: 'Aviation' },
];

interface DailyBar {
  date: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

interface SeriesFetchResult {
  symbol: string;
  name: string;
  price: number;
  change: number;
  changePercent: number;
  volume: number;
  sourceTimestamp: string;
  bars: DailyBar[];
}

interface ScreenerSnapshot {
  computedAt: number;
  all: StockPrediction[];
  topRanked: StockPrediction[];
  highRisk: StockPrediction[];
}

const CACHE_TTL_MS = 60_000;
const gStore = globalThis as unknown as {
  __quantxScreenerCache?: ScreenerSnapshot;
  __quantxScreenerInFlight?: Promise<ScreenerSnapshot>;
};

async function fetchYahooDailySeries(symbol: string, fallbackName: string): Promise<SeriesFetchResult | null> {
  try {
    const url = `https://query1.finance.yahoo.com/v8/finance/chart/${encodeURIComponent(symbol)}?range=1y&interval=1d`;
    const res = await fetch(url, {
      headers: { 'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)' },
      next: { revalidate: 120 },
      signal: AbortSignal.timeout(5000),
    });
    if (!res.ok) return null;

    const json = await res.json();
    const result = json?.chart?.result?.[0];
    const meta = result?.meta;
    const timestamps: number[] = result?.timestamp || [];
    const quote = result?.indicators?.quote?.[0];
    if (!meta || !quote || timestamps.length < 65) return null;

    const bars: DailyBar[] = [];
    const seenDates = new Set<string>();
    for (let i = 0; i < timestamps.length; i++) {
      const c = quote.close?.[i];
      const o = quote.open?.[i];
      const h = quote.high?.[i];
      const l = quote.low?.[i];
      const v = quote.volume?.[i] ?? 0;
      if (typeof c !== 'number' || !Number.isFinite(c) || c <= 0) continue;
      const date = new Date(timestamps[i] * 1000).toISOString().slice(0, 10);
      if (seenDates.has(date)) continue;
      seenDates.add(date);
      bars.push({
        date,
        open: typeof o === 'number' && o > 0 ? o : c,
        high: typeof h === 'number' && h > 0 ? h : c,
        low: typeof l === 'number' && l > 0 ? l : c,
        close: c,
        volume: typeof v === 'number' && Number.isFinite(v) ? v : 0,
      });
    }

    if (bars.length < 65) return null;

    const lastBar = bars[bars.length - 1];
    const prevBar = bars[bars.length - 2];
    const price =
      typeof meta.regularMarketPrice === 'number' && meta.regularMarketPrice > 0
        ? meta.regularMarketPrice
        : lastBar.close;
    const prevClose =
      typeof meta.chartPreviousClose === 'number' && meta.chartPreviousClose > 0
        ? meta.chartPreviousClose
        : prevBar.close;
    const change = price - prevClose;
    const changePercent = prevClose > 0 ? (change / prevClose) * 100 : 0;
    const volume =
      typeof meta.regularMarketVolume === 'number' && meta.regularMarketVolume > 0
        ? meta.regularMarketVolume
        : lastBar.volume;
    const sourceTimestamp = meta.regularMarketTime
      ? new Date(meta.regularMarketTime * 1000).toISOString()
      : `${lastBar.date}T10:00:00.000Z`;

    return {
      symbol,
      name: meta.shortName || fallbackName,
      price: round(price, 2),
      change: round(change, 2),
      changePercent: round(changePercent, 2),
      volume,
      sourceTimestamp,
      bars,
    };
  } catch {
    return null;
  }
}

function round(val: number, decimals: number): number {
  const f = 10 ** decimals;
  return Math.round(val * f) / f;
}

function mean(arr: number[]): number {
  return arr.length ? arr.reduce((s, x) => s + x, 0) / arr.length : 0;
}

function sampleStd(arr: number[]): number {
  if (arr.length < 2) return 0;
  const m = mean(arr);
  const v = arr.reduce((s, x) => s + (x - m) ** 2, 0) / (arr.length - 1);
  return Math.sqrt(Math.max(0, v));
}

function computeWilderRsiSeries(closes: number[], period = 14): number[] {
  const rsi = new Array<number>(closes.length).fill(50);
  if (closes.length <= period) return rsi;
  let avgGain = 0;
  let avgLoss = 0;
  for (let i = 1; i <= period; i++) {
    const d = closes[i] - closes[i - 1];
    if (d >= 0) avgGain += d;
    else avgLoss -= d;
  }
  avgGain /= period;
  avgLoss /= period;
  rsi[period] = avgLoss === 0 ? 100 : 100 - 100 / (1 + avgGain / avgLoss);
  for (let i = period + 1; i < closes.length; i++) {
    const d = closes[i] - closes[i - 1];
    const g = d > 0 ? d : 0;
    const l = d < 0 ? -d : 0;
    avgGain = (avgGain * (period - 1) + g) / period;
    avgLoss = (avgLoss * (period - 1) + l) / period;
    rsi[i] = avgLoss === 0 ? 100 : 100 - 100 / (1 + avgGain / avgLoss);
  }
  return rsi;
}

function computeEmaSeries(values: number[], span: number): number[] {
  const k = 2 / (span + 1);
  const out = new Array<number>(values.length);
  out[0] = values[0];
  for (let i = 1; i < values.length; i++) {
    out[i] = values[i] * k + out[i - 1] * (1 - k);
  }
  return out;
}

function computeMaxDrawdown60d(closes: number[]): number {
  const slice = closes.slice(-60);
  let peak = slice[0];
  let maxDd = 0;
  for (let i = 1; i < slice.length; i++) {
    if (slice[i] > peak) peak = slice[i];
    if (peak > 0) {
      const dd = (peak - slice[i]) / peak;
      if (dd > maxDd) maxDd = dd;
    }
  }
  return round(maxDd, 4);
}

function computeBetaNifty(stockBars: DailyBar[], benchMap: Map<string, number>): number {
  const stockRets: number[] = [];
  const benchRets: number[] = [];
  for (let i = 1; i < stockBars.length; i++) {
    const prevBench = benchMap.get(stockBars[i - 1].date);
    const currBench = benchMap.get(stockBars[i].date);
    if (prevBench && currBench && prevBench > 0 && stockBars[i - 1].close > 0) {
      stockRets.push((stockBars[i].close - stockBars[i - 1].close) / stockBars[i - 1].close);
      benchRets.push((currBench - prevBench) / prevBench);
    }
  }
  if (stockRets.length < 30) return 1.0;
  const sSlice = stockRets.slice(-60);
  const bSlice = benchRets.slice(-60);
  const ms = mean(sSlice);
  const mb = mean(bSlice);
  let cov = 0;
  let vb = 0;
  for (let i = 0; i < sSlice.length; i++) {
    cov += (sSlice[i] - ms) * (bSlice[i] - mb);
    vb += (bSlice[i] - mb) ** 2;
  }
  const rawBeta = vb > 0 ? cov / vb : 1.0;
  return round(Math.max(0.25, Math.min(3.0, rawBeta)), 2);
}

function inferMarketRegime(benchBars: DailyBar[]): MarketRegime {
  if (benchBars.length < 25) return 'SIDEWAYS';
  const closes = benchBars.map((b) => b.close);
  const n = closes.length;
  const ret20 = (closes[n - 1] - closes[n - 21]) / closes[n - 21];
  const dailyRets: number[] = [];
  for (let i = n - 20; i < n; i++) {
    dailyRets.push((closes[i] - closes[i - 1]) / closes[i - 1]);
  }
  const annVol = sampleStd(dailyRets) * Math.sqrt(252);
  if (annVol >= 0.28) return ret20 < -0.04 ? 'PANIC' : 'HIGH_VOLATILITY';
  if (ret20 >= 0.025) return 'BULL_TREND';
  if (ret20 <= -0.03) return 'BEAR_TREND';
  return 'SIDEWAYS';
}

interface CalibratedHorizonStats {
  horizon: HorizonPrediction;
  sampleCount: number;
}

/**
 * Fits causal Pool-Adjacent-Violators (PAV) isotonic calibration + empirical conditional
 * gain/loss quantiles strictly on historical bars BEFORE horizon_h cutoff (zero lookahead).
 */
function buildCausalHorizonPrediction(
  scores: number[],
  closes: number[],
  benchMap: Map<string, number>,
  bars: DailyBar[],
  horizonDays: 1 | 5 | 20,
  atrPercent: number,
  dailyVol20: number,
): CalibratedHorizonStats {
  const n = closes.length;
  const cutoff = n - horizonDays;
  const pairs: { score: number; fwdRet: number; win: number }[] = [];

  for (let t = 50; t < cutoff; t++) {
    const fwdRet = (closes[t + horizonDays] - closes[t]) / closes[t];
    if (Number.isFinite(fwdRet)) {
      pairs.push({ score: scores[t], fwdRet, win: fwdRet > 0 ? 1 : 0 });
    }
  }

  const currentRaw = Math.max(0.15, Math.min(0.85, 1 / (1 + Math.exp(-scores[n - 1]))));

  if (pairs.length < 25) {
    const sigmaH = Math.max(atrPercent, dailyVol20, 0.008) * Math.sqrt(horizonDays);
    const expGain = sigmaH * 0.85;
    const expLoss = sigmaH * 0.75;
    const expRet = currentRaw * expGain - (1 - currentRaw) * expLoss;
    return {
      sampleCount: pairs.length,
      horizon: {
        probability: round(currentRaw, 4),
        calibratedProbability: round(currentRaw, 4),
        expectedReturn: round(expRet, 4),
        confidenceInterval: [round(expRet - 1.645 * sigmaH, 4), round(expRet + 1.645 * sigmaH, 4)],
        expectedGainConditionalUp: round(expGain, 4),
        expectedLossConditionalDown: round(expLoss, 4),
        expectedValue: round(expRet, 4),
        expectedVolatility: round(sigmaH, 4),
        uncertainty: round(sigmaH, 4),
        sampleCount: pairs.length,
        estimationMethod: 'ESTIMATED_DIFFUSION',
      },
    };
  }

  // Sort strictly historical samples by composite score ascending, then group into 5 PAV bins
  const sorted = [...pairs].sort((a, b) => a.score - b.score);
  const binCount = 5;
  const binSize = Math.floor(sorted.length / binCount);
  const pavBlocks: { sumWin: number; count: number; minScore: number; maxScore: number; upRets: number[]; downRets: number[] }[] = [];

  for (let b = 0; b < binCount; b++) {
    const start = b * binSize;
    const end = b === binCount - 1 ? sorted.length : (b + 1) * binSize;
    const slice = sorted.slice(start, end);
    const upRets = slice.filter((x) => x.fwdRet > 0).map((x) => x.fwdRet);
    const downRets = slice.filter((x) => x.fwdRet <= 0).map((x) => Math.abs(x.fwdRet));
    pavBlocks.push({
      sumWin: slice.reduce((s, x) => s + x.win, 0),
      count: slice.length,
      minScore: slice[0].score,
      maxScore: slice[slice.length - 1].score,
      upRets,
      downRets,
    });
  }

  // Pool Adjacent Violators enforcing non-decreasing win probability across score bins
  let i = 0;
  while (i < pavBlocks.length - 1) {
    const pCurr = pavBlocks[i].sumWin / pavBlocks[i].count;
    const pNext = pavBlocks[i + 1].sumWin / pavBlocks[i + 1].count;
    if (pCurr > pNext) {
      pavBlocks[i] = {
        sumWin: pavBlocks[i].sumWin + pavBlocks[i + 1].sumWin,
        count: pavBlocks[i].count + pavBlocks[i + 1].count,
        minScore: pavBlocks[i].minScore,
        maxScore: pavBlocks[i + 1].maxScore,
        upRets: [...pavBlocks[i].upRets, ...pavBlocks[i + 1].upRets],
        downRets: [...pavBlocks[i].downRets, ...pavBlocks[i + 1].downRets],
      };
      pavBlocks.splice(i + 1, 1);
      if (i > 0) i--;
    } else {
      i++;
    }
  }

  const todayScore = scores[n - 1];
  let matchedBlock = pavBlocks[pavBlocks.length - 1];
  for (const blk of pavBlocks) {
    if (todayScore <= blk.maxScore) {
      matchedBlock = blk;
      break;
    }
  }

  // Laplace-smoothed calibrated probability + gentle shrinkage toward empirical base rate
  const baseWinRate = pairs.reduce((s, x) => s + x.win, 0) / pairs.length;
  const blockProb = (matchedBlock.sumWin + 2 * baseWinRate) / (matchedBlock.count + 2);
  const calibratedProb = Math.max(0.22, Math.min(0.76, blockProb));

  const allUp = pairs.filter((x) => x.fwdRet > 0).map((x) => x.fwdRet);
  const allDown = pairs.filter((x) => x.fwdRet <= 0).map((x) => Math.abs(x.fwdRet));
  const expGain = matchedBlock.upRets.length >= 4 ? mean(matchedBlock.upRets) : mean(allUp) || atrPercent * Math.sqrt(horizonDays);
  const expLoss = matchedBlock.downRets.length >= 4 ? mean(matchedBlock.downRets) : mean(allDown) || atrPercent * Math.sqrt(horizonDays);

  // Also lightly condition on benchmark trend alignment if available
  const lastBench = benchMap.get(bars[n - 1].date);
  const prev20Bench = n >= 21 ? benchMap.get(bars[n - 21].date) : undefined;
  const benchShift = lastBench && prev20Bench && prev20Bench > 0 ? (lastBench - prev20Bench) / prev20Bench : 0;
  const netExpected = calibratedProb * expGain - (1 - calibratedProb) * expLoss + benchShift * 0.05;

  const sigmaH = Math.max(sampleStd(pairs.map((x) => x.fwdRet)), atrPercent * Math.sqrt(horizonDays), 0.008);

  return {
    sampleCount: matchedBlock.count,
    horizon: {
      probability: round(currentRaw, 4),
      calibratedProbability: round(calibratedProb, 4),
      expectedReturn: round(netExpected, 4),
      confidenceInterval: [round(netExpected - 1.645 * sigmaH, 4), round(netExpected + 1.645 * sigmaH, 4)],
      expectedGainConditionalUp: round(expGain, 4),
      expectedLossConditionalDown: round(expLoss, 4),
      expectedValue: round(netExpected, 4),
      expectedVolatility: round(sigmaH, 4),
      uncertainty: round(sigmaH, 4),
      sampleCount: matchedBlock.count,
      estimationMethod: 'EMPIRICAL_TWO_STAGE',
    },
  };
}

function buildStockPrediction(
  meta: UniverseMeta,
  series: SeriesFetchResult,
  benchSeries: SeriesFetchResult,
  regime: MarketRegime,
): StockPrediction {
  const bars = series.bars;
  const n = bars.length;
  const closes = bars.map((b) => b.close);
  const highs = bars.map((b) => b.high);
  const lows = bars.map((b) => b.low);
  const vols = bars.map((b) => b.volume);

  const benchMap = new Map<string, number>();
  for (const b of benchSeries.bars) {
    benchMap.set(b.date, b.close);
  }

  const rsiSeries = computeWilderRsiSeries(closes, 14);
  const ema12 = computeEmaSeries(closes, 12);
  const ema26 = computeEmaSeries(closes, 26);
  const macdLine = ema12.map((v, idx) => v - ema26[idx]);
  const macdSignal = computeEmaSeries(macdLine, 9);

  // Build causal composite score series for every bar t >= 50
  const scores = new Array<number>(n).fill(0);
  for (let t = 50; t < n; t++) {
    let sma50Sum = 0;
    for (let j = t - 49; j <= t; j++) sma50Sum += closes[j];
    const sma50 = sma50Sum / 50;
    const sma50Dist = (closes[t] - sma50) / sma50;
    const mom5 = (closes[t] - closes[t - 5]) / closes[t - 5];
    const mom20 = (closes[t] - closes[t - 20]) / closes[t - 20];
    const rsiNorm = (rsiSeries[t] - 50) / 25;
    const macdNorm = ((macdLine[t] - macdSignal[t]) / closes[t]) / 0.02;

    const bCurr = benchMap.get(bars[t].date);
    const bPrev = benchMap.get(bars[t - 20].date);
    const rsNifty = bCurr && bPrev && bPrev > 0 ? mom20 - (bCurr - bPrev) / bPrev : 0;

    const s =
      0.24 * Math.max(-2.5, Math.min(2.5, sma50Dist / 0.06)) +
      0.22 * Math.max(-2.5, Math.min(2.5, mom5 / 0.05)) +
      0.16 * Math.max(-2.5, Math.min(2.5, mom20 / 0.08)) +
      0.14 * Math.max(-2.5, Math.min(2.5, rsiNorm)) +
      0.12 * Math.max(-2.5, Math.min(2.5, macdNorm)) +
      0.12 * Math.max(-2.5, Math.min(2.5, rsNifty / 0.04));

    scores[t] = s;
  }

  // Latest ATR14, daily volatility, downside deviation, 60d max drawdown, Nifty beta
  let trSum = 0;
  for (let i = n - 14; i < n; i++) {
    const prevC = closes[i - 1];
    trSum += Math.max(highs[i] - lows[i], Math.abs(highs[i] - prevC), Math.abs(lows[i] - prevC));
  }
  const atr = trSum / 14;
  const price = series.price;
  const atrPercent = price > 0 ? atr / price : 0.015;

  const dailyRets: number[] = [];
  for (let i = Math.max(1, n - 20); i < n; i++) {
    dailyRets.push((closes[i] - closes[i - 1]) / closes[i - 1]);
  }
  const dailyVol20 = sampleStd(dailyRets);
  const annVol = dailyVol20 * Math.sqrt(252);
  const negRets = dailyRets.map((r) => Math.min(0, r));
  const downsideDev = sampleStd(negRets) * Math.sqrt(252);
  const maxDrawdown60d = computeMaxDrawdown60d(closes);
  const betaNifty = computeBetaNifty(bars, benchMap);

  const p1d = buildCausalHorizonPrediction(scores, closes, benchMap, bars, 1, atrPercent, dailyVol20);
  const p5d = buildCausalHorizonPrediction(scores, closes, benchMap, bars, 5, atrPercent, dailyVol20);
  const p20d = buildCausalHorizonPrediction(scores, closes, benchMap, bars, 20, atrPercent, dailyVol20);

  const prob20 = p20d.horizon.calibratedProbability;
  const prob5 = p5d.horizon.calibratedProbability;
  const downsideProb = round(Math.max(0.05, Math.min(0.95, 1 - (0.65 * prob20 + 0.35 * prob5))), 4);

  // ATR-scaled Risk Parameters (stop = 2.0 ATR; target stretches to empirical conditional upside if > 3.0 ATR)
  const stopLossPrice = round(Math.max(0.01, price - 2.0 * atr), 2);
  const atrTarget = price + 3.0 * atr;
  const condUpTarget = price * (1 + Math.max(0, p20d.horizon.expectedGainConditionalUp ?? 0));
  const targetPrice = round(Math.max(atrTarget, condUpTarget), 2);
  const riskPerShare = Math.max(0.01, price - stopLossPrice);
  const rewardPerShare = Math.max(0.01, targetPrice - price);
  const rewardRiskRatio = round(rewardPerShare / riskPerShare, 2);

  const normVol = Math.min(1, annVol / 0.5);
  const normDd = Math.min(1, maxDrawdown60d / 0.25);
  const normBeta = Math.min(1, Math.max(0, (betaNifty - 0.5) / 1.5));
  const normAtr = Math.min(1, atrPercent / 0.05);
  const compositeRiskScore = Math.round(
    Math.min(100, Math.max(0, (0.3 * normVol + 0.25 * normDd + 0.25 * normBeta + 0.2 * normAtr) * 60 + downsideProb * 40)),
  );

  const avgVol20 = mean(vols.slice(-20));
  const liquidityFlag = series.volume < 50_000 || series.volume * price < 2_500_000 || avgVol20 < 25_000;

  const signalQuality: SignalQuality =
    prob5 >= 0.6 || prob5 <= 0.4 || prob20 >= 0.62 || prob20 <= 0.38
      ? 'HIGH'
      : prob5 >= 0.54 || prob20 >= 0.55
        ? 'MEDIUM'
        : 'LOW';
  const dataQuality: DataQuality = n >= 200 ? 'HIGH' : 'MEDIUM';

  const exp5 = p5d.horizon.expectedReturn;
  let decision: Decision = 'HOLD';
  if (downsideProb >= 0.72) decision = 'STRONG_SELL';
  else if (downsideProb >= 0.6) decision = 'SELL';
  else if (downsideProb >= 0.52 && exp5 < 0) decision = 'REDUCE';
  else if (prob5 >= 0.64 && rewardRiskRatio >= 1.8 && exp5 > 0.005) decision = 'STRONG_BUY';
  else if (prob5 >= 0.56 && rewardRiskRatio >= 1.5 && exp5 > 0) decision = 'BUY';
  else if (prob5 >= 0.51 && exp5 > 0) decision = 'ACCUMULATE';

  const rsiNow = round(rsiSeries[n - 1], 1);
  const ret20Pct = round(((closes[n - 1] - closes[n - 21]) / closes[n - 21]) * 100, 1);

  const evidence: StockPrediction['evidence'] = [
    {
      type: 'QUANT_MODEL',
      description: `Causal PAV calibrated 5D prob ${(prob5 * 100).toFixed(1)}% (${p5d.sampleCount} matched regimes), RSI(14) ${rsiNow}, Beta ${betaNifty.toFixed(2)}x, 20D ret ${ret20Pct > 0 ? '+' : ''}${ret20Pct}%.`,
      weight: 0.6,
    },
  ];

  const risk: RiskAssessment & { betaNifty?: number } = {
    stopLossPrice,
    targetPrice,
    rewardRiskRatio,
    positionSizeWeight: round(Math.max(0.02, Math.min(0.15, (prob5 - 0.45) * 0.4)), 4),
    downsideProbability: downsideProb,
    volatility: round(atrPercent, 4),
    liquidityFlag,
    compositeRiskScore,
    riskState:
      compositeRiskScore >= 75
        ? 'EXIT'
        : compositeRiskScore >= 60
          ? 'HIGH_RISK'
          : compositeRiskScore >= 40
            ? 'CAUTION'
            : 'NORMAL',
    annualizedVolatility: round(annVol, 4),
    downsideDeviation: round(downsideDev, 4),
    maxDrawdown60d,
    betaNifty,
  };

  return {
    stock: {
      ticker: meta.ticker,
      name: series.name,
      sector: meta.sector,
      price: series.price,
      change: series.change,
      changePercent: series.changePercent,
    },
    prediction: {
      '1d': p1d.horizon,
      '5d': p5d.horizon,
      '20d': p20d.horizon,
    },
    risk,
    marketRegime: regime,
    decision,
    signalQuality,
    dataQuality,
    modelVersion: '5.1.0-vercel-causal-pav',
    calibrationVersion: 'v5.1.0-isotonic-pav-252d',
    predictionTime: new Date().toISOString(),
    dataTime: series.sourceTimestamp,
    isStale: false,
    evidence,
    featureContributions: [
      { feature: 'sma_50_dist', contribution: round(scores[n - 1] * 0.35, 4) },
      { feature: 'momentum_5', contribution: round((closes[n - 1] - closes[n - 6]) / closes[n - 6], 4) },
      { feature: 'beta_nifty', contribution: betaNifty },
    ],
    invalidationConditions: [
      `Daily close below ATR stop ₹${stopLossPrice.toFixed(1)}`,
      `Rolling 60D drawdown above ${(Math.max(0.12, maxDrawdown60d * 1.4) * 100).toFixed(0)}%`,
    ],
  };
}

function selectTopRankedDefensive(all: StockPrediction[]): StockPrediction[] {
  const lowVolFilter = (p: StockPrediction) =>
    p.decision !== 'SELL' &&
    p.decision !== 'STRONG_SELL' &&
    (p.risk.downsideProbability ?? 1) <= 0.55 &&
    (p.risk.volatility ?? 1) <= 0.04 &&
    (p.risk.maxDrawdown60d ?? 0) <= 0.2;

  let pool = all.filter((p) => lowVolFilter(p) && (p.risk.betaNifty ?? 1.0) <= 1.05);
  if (pool.length < 5) {
    pool = all.filter(lowVolFilter);
  }
  if (pool.length < 5) {
    pool = all.filter((p) => p.decision !== 'SELL' && p.decision !== 'STRONG_SELL');
  }
  if (pool.length === 0) pool = [...all];

  // Rank primarily by defensive risk-adjusted strength: calibrated prob, lower beta & lower composite risk
  const byProb = [...pool].sort(
    (a, b) => (b.prediction['5d'].calibratedProbability || 0) - (a.prediction['5d'].calibratedProbability || 0),
  );
  const total = byProb.length;

  const scored = byProb.map((p, idx) => {
    const rankPct = total > 1 ? (total - idx) / total : 1;
    const exp = p.prediction['5d'].expectedReturn || 0;
    const vol = Math.max(0.005, p.risk.volatility || 0.02);
    const infoRatio = Math.max(-0.5, Math.min(0.5, (exp - 0.0013) / vol));
    const beta = p.risk.betaNifty ?? 1.0;
    const riskPenalty = ((p.risk.compositeRiskScore ?? 40) / 100) * 0.2;
    const defensiveBonus = (beta <= 1.0 ? 0.15 : -Math.max(0, (beta - 1.05) * 0.25)) - riskPenalty;
    const compositeScore = round(rankPct * (1 + infoRatio) + defensiveBonus, 4);
    const sortino = round(exp / Math.max(0.01, p.risk.downsideDeviation || vol * 0.7), 2);

    return {
      score: compositeScore,
      sortino,
      rankPct,
      prediction: {
        ...p,
        ranking: {
          rank: 0,
          percentile: round(rankPct * 100, 1),
          universeSize: total,
          breakdown: {
            expectedValue: round(exp * 100, 2),
            sortinoRatio: sortino,
            riskScore: p.risk.compositeRiskScore ?? 25,
            liquidityScore: p.risk.liquidityFlag ? 0.3 : 1.0,
            compositeScore,
            explanation: `Defensive AlphaScore ${compositeScore} (Beta ${beta.toFixed(2)}x, Sortino ${sortino})`,
          },
        },
      } satisfies StockPrediction,
    };
  });

  scored.sort((a, b) => b.score - a.score);

  // One per sector first for diversification, up to 8 candidates
  const selected: typeof scored = [];
  const seenSectors = new Set<string>();
  for (const item of scored) {
    const sector = item.prediction.stock.sector || 'OTHER';
    if (!seenSectors.has(sector)) {
      selected.push(item);
      seenSectors.add(sector);
    }
    if (selected.length >= 8) break;
  }
  if (selected.length < 8) {
    for (const item of scored) {
      if (!selected.includes(item)) selected.push(item);
      if (selected.length >= 8) break;
    }
  }

  return selected.map((item, idx) => ({
    ...item.prediction,
    ranking: {
      ...item.prediction.ranking!,
      rank: idx + 1,
      percentile: round(100 - (idx / Math.max(1, scored.length)) * 100, 1),
    },
  }));
}

function selectHighBetaAlpha(all: StockPrediction[]): StockPrediction[] {
  let pool = all.filter(
    (p) =>
      p.decision !== 'SELL' &&
      p.decision !== 'STRONG_SELL' &&
      ((p.risk.betaNifty ?? 1.0) >= 1.0 || (p.risk.volatility ?? 0) >= 0.015),
  );
  if (pool.length < 5) {
    pool = [...all].sort((a, b) => (b.risk.betaNifty ?? 0) - (a.risk.betaNifty ?? 0)).slice(0, 10);
  }

  const scored = pool.map((p) => {
    const pUp = p.prediction['5d'].calibratedProbability;
    const expGain = p.prediction['5d'].expectedGainConditionalUp ?? 0.025;
    const expLoss = p.prediction['5d'].expectedLossConditionalDown ?? 0.02;
    const expectedValue = pUp * expGain - (1 - pUp) * expLoss;
    const rrRatio = p.risk.rewardRiskRatio || 1.5;
    const beta = p.risk.betaNifty ?? 1.0;
    const asymmetry = expLoss > 0 ? expGain / expLoss : 1.5;

    const normBeta = Math.min(1, Math.max(0, (beta - 0.7) / 1.1));
    const normEv = Math.min(1, Math.max(0, (expectedValue + 0.01) / 0.06));
    const normRR = Math.min(1, Math.max(0, rrRatio / 3.0));
    const normAsym = Math.min(1, Math.max(0, asymmetry / 2.5));
    const compositeScore = round(0.35 * normBeta + 0.3 * normEv + 0.2 * normRR + 0.15 * normAsym, 4);

    return {
      score: compositeScore,
      prediction: {
        ...p,
        ranking: {
          rank: 0,
          percentile: 0,
          universeSize: pool.length,
          breakdown: {
            expectedValue: round(expectedValue * 100, 2),
            sortinoRatio: round(expectedValue / Math.max(0.01, p.risk.downsideDeviation ?? 0.02), 2),
            riskScore: p.risk.compositeRiskScore ?? 50,
            liquidityScore: p.risk.liquidityFlag ? 0.5 : 1.0,
            payoffAsymmetry: round(asymmetry, 2),
            relativeStrength: round(beta, 2),
            compositeScore,
            explanation: `High-Beta setup (Beta ${beta.toFixed(2)}x, 1:${rrRatio.toFixed(1)} R:R, ${asymmetry.toFixed(1)}:1 payoff)`,
          },
        },
      } satisfies StockPrediction,
    };
  });

  scored.sort((a, b) => b.score - a.score);
  return scored.slice(0, 8).map((item, idx) => ({
    ...item.prediction,
    ranking: {
      ...item.prediction.ranking!,
      rank: idx + 1,
      percentile: round(100 - (idx / Math.max(1, scored.length)) * 100, 1),
    },
  }));
}

async function evaluateScreenerSnapshot(): Promise<ScreenerSnapshot> {
  const [benchSeries, ...stockResults] = await Promise.all([
    fetchYahooDailySeries('^NSEI', 'NIFTY 50'),
    ...SCREENING_UNIVERSE.map((m) => fetchYahooDailySeries(m.ticker, m.name)),
  ]);

  if (!benchSeries) {
    return { computedAt: Date.now(), all: [], topRanked: [], highRisk: [] };
  }

  const regime = inferMarketRegime(benchSeries.bars);
  const all: StockPrediction[] = [];
  for (let i = 0; i < SCREENING_UNIVERSE.length; i++) {
    const s = stockResults[i];
    if (s) {
      all.push(buildStockPrediction(SCREENING_UNIVERSE[i], s, benchSeries, regime));
    }
  }

  return {
    computedAt: Date.now(),
    all,
    topRanked: selectTopRankedDefensive(all),
    highRisk: selectHighBetaAlpha(all),
  };
}

export async function getScreenerSnapshot(): Promise<ScreenerSnapshot> {
  const now = Date.now();
  if (gStore.__quantxScreenerCache && now - gStore.__quantxScreenerCache.computedAt < CACHE_TTL_MS) {
    return gStore.__quantxScreenerCache;
  }
  if (!gStore.__quantxScreenerInFlight) {
    gStore.__quantxScreenerInFlight = evaluateScreenerSnapshot()
      .then((snap) => {
        if (snap.all.length > 0) {
          gStore.__quantxScreenerCache = snap;
        }
        return snap;
      })
      .finally(() => {
        gStore.__quantxScreenerInFlight = undefined;
      });
  }
  return gStore.__quantxScreenerInFlight;
}

export async function resolveUniverseScreeningRoute(kind: 'top-ranked' | 'high-risk'): Promise<{
  items: StockPrediction[];
  source: string;
}> {
  const configuredApi = (process.env.API_INTERNAL_URL || process.env.NEXT_PUBLIC_API_URL || '').trim().replace(/\/$/, '');
  const upstreamBase = configuredApi || (process.env.NODE_ENV === 'development' ? 'http://127.0.0.1:3001' : '');

  if (upstreamBase) {
    try {
      const res = await fetch(`${upstreamBase}/prediction/${kind}`, {
        headers: { Accept: 'application/json' },
        signal: AbortSignal.timeout(configuredApi ? 3500 : 1200),
      });
      if (res.ok) {
        const data = await res.json();
        if (Array.isArray(data) && data.length > 0) {
          return { items: data, source: 'NESTJS_ONNX_BACKEND' };
        }
      }
    } catch {
      // Fallback transparently to serverless causal screener
    }
  }

  const snap = await getScreenerSnapshot();
  return {
    items: kind === 'top-ranked' ? snap.topRanked : snap.highRisk,
    source: 'VERCEL_CAUSAL_PAV_SCREENER',
  };
}
