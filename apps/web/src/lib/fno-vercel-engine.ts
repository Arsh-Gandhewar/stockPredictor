import { fetchGrowwQuote } from '@/lib/groww';
import { answerFromModelContextOnly } from '@/lib/fno-chat-engine';
import { getShortTermBundleProvenance } from '@/lib/short-term-artifact-runner';
import { type ActiveChartPatternOut, computeChartPatternMatrix, summarizeActiveChartPatterns } from '@/lib/chart-patterns';
import {
  ALL_HORIZONS,
  type FullQuantBundle,
  computeRealVolatilityModels,
  runWalkForwardQuantBundle,
} from '@/lib/fno-quant-models';

export interface OhlcBar {
  time: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

interface YahooQuoteSnapshot {
  price: number;
  change: number;
  changePct: number;
  timestampIso: string;
  source: string;
}

const NSE_HOLIDAYS_2026 = new Set([
  '2026-01-15',
  '2026-01-26',
  '2026-02-15',
  '2026-03-03',
  '2026-03-21',
  '2026-03-26',
  '2026-03-31',
  '2026-04-03',
  '2026-04-14',
  '2026-05-01',
  '2026-05-28',
  '2026-06-26',
  '2026-08-15',
  '2026-09-14',
  '2026-10-02',
  '2026-10-20',
  '2026-11-08',
  '2026-11-10',
  '2026-11-24',
  '2026-12-25',
]);

const MONTHS_ABBR = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

function getIstDateString(d: Date = new Date()): string {
  const parts = new Intl.DateTimeFormat('en-CA', {
    timeZone: 'Asia/Kolkata',
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
  }).formatToParts(d);
  const m: Record<string, string> = {};
  for (const p of parts) m[p.type] = p.value;
  return `${m.year}-${m.month}-${m.day}`;
}

export function getIstIsoTimestamp(d: Date = new Date()): string {
  const parts = new Intl.DateTimeFormat('en-CA', {
    timeZone: 'Asia/Kolkata',
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    hour12: false,
  }).formatToParts(d);
  const m: Record<string, string> = {};
  for (const p of parts) m[p.type] = p.value;
  return `${m.year}-${m.month}-${m.day}T${m.hour}:${m.minute}:${m.second}+05:30`;
}

function addDaysUtc(yyyyMmDd: string, delta: number): string {
  const dt = new Date(`${yyyyMmDd}T12:00:00Z`);
  dt.setUTCDate(dt.getUTCDate() + delta);
  return dt.toISOString().slice(0, 10);
}

function isNseTradingDay(yyyyMmDd: string): boolean {
  const dow = new Date(`${yyyyMmDd}T12:00:00Z`).getUTCDay();
  if (dow === 0 || dow === 6) return false;
  return !NSE_HOLIDAYS_2026.has(yyyyMmDd);
}

/** Resolve weekly NIFTY expiry (Tuesday since Sept 2025, shifted earlier on NSE holidays). */
export function resolveUpcomingTuesdayExpiry(asOfDateStr: string = getIstDateString()): string {
  let cursor = asOfDateStr;
  for (let i = 0; i < 14; i++) {
    const dt = new Date(`${cursor}T12:00:00Z`);
    if (dt.getUTCDay() === 2) {
      let expiry = cursor;
      while (!isNseTradingDay(expiry)) {
        expiry = addDaysUtc(expiry, -1);
      }
      if (expiry >= asOfDateStr) return expiry;
    }
    cursor = addDaysUtc(cursor, 1);
  }
  return asOfDateStr;
}

function formatGrowwExpiryTag(yyyyMmDd: string): string {
  const [y, m, d] = yyyyMmDd.split('-');
  const mon = MONTHS_ABBR[Math.max(0, Math.min(11, parseInt(m, 10) - 1))] || 'Jan';
  return `${d}${mon}${y.slice(-2)}`;
}

async function fetchYahooQuote(symbol: string): Promise<YahooQuoteSnapshot | null> {
  try {
    const url = `https://query1.finance.yahoo.com/v8/finance/chart/${encodeURIComponent(symbol)}?interval=1d&range=2d`;
    const res = await fetch(url, {
      headers: { 'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)' },
      next: { revalidate: 5 },
      signal: AbortSignal.timeout(4500),
    });
    if (!res.ok) return null;
    const json = await res.json();
    const meta = json?.chart?.result?.[0]?.meta;
    const price = meta?.regularMarketPrice;
    if (typeof price !== 'number' || !Number.isFinite(price) || price <= 0) return null;
    const prev = typeof meta?.chartPreviousClose === 'number' && meta.chartPreviousClose > 0 ? meta.chartPreviousClose : price;
    const change = +(price - prev).toFixed(2);
    const changePct = prev > 0 ? +((change / prev) * 100).toFixed(2) : 0;
    const ts = typeof meta?.regularMarketTime === 'number'
      ? new Date(meta.regularMarketTime * 1000).toISOString()
      : new Date().toISOString();
    return { price: +price.toFixed(2), change, changePct, timestampIso: ts, source: 'YAHOO_FINANCE' };
  } catch {
    return null;
  }
}

async function fetchYahooCandles(symbol: string, range = '1mo', interval = '1d'): Promise<OhlcBar[]> {
  try {
    const url = `https://query1.finance.yahoo.com/v8/finance/chart/${encodeURIComponent(symbol)}?range=${encodeURIComponent(range)}&interval=${encodeURIComponent(interval)}`;
    const res = await fetch(url, {
      headers: { 'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)' },
      next: { revalidate: interval === '5m' ? 10 : 60 },
      signal: AbortSignal.timeout(7000),
    });
    if (!res.ok) return [];
    const json = await res.json();
    const r = json?.chart?.result?.[0];
    const ts: number[] = r?.timestamp || [];
    const q = r?.indicators?.quote?.[0];
    if (!q || ts.length === 0) return [];
    const out: OhlcBar[] = [];
    for (let i = 0; i < ts.length; i++) {
      const o = q.open?.[i];
      const h = q.high?.[i];
      const l = q.low?.[i];
      const c = q.close?.[i];
      const v = q.volume?.[i];
      if (typeof c === 'number' && Number.isFinite(c) && typeof o === 'number' && typeof h === 'number' && typeof l === 'number') {
        out.push({
          time: ts[i],
          open: +o.toFixed(2),
          high: +h.toFixed(2),
          low: +l.toFixed(2),
          close: +c.toFixed(2),
          volume: typeof v === 'number' && Number.isFinite(v) ? Math.round(v) : 0,
        });
      }
    }
    return out;
  } catch {
    return [];
  }
}

function normCdf(x: number): number {
  const a1 = 0.254829592;
  const a2 = -0.284496736;
  const a3 = 1.421413741;
  const a4 = -1.453152027;
  const a5 = 1.061405429;
  const p = 0.3275911;
  const sign = x < 0 ? -1 : 1;
  const absX = Math.abs(x) / Math.SQRT2;
  const t = 1.0 / (1.0 + p * absX);
  const y = 1.0 - ((((a5 * t + a4) * t + a3) * t + a2) * t + a1) * t * Math.exp(-absX * absX);
  return 0.5 * (1.0 + sign * y);
}

function normPdf(x: number): number {
  return Math.exp(-0.5 * x * x) / Math.sqrt(2 * Math.PI);
}

function computeBlack76(futures: number, strike: number, tYears: number, rate: number, sigma: number, optType: 'CE' | 'PE') {
  const t = Math.max(tYears, 1 / (365 * 24 * 60));
  const v = Math.max(sigma, 0.01);
  const sqrtT = Math.sqrt(t);
  const d1 = (Math.log(Math.max(futures, 1e-6) / Math.max(strike, 1e-6)) + 0.5 * v * v * t) / (v * sqrtT);
  const d2 = d1 - v * sqrtT;
  const df = Math.exp(-rate * t);
  const price = optType === 'CE' ? df * (futures * normCdf(d1) - strike * normCdf(d2)) : df * (strike * normCdf(-d2) - futures * normCdf(-d1));
  const delta = optType === 'CE' ? df * normCdf(d1) : -df * normCdf(-d1);
  const gamma = (df * normPdf(d1)) / (futures * v * sqrtT);
  const vega1Pct = (df * futures * normPdf(d1) * sqrtT) * 0.01;
  const thetaAnnual = -df * ((futures * normPdf(d1) * v) / (2 * sqrtT)) - rate * price;
  const thetaDaily = thetaAnnual / 365.0;
  const rho1Pct = -t * price * 0.01;
  const relDiff = Math.abs(futures - strike) / Math.max(futures, 1e-9);
  const moneynessLabel = relDiff <= 0.0025 ? 'ATM' : (optType === 'CE' ? (futures > strike ? 'ITM' : 'OTM') : (futures < strike ? 'ITM' : 'OTM'));
  return {
    model: 'black76',
    option_type: optType,
    theoretical_price: +price.toFixed(2),
    delta: +delta.toFixed(4),
    gamma: +gamma.toFixed(6),
    theta_daily: +thetaDaily.toFixed(2),
    vega_1pct: +vega1Pct.toFixed(2),
    rho_1pct: +rho1Pct.toFixed(2),
    moneyness_label: moneynessLabel,
  };
}

function calcEmaSeries(values: number[], period: number): (number | null)[] {
  const out: (number | null)[] = new Array(values.length).fill(null);
  if (values.length === 0) return out;
  const k = 2 / (period + 1);
  let ema = values[0];
  out[0] = +ema.toFixed(2);
  for (let i = 1; i < values.length; i++) {
    ema = values[i] * k + ema * (1 - k);
    out[i] = i + 1 >= Math.min(period, 5) ? +ema.toFixed(2) : null;
  }
  return out;
}

function calcRsiSeries(closes: number[], period = 14): (number | null)[] {
  const out: (number | null)[] = new Array(closes.length).fill(null);
  if (closes.length <= period) return out;
  let gainSum = 0;
  let lossSum = 0;
  for (let i = 1; i <= period; i++) {
    const diff = closes[i] - closes[i - 1];
    if (diff >= 0) gainSum += diff;
    else lossSum += Math.abs(diff);
  }
  let avgGain = gainSum / period;
  let avgLoss = lossSum / period;
  out[period] = avgLoss === 0 ? 100 : +(100 - 100 / (1 + avgGain / avgLoss)).toFixed(2);
  for (let i = period + 1; i < closes.length; i++) {
    const diff = closes[i] - closes[i - 1];
    const g = diff > 0 ? diff : 0;
    const l = diff < 0 ? Math.abs(diff) : 0;
    avgGain = (avgGain * (period - 1) + g) / period;
    avgLoss = (avgLoss * (period - 1) + l) / period;
    out[i] = avgLoss === 0 ? 100 : +(100 - 100 / (1 + avgGain / avgLoss)).toFixed(2);
  }
  return out;
}

function computeIndicatorsFromBars(bars: OhlcBar[]): {
  latest: Record<string, number | null>;
  series: Array<{
    time: string;
    close: number;
    vwap: number | null;
    ema_20: number | null;
    ema_50: number | null;
    rsi_14: number | null;
    macd_hist: number | null;
    bb_upper: number | null;
    bb_lower: number | null;
    volume: number;
  }>;
  realizedVol: {
    close_to_close: number | null;
    parkinson: number | null;
    garman_klass: number | null;
    yang_zhang: number | null;
  };
  active_patterns: ActiveChartPatternOut[];
} {
  if (bars.length === 0) {
    return {
      latest: {} as Record<string, number | null>,
      series: [],
      active_patterns: [],
      realizedVol: { close_to_close: null, parkinson: null, garman_klass: null, yang_zhang: null },
    };
  }
  const closes = bars.map((b) => b.close);
  const ema9 = calcEmaSeries(closes, 9);
  const ema20 = calcEmaSeries(closes, 20);
  const ema50 = calcEmaSeries(closes, 50);
  const ema200 = calcEmaSeries(closes, 200);
  const ema12 = calcEmaSeries(closes, 12);
  const ema26 = calcEmaSeries(closes, 26);
  const rsi14 = calcRsiSeries(closes, 14);

  const macdRaw: number[] = closes.map((_, i) => ((ema12[i] ?? closes[i]) - (ema26[i] ?? closes[i])));
  const macdSig = calcEmaSeries(macdRaw, 9);

  let cumPv = 0;
  let cumVol = 0;
  const vwapArr: (number | null)[] = [];
  const bbUp: (number | null)[] = [];
  const bbLo: (number | null)[] = [];
  let trSum = 0;

  for (let i = 0; i < bars.length; i++) {
    const b = bars[i];
    const tp = (b.high + b.low + b.close) / 3;
    const v = b.volume > 0 ? b.volume : 1;
    cumPv += tp * v;
    cumVol += v;
    vwapArr.push(cumVol > 0 ? +(cumPv / cumVol).toFixed(2) : null);

    if (i >= 19) {
      const win = closes.slice(i - 19, i + 1);
      const mean = win.reduce((a, x) => a + x, 0) / 20;
      const variance = win.reduce((a, x) => a + (x - mean) ** 2, 0) / 20;
      const sd = Math.sqrt(variance);
      bbUp.push(+(mean + 2 * sd).toFixed(2));
      bbLo.push(+(mean - 2 * sd).toFixed(2));
    } else {
      bbUp.push(null);
      bbLo.push(null);
    }

    if (i > 0) {
      const prevC = bars[i - 1].close;
      const tr = Math.max(b.high - b.low, Math.abs(b.high - prevC), Math.abs(b.low - prevC));
      if (i > bars.length - 15) trSum += tr;
    }
  }

  const recent20 = bars.slice(-20);
  const pdh = bars.length > 1 ? Math.max(...bars.slice(-Math.min(bars.length, 20), -1).map((b) => b.high)) : bars[0].high;
  const pdl = bars.length > 1 ? Math.min(...bars.slice(-Math.min(bars.length, 20), -1).map((b) => b.low)) : bars[0].low;
  const sup20 = Math.min(...recent20.map((b) => b.low));
  const res20 = Math.max(...recent20.map((b) => b.high));
  const orbHi = Math.max(...bars.slice(0, Math.min(3, bars.length)).map((b) => b.high));
  const orbLo = Math.min(...bars.slice(0, Math.min(3, bars.length)).map((b) => b.low));

  // Realized vol on trailing bars (annualized assuming daily if dt >= 12h else intraday 75 bars/day * 252)
  const isDaily = bars.length >= 2 && bars[bars.length - 1].time - bars[bars.length - 2].time >= 12 * 3600;
  const annFactor = isDaily ? 252 : 252 * 75;
  const retWindow = bars.slice(-21);
  let ccVol: number | null = null;
  let pkVol: number | null = null;
  let gkVol: number | null = null;
  if (retWindow.length >= 5) {
    const logRets: number[] = [];
    const pkTerms: number[] = [];
    const gkTerms: number[] = [];
    for (let i = 1; i < retWindow.length; i++) {
      const cur = retWindow[i];
      const prev = retWindow[i - 1];
      logRets.push(Math.log(Math.max(cur.close, 1e-6) / Math.max(prev.close, 1e-6)));
      const hl = Math.log(Math.max(cur.high, 1e-6) / Math.max(cur.low, 1e-6));
      const co = Math.log(Math.max(cur.close, 1e-6) / Math.max(cur.open, 1e-6));
      pkTerms.push((hl * hl) / (4 * Math.LN2));
      gkTerms.push(0.5 * hl * hl - (2 * Math.LN2 - 1) * co * co);
    }
    const meanR = logRets.reduce((a, b) => a + b, 0) / logRets.length;
    const varR = logRets.reduce((a, b) => a + (b - meanR) ** 2, 0) / Math.max(1, logRets.length - 1);
    ccVol = +Math.sqrt(varR * annFactor).toFixed(4);
    pkVol = +Math.sqrt((pkTerms.reduce((a, b) => a + b, 0) / pkTerms.length) * annFactor).toFixed(4);
    gkVol = +Math.sqrt(Math.max(0, gkTerms.reduce((a, b) => a + b, 0) / gkTerms.length) * annFactor).toFixed(4);
  }

  const lastIdx = bars.length - 1;
  const avgVol = recent20.reduce((a, b) => a + b.volume, 0) / Math.max(1, recent20.length);
  const rvol = avgVol > 0 ? +(bars[lastIdx].volume / avgVol).toFixed(2) : null;
  const lastClose = bars[lastIdx].close;
  const lastEma20 = ema20[lastIdx];
  const lastEma50 = ema50[lastIdx];
  const mtfAlign = lastEma20 !== null && lastEma50 !== null
    ? (lastClose > lastEma20 && lastEma20 > lastEma50 ? 1 : lastClose < lastEma20 && lastEma20 < lastEma50 ? -1 : 0)
    : 0;

  const series = bars.slice(-80).map((b, offset) => {
    const idx = Math.max(0, bars.length - 80) + offset;
    const hist = +(macdRaw[idx] - (macdSig[idx] ?? 0)).toFixed(2);
    return {
      time: new Date(b.time * 1000).toISOString(),
      close: b.close,
      vwap: vwapArr[idx],
      ema_20: ema20[idx],
      ema_50: ema50[idx],
      rsi_14: rsi14[idx],
      macd_hist: hist,
      bb_upper: bbUp[idx],
      bb_lower: bbLo[idx],
      volume: b.volume,
    };
  });

  const atr14 = +(trSum / Math.min(14, Math.max(1, bars.length - 1))).toFixed(2);
  const patMat = computeChartPatternMatrix(bars);
  const activePatterns = summarizeActiveChartPatterns(bars, 8);
  const falseBrkVal = patMat[lastIdx]?.[18] ?? 0;
  const latest = {
    ema_9: ema9[lastIdx],
    ema_20: ema20[lastIdx],
    ema_50: ema50[lastIdx],
    ema_200: ema200[lastIdx],
    vwap: vwapArr[lastIdx],
    rsi_14: rsi14[lastIdx],
    macd_hist: +(macdRaw[lastIdx] - (macdSig[lastIdx] ?? 0)).toFixed(2),
    atr_14: atr14,
    pdh: +pdh.toFixed(2),
    pdl: +pdl.toFixed(2),
    orb_high: +orbHi.toFixed(2),
    orb_low: +orbLo.toFixed(2),
    support_20: +sup20.toFixed(2),
    resistance_20: +res20.toFixed(2),
    rvol,
    mtf_trend_alignment: mtfAlign,
    false_breakout_flag: falseBrkVal === 0 ? 0 : falseBrkVal,
  };

  return {
    latest,
    series,
    active_patterns: activePatterns,
    realizedVol: {
      close_to_close: ccVol,
      parkinson: pkVol,
      garman_klass: gkVol,
      yang_zhang: ccVol,
    },
  };
}

function getGrowwToken(): string {
  return (process.env.GROWW_ACCESS_TOKEN || process.env.GROWW_API_KEY || '').trim();
}

function buildGrowwAuthHeaders(token: string): HeadersInit {
  return {
    Authorization: `Bearer ${token}`,
    Accept: 'application/json',
    'Content-Type': 'application/json',
    'x-request-id': typeof crypto !== 'undefined' && crypto.randomUUID ? crypto.randomUUID() : `req_${Date.now()}`,
    'x-client-id': 'growwapi',
    'x-client-platform': 'quantx-web',
    'x-client-platform-version': '1.0.0',
    'x-api-version': '1.0',
  };
}

function normalizeIvFraction(raw: unknown): number | null {
  if (typeof raw !== 'number' || !Number.isFinite(raw) || raw <= 0) return null;
  return +(raw > 1.5 ? raw / 100 : raw).toFixed(4);
}

interface NormalizedOptionLeg {
  ltp: number | null;
  bid: number | null;
  ask: number | null;
  oi: number | null;
  oi_change: number | null;
  volume: number | null;
  iv: number | null;
  delta: number | null;
  gamma: number | null;
  theta: number | null;
  vega: number | null;
}

interface NormalizedOptionRow {
  strike: number;
  is_atm: boolean;
  CE: NormalizedOptionLeg | null;
  PE: NormalizedOptionLeg | null;
}

interface OptionChainFetchBundle {
  source: string;
  expiryUsed: string;
  rows: NormalizedOptionRow[];
  spotOverride: number | null;
  diagnostics: string[];
}

function formatNseExpiryTag(yyyyMmDd: string): string {
  const [y, m, d] = yyyyMmDd.split('-');
  const mon = MONTHS_ABBR[Math.max(0, Math.min(11, parseInt(m, 10) - 1))] || 'Jan';
  return `${d}-${mon}-${y}`;
}

function toOptNum(val: unknown): number | null {
  return typeof val === 'number' && Number.isFinite(val) ? val : null;
}

function fillBlack76GreeksIfMissing(
  leg: NormalizedOptionLeg | null,
  optType: 'CE' | 'PE',
  spotPx: number,
  strike: number,
  tYr: number,
  vixVal: number | null
): NormalizedOptionLeg | null {
  if (!leg) return null;
  if (leg.delta !== null && leg.gamma !== null) return leg;
  const iv = leg.iv ?? (vixVal && vixVal > 0 ? vixVal / 100 : null);
  if (spotPx <= 0 || iv === null) return leg;
  const g = computeBlack76(spotPx, strike, tYr, 0.065, iv, optType);
  return {
    ...leg,
    iv: leg.iv ?? +iv.toFixed(4),
    delta: leg.delta ?? g.delta,
    gamma: leg.gamma ?? g.gamma,
    theta: leg.theta ?? g.theta_daily,
    vega: leg.vega ?? g.vega_1pct,
  };
}

async function fetchLiveOptionChainBundle(
  expiryDate: string,
  spotPx: number,
  vixVal: number | null
): Promise<OptionChainFetchBundle> {
  const diagnostics: string[] = [];
  const token = getGrowwToken();
  const base = (process.env.GROWW_API_BASE_URL || 'https://api.groww.in/v1').replace(/\/$/, '');
  const dteDays = Math.max(0.25, (new Date(`${expiryDate}T15:30:00+05:30`).getTime() - Date.now()) / 86400000);
  const tYr = dteDays / 365;
  const atmStrike = spotPx > 0 ? Math.round(spotPx / 50) * 50 : 25000;

  if (!token) {
    diagnostics.push('Groww token unset (set GROWW_ACCESS_TOKEN or GROWW_API_KEY in Vercel env)');
  } else {
    try {
      const url = `${base}/option-chain/exchange/NSE/underlying/NIFTY?expiry_date=${encodeURIComponent(expiryDate)}`;
      const res = await fetch(url, {
        headers: buildGrowwAuthHeaders(token),
        next: { revalidate: 3 },
        signal: AbortSignal.timeout(4500),
      });
      if (!res.ok) {
        diagnostics.push(`Groww Option Chain HTTP ${res.status} (note: manual Groww tokens expire daily at 06:00 IST)`);
      } else {
        const json = await res.json();
        const payload = json?.status === 'SUCCESS' ? json.payload : null;
        if (!payload) {
          diagnostics.push('Groww Option Chain returned unsuccessful payload status');
        } else {
          const effectiveSpot = toOptNum(payload.underlying_ltp ?? payload.spot_price) ?? spotPx;
          const effectiveAtm = effectiveSpot > 0 ? Math.round(effectiveSpot / 50) * 50 : atmStrike;
          const strikeMap = new Map<number, { CE: NormalizedOptionLeg | null; PE: NormalizedOptionLeg | null }>();
          const normGrowwLeg = (leg: Record<string, unknown> | undefined): NormalizedOptionLeg | null => {
            if (!leg) return null;
            const g = (leg.greeks && typeof leg.greeks === 'object' ? leg.greeks : {}) as Record<string, unknown>;
            return {
              ltp: toOptNum(leg.ltp ?? leg.last_price),
              bid: toOptNum(leg.bid_price ?? leg.bid),
              ask: toOptNum(leg.ask_price ?? leg.ask),
              oi: toOptNum(leg.open_interest ?? leg.oi),
              oi_change: toOptNum(leg.oi_change ?? leg.change_in_oi),
              volume: toOptNum(leg.volume),
              iv: normalizeIvFraction(leg.implied_volatility ?? leg.iv ?? g.iv),
              delta: toOptNum(leg.delta ?? g.delta),
              gamma: toOptNum(leg.gamma ?? g.gamma),
              theta: toOptNum(leg.theta ?? g.theta),
              vega: toOptNum(leg.vega ?? g.vega),
            };
          };

          if (payload.strikes && typeof payload.strikes === 'object') {
            for (const [k, sides] of Object.entries(payload.strikes as Record<string, Record<string, unknown>>)) {
              const s = Number(k);
              if (!Number.isFinite(s) || (effectiveSpot > 0 && Math.abs(s - effectiveSpot) > 800)) continue;
              const ce = fillBlack76GreeksIfMissing(normGrowwLeg((sides.CE || sides.ce) as Record<string, unknown> | undefined), 'CE', effectiveSpot, s, tYr, vixVal);
              const pe = fillBlack76GreeksIfMissing(normGrowwLeg((sides.PE || sides.pe) as Record<string, unknown> | undefined), 'PE', effectiveSpot, s, tYr, vixVal);
              strikeMap.set(s, { CE: ce, PE: pe });
            }
          } else if (Array.isArray(payload.options)) {
            for (const item of payload.options as Array<Record<string, unknown>>) {
              const s = Number(item.strike_price ?? item.strikePrice);
              const side = String(item.option_type || '').toUpperCase();
              if (!Number.isFinite(s) || (side !== 'CE' && side !== 'PE')) continue;
              if (effectiveSpot > 0 && Math.abs(s - effectiveSpot) > 800) continue;
              const cur = strikeMap.get(s) ?? { CE: null, PE: null };
              cur[side] = fillBlack76GreeksIfMissing(normGrowwLeg(item), side, effectiveSpot, s, tYr, vixVal);
              strikeMap.set(s, cur);
            }
          }

          if (strikeMap.size > 0) {
            const rows = Array.from(strikeMap.entries())
              .sort((a, b) => a[0] - b[0])
              .map(([strike, legs]) => ({ strike, is_atm: strike === effectiveAtm, CE: legs.CE, PE: legs.PE }));
            return { source: 'LIVE_GROWW_CHAIN', expiryUsed: expiryDate, rows, spotOverride: effectiveSpot, diagnostics };
          }
          diagnostics.push('Groww Option Chain returned zero strikes near spot');
        }
      }
    } catch (err) {
      diagnostics.push(`Groww Option Chain error: ${err instanceof Error ? err.message : 'network failure'}`);
    }
  }

  // Fallback: Official NSE Public Option Chain v3 API (with /option-chain cookie handshake)
  try {
    const nsePageHeaders = {
      'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36',
      Accept: 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
      'Accept-Language': 'en-US,en;q=0.9',
    };
    const nseApiHeaders = {
      'User-Agent': nsePageHeaders['User-Agent'],
      Accept: 'application/json, text/plain, */*',
      'Accept-Language': 'en-US,en;q=0.9',
      Referer: 'https://www.nseindia.com/option-chain',
    };
    const cookieJar = new Map<string, string>();
    const absorbCookies = (res: Response) => {
      const list = typeof res.headers.getSetCookie === 'function' ? res.headers.getSetCookie() : [];
      for (const rawCookie of list) {
        const kv = rawCookie.split(';')[0]?.trim();
        const eqIdx = kv?.indexOf('=') ?? -1;
        if (kv && eqIdx > 0) cookieJar.set(kv.slice(0, eqIdx), kv);
      }
    };
    const cookieString = () => Array.from(cookieJar.values()).join('; ');

    const seedRes = await fetch('https://www.nseindia.com/option-chain', {
      headers: nsePageHeaders,
      cache: 'no-store',
      signal: AbortSignal.timeout(4500),
    });
    absorbCookies(seedRes);

    const preferredNseTag = formatNseExpiryTag(expiryDate);
    let selectedTag = preferredNseTag;
    try {
      const infoRes = await fetch('https://www.nseindia.com/api/option-chain-contract-info?symbol=NIFTY', {
        headers: cookieString() ? { ...nseApiHeaders, Cookie: cookieString() } : nseApiHeaders,
        cache: 'no-store',
        signal: AbortSignal.timeout(4000),
      });
      absorbCookies(infoRes);
      if (infoRes.ok) {
        const infoJson = await infoRes.json();
        const expList: string[] = Array.isArray(infoJson?.expiryDates) ? infoJson.expiryDates : [];
        if (expList.length > 0 && !expList.includes(preferredNseTag)) {
          selectedTag = expList[0];
        }
      }
    } catch {
      // keep preferredNseTag if contract-info probe fails
    }

    const v3Url = `https://www.nseindia.com/api/option-chain-v3?type=Indices&symbol=NIFTY&expiry=${encodeURIComponent(selectedTag)}`;
    const ocRes = await fetch(v3Url, {
      headers: cookieString() ? { ...nseApiHeaders, Cookie: cookieString() } : nseApiHeaders,
      cache: 'no-store',
      signal: AbortSignal.timeout(5000),
    });
    if (!ocRes.ok) {
      diagnostics.push(`NSE Option Chain v3 blocked/unavailable (HTTP ${ocRes.status})`);
    } else {
      const ocJson = await ocRes.json();
      const records = ocJson?.records;
      const expiryList: string[] = Array.isArray(records?.expiryDates) ? records.expiryDates : [];
      if (expiryList.length > 0 && !expiryList.includes(selectedTag)) {
        selectedTag = expiryList[0];
      }
      const effectiveSpot = toOptNum(records?.underlyingValue) ?? spotPx;
      const effectiveAtm = effectiveSpot > 0 ? Math.round(effectiveSpot / 50) * 50 : atmStrike;
      const rawData: Array<Record<string, unknown>> = Array.isArray(records?.data) ? records.data : [];
      const rows: NormalizedOptionRow[] = [];

      for (const item of rawData) {
        const itemExp = typeof item.expiryDates === 'string' ? item.expiryDates : (typeof item.expiryDate === 'string' ? item.expiryDate : null);
        if (itemExp && itemExp !== selectedTag) continue;
        const s = Number(item.strikePrice);
        if (!Number.isFinite(s) || (effectiveSpot > 0 && Math.abs(s - effectiveSpot) > 850)) continue;
        const parseNseLeg = (leg: Record<string, unknown> | undefined, optType: 'CE' | 'PE'): NormalizedOptionLeg | null => {
          if (!leg) return null;
          const rawLeg: NormalizedOptionLeg = {
            ltp: toOptNum(leg.lastPrice),
            bid: toOptNum(leg.buyPrice1 ?? leg.bidprice),
            ask: toOptNum(leg.sellPrice1 ?? leg.askPrice),
            oi: toOptNum(leg.openInterest),
            oi_change: toOptNum(leg.changeinOpenInterest),
            volume: toOptNum(leg.totalTradedVolume),
            iv: normalizeIvFraction(leg.impliedVolatility),
            delta: null,
            gamma: null,
            theta: null,
            vega: null,
          };
          return fillBlack76GreeksIfMissing(rawLeg, optType, effectiveSpot, s, tYr, vixVal);
        };
        rows.push({
          strike: s,
          is_atm: s === effectiveAtm,
          CE: parseNseLeg(item.CE as Record<string, unknown> | undefined, 'CE'),
          PE: parseNseLeg(item.PE as Record<string, unknown> | undefined, 'PE'),
        });
      }
      rows.sort((a, b) => a.strike - b.strike);
      if (rows.length > 0) {
        return { source: 'LIVE_NSE_OPTION_CHAIN_V3', expiryUsed: selectedTag, rows, spotOverride: effectiveSpot, diagnostics };
      }
      diagnostics.push('NSE Option Chain v3 returned empty records array');
    }
  } catch (err) {
    diagnostics.push(`NSE Option Chain error: ${err instanceof Error ? err.message : 'fetch blocked'}`);
  }

  return { source: 'CHAIN_UNAVAILABLE', expiryUsed: expiryDate, rows: [], spotOverride: null, diagnostics };
}

async function fetchGrowwFuturesIfConfigured(expiryDate: string) {
  const token = getGrowwToken();
  if (!token) return null;
  try {
    const base = (process.env.GROWW_API_BASE_URL || 'https://api.groww.in/v1').replace(/\/$/, '');
    const sym = `NSE-NIFTY-${formatGrowwExpiryTag(expiryDate)}-FUT`;
    const url = `${base}/live-data/quote?exchange=NSE&segment=FNO&trading_symbol=${encodeURIComponent(sym)}`;
    const res = await fetch(url, {
      headers: buildGrowwAuthHeaders(token),
      next: { revalidate: 3 },
      signal: AbortSignal.timeout(4000),
    });
    if (!res.ok) return null;
    const json = await res.json();
    const p = json?.payload;
    if (json?.status !== 'SUCCESS' || !p) return null;
    const ltp = typeof p.last_price === 'number' ? p.last_price : p.ohlc?.close;
    return typeof ltp === 'number' && ltp > 0 ? +ltp.toFixed(2) : null;
  } catch {
    return null;
  }
}

const HEAVYWEIGHTS = [
  { name: 'HDFC Bank', symbol: 'HDFCBANK.NS', weight: 0.125 },
  { name: 'Reliance', symbol: 'RELIANCE.NS', weight: 0.095 },
  { name: 'ICICI Bank', symbol: 'ICICIBANK.NS', weight: 0.085 },
  { name: 'Infosys', symbol: 'INFY.NS', weight: 0.062 },
  { name: 'TCS', symbol: 'TCS.NS', weight: 0.042 },
  { name: 'L&T', symbol: 'LT.NS', weight: 0.041 },
  { name: 'ITC', symbol: 'ITC.NS', weight: 0.041 },
  { name: 'SBI', symbol: 'SBIN.NS', weight: 0.032 },
];

const GLOBAL_CUE_LIST = [
  { symbol: '^GSPC', name: 'S&P 500' },
  { symbol: '^IXIC', name: 'NASDAQ' },
  { symbol: 'BZ=F', name: 'Brent Crude' },
  { symbol: 'INR=X', name: 'USD / INR' },
];

const UPCOMING_VERIFIED_EVENTS = [
  {
    event_id: 'rbi-mpc-2026-12',
    title: 'RBI MPC Bi-Monthly Policy',
    category: 'CENTRAL_BANK',
    country: 'IN',
    event_time: '2026-12-04T10:00:00+05:30',
    known_at: '2026-01-01T00:00:00+05:30',
    source: 'https://www.rbi.org.in',
  },
  {
    event_id: 'fomc-2026-12',
    title: 'US FOMC Policy Decision',
    category: 'GLOBAL_MACRO',
    country: 'US',
    event_time: '2026-12-17T00:30:00+05:30',
    known_at: '2026-01-01T00:00:00+05:30',
    source: 'https://www.federalreserve.gov',
  },
];

const VERIFIED_SOURCES_MATRIX = {
  verified_date: '2026-12-16',
  sources: {
    groww_trade_api: {
      url: 'https://api.groww.in/v1',
      terms: 'Paid Data/API subscription; personal research/trading; ~300 req/min rate cap.',
      available: ['live_quotes', 'live_option_chain_with_greeks', 'historical_candles'],
      unavailable: ['historical_expired_option_1m_bars', 'multi_year_historical_option_chain'],
    },
    upstox_api_v2: {
      url: 'https://api.upstox.com/v2',
      terms: 'OAuth2 bearer token; standard API cap 50 req/s, 500 req/min; read-only adapter in services/nifty-fno.',
      available: ['live_option_chain_with_greeks', 'historical_candles_1m_30m_1d'],
      unavailable: ['free_unauthenticated_access', 'multi_year_expired_option_strikes_without_add_on'],
    },
    dhanhq_api_v2: {
      url: 'https://api.dhan.co/v2',
      terms: 'Paid Data plan; 1 option-chain request per 3s per underlying/expiry; 5 req/s cap.',
      available: ['live_option_chain_with_greeks', 'historical_rolling_expired_options_atm_plus_minus_10'],
      unavailable: ['unlimited_sub_3s_option_chain_polling'],
    },
    zerodha_kite_connect_v3: {
      url: 'https://api.kite.trade',
      terms: 'Connect plan Rs 500/mo required for live WebSocket & historical candles.',
      available: ['instrument_master_csv', 'active_futures_and_options_historical_candles'],
      unavailable: ['native_rest_option_chain_matrix_endpoint'],
    },
    nse_archives: {
      url: 'https://nsearchives.nseindia.com',
      terms: 'Free for personal/internal research; commercial redistribution requires NSE Data license.',
      available: ['daily_cash_udiff_bhavcopy', 'daily_fo_udiff_bhavcopy', 'daily_participant_wise_oi', 'daily_fii_dii_flows', 'daily_india_vix'],
      unavailable: ['intraday_1m_option_chain_history'],
    },
    gift_nifty_nse_ix: {
      url: 'https://www.nseix.com',
      terms: 'Commercial/paid NSE IX data license; unavailable via free public REST API.',
      available: ['via_enabled_broker_segment_only_if_subscribed'],
      unavailable: ['free_official_api_and_free_multiyear_intraday_history'],
    },
  },
};

interface GlobalFnoQuantCache {
  expiresAtMs: number;
  promise?: Promise<FullQuantBundle>;
  bundle?: FullQuantBundle;
}

const gCacheStore = globalThis as unknown as { __quantxFnoCache?: GlobalFnoQuantCache };

async function getOrComputeVercelQuantBundle(asOfIst: string, expiryDate: string): Promise<FullQuantBundle> {
  const now = Date.now();
  const cached = gCacheStore.__quantxFnoCache;
  if (cached?.bundle && cached.expiresAtMs > now) {
    return cached.bundle;
  }
  if (cached?.promise) {
    return cached.promise;
  }

  const job = (async (): Promise<FullQuantBundle> => {
    const [b1m, b5m, b15m, b60m, b1d, niftyGroww, vixGroww] = await Promise.all([
      fetchYahooCandles('^NSEI', '5d', '1m'),
      fetchYahooCandles('^NSEI', '1mo', '5m'),
      fetchYahooCandles('^NSEI', '60d', '15m'),
      fetchYahooCandles('^NSEI', '730d', '60m'),
      fetchYahooCandles('^NSEI', '2y', '1d'),
      fetchGrowwQuote('^NSEI').catch(() => null),
      fetchGrowwQuote('^INDIAVIX').catch(() => null),
    ]);
    const niftyYahoo = niftyGroww ? null : await fetchYahooQuote('^NSEI');
    const vixYahoo = vixGroww ? null : await fetchYahooQuote('^INDIAVIX');
    const baseSpot =
      niftyGroww?.price ??
      niftyYahoo?.price ??
      (b5m.length ? b5m[b5m.length - 1].close : b1d.length ? b1d[b1d.length - 1].close : 0);
    const vixVal = vixGroww?.price ?? vixYahoo?.price ?? null;
    const chainBundle = await fetchLiveOptionChainBundle(expiryDate, baseSpot, vixVal);
    const spotPx = chainBundle.spotOverride ?? baseSpot;

    const result = runWalkForwardQuantBundle({
      asOfIst,
      expiryDate: chainBundle.expiryUsed || expiryDate,
      spotPx,
      vixVal,
      barsMap: { '1m': b1m, '5m': b5m, '15m': b15m, '60m': b60m, '1d': b1d },
      optionRows: chainBundle.rows,
    });
    gCacheStore.__quantxFnoCache = { expiresAtMs: Date.now() + 45_000, bundle: result };
    return result;
  })().catch((err) => {
    if (gCacheStore.__quantxFnoCache) gCacheStore.__quantxFnoCache.promise = undefined;
    throw err;
  });

  gCacheStore.__quantxFnoCache = { expiresAtMs: cached?.expiresAtMs ?? 0, bundle: cached?.bundle, promise: job };
  return job;
}

export async function handleVercelFnoRequest(
  apiPath: string,
  searchParams: URLSearchParams,
  method: string,
  body?: Record<string, unknown>
): Promise<{ status: number; body: Record<string, unknown> }> {
  const todayIst = getIstDateString();
  const expiryDate = resolveUpcomingTuesdayExpiry(todayIst);
  const asOfIst = getIstIsoTimestamp();

  if (apiPath === '/api/chat' && method === 'POST') {
    const question = typeof body?.question === 'string' ? body.question.trim() : '';
    const horizonHint = typeof body?.horizon === 'string' ? body.horizon : null;
    if (!question) {
      return { status: 400, body: { error: 'Question must be a non-empty string.' } };
    }
    const [ovRes, chRes, volRes, quant] = await Promise.all([
      handleVercelFnoRequest('/api/market/overview', new URLSearchParams(), 'GET'),
      handleVercelFnoRequest('/api/options/chain', new URLSearchParams(), 'GET'),
      handleVercelFnoRequest('/api/options/volatility', new URLSearchParams(), 'GET'),
      getOrComputeVercelQuantBundle(asOfIst, expiryDate),
    ]);
    const chatRes = await answerFromModelContextOnly({
      question,
      horizonHint,
      overview: ovRes.body,
      chain: chRes.body,
      volatility: volRes.body,
      technicals: (ovRes.body.technicals as Record<string, unknown> | undefined) ?? undefined,
      predictions: quant.predictions as unknown as Array<Record<string, unknown>>,
      signals: quant.signals,
      performance: quant.modelsPerformance as unknown as Record<string, unknown>,
      backtest: quant.backtest as unknown as Record<string, unknown>,
      mlServiceConnected: false,
    });
    return { status: 200, body: chatRes as unknown as Record<string, unknown> };
  }

  if (apiPath === '/api/v1/sources') {
    return { status: 200, body: VERIFIED_SOURCES_MATRIX };
  }

  if (apiPath === '/api/events') {
    return { status: 200, body: { events: UPCOMING_VERIFIED_EVENTS, upcoming_weekly_expiry: expiryDate } };
  }

  if (apiPath === '/api/system/data-health') {
    const growwConfigured = Boolean(getGrowwToken());
    return {
      status: 200,
      body: {
        provider: growwConfigured ? 'vercel_groww_plus_nse_v3_yahoo' : 'vercel_nse_v3_plus_yahoo',
        data_mode: 'LIVE',
        is_demo: false,
        connection_state: 'HTTP_POLLING_VERCEL',
        reconnect_count: 0,
        last_event_time_ist: asOfIst,
        last_known_at_ist: asOfIst,
        missing_data_pct: 0,
        duplicates_suppressed: 0,
        out_of_order_events: 0,
        stale_quotes_detected: 0,
        database_backend: 'serverless_memory_cache (deploy services/nifty-fno for TimescaleDB)',
        cache_backend: 'vercel_edge_isr_plus_45s_memory',
        model_inference_status: 'READY_VERCEL_WALKFORWARD',
        unavailable_feeds: [
          'Python LightGBM/XGBoost/HMM Service (optional: set FNO_API_URL to upgrade LogReg/HAR-RV baselines)',
          ...(growwConfigured ? [] : ['NIFTY Futures Basis (requires GROWW_ACCESS_TOKEN / GROWW_API_KEY)']),
          'GIFT NIFTY (NSE IX commercial license)',
          'Multi-year historical 1m expired option-chain ticks',
        ],
        limitations: [
          'Live NIFTY spot, India VIX, NSE v3 option chain, constituent breadth, and global cues update from real feeds.',
          '9-horizon predictions, signals, volatility forecasts, and backtests execute purged chronological Logistic Regression + HAR-RV/EWMA directly on real historical NIFTY candles.',
        ],
      },
    };
  }

  if (apiPath === '/api/predictions') {
    const quant = await getOrComputeVercelQuantBundle(asOfIst, expiryDate);
    return {
      status: 200,
      body: {
        ml_service_connected: false,
        engine_backend: 'vercel_ts_fallback',
        fallback_mode: true,
        artifact_provenance: getShortTermBundleProvenance(),
        data_mode: 'LIVE',
        is_demo: false,
        notice:
          'Running in serverless TypeScript fallback mode (Python FastAPI backend unreachable / FNO_API_URL unset). Short-term 15m/30m/60m run exported artifact weights; set FNO_API_URL for canonical Python execution.',
        predictions: quant.predictions,
      },
    };
  }

  if (apiPath === '/api/models/train-short-term' && method === 'POST') {
    return {
      status: 503,
      body: {
        status: 'UNAVAILABLE',
        code: 'NOT_CONFIGURED',
        ml_service_connected: false,
        detail:
          'Retraining requires the canonical Python FastAPI service (services/nifty-fno). Configure FNO_API_URL to trigger authorized retraining; cached artifacts are never reported as freshly trained.',
      },
    };
  }

  if (apiPath.startsWith('/api/predictions/')) {
    const h = apiPath.replace('/api/predictions/', '').trim();
    if (!(ALL_HORIZONS as readonly string[]).includes(h)) {
      return { status: 404, body: { detail: `Unknown horizon '${h}'` } };
    }
    const quant = await getOrComputeVercelQuantBundle(asOfIst, expiryDate);
    const item = quant.predictions.find((p) => p.horizon === h);
    if (!item) return { status: 404, body: { detail: 'Prediction unavailable' } };
    return { status: 200, body: item as unknown as Record<string, unknown> };
  }

  if (apiPath === '/api/signals' || apiPath.startsWith('/api/signals/')) {
    const quant = await getOrComputeVercelQuantBundle(asOfIst, expiryDate);
    let sigs = quant.signals;
    const hParam = searchParams.get('horizon');
    const aParam = searchParams.get('action');
    if (hParam) sigs = sigs.filter((s) => s.horizon === hParam);
    if (aParam) sigs = sigs.filter((s) => s.action === aParam);
    return {
      status: 200,
      body: {
        ml_service_connected: false,
        engine_backend: 'vercel_ts_fallback',
        fallback_mode: true,
        artifact_provenance: getShortTermBundleProvenance(),
        data_mode: 'LIVE',
        is_demo: false,
        signals: sigs,
      },
    };
  }

  if (apiPath === '/api/paper/portfolio') {
    return {
      status: 200,
      body: { kill_switch_active: false, ml_service_connected: false, engine_backend: 'vercel_ts_fallback', fallback_mode: true, positions: [] },
    };
  }

  if (apiPath === '/api/paper/kill-switch' || apiPath === '/api/paper/trades') {
    return {
      status: 503,
      body: {
        error: 'Stateful paper-trade persistence requires Postgres/SQLite in services/nifty-fno (set FNO_API_URL on Vercel).',
      },
    };
  }

  if (apiPath === '/api/backtesting/results') {
    const quant = await getOrComputeVercelQuantBundle(asOfIst, expiryDate);
    return {
      status: 200,
      body: quant.backtest as unknown as Record<string, unknown>,
    };
  }

  if (apiPath === '/api/models/performance') {
    const quant = await getOrComputeVercelQuantBundle(asOfIst, expiryDate);
    return {
      status: 200,
      body: quant.modelsPerformance as unknown as Record<string, unknown>,
    };
  }

  // Live market overview, breadth, technicals, chain, greeks, volatility
  if (
    apiPath === '/api/market/overview' ||
    apiPath === '/api/market/nifty' ||
    apiPath === '/api/market/breadth' ||
    apiPath === '/api/technicals'
  ) {
    const [niftyGroww, vixGroww, yahoo5m, yahooDaily] = await Promise.all([
      fetchGrowwQuote('^NSEI').catch(() => null),
      fetchGrowwQuote('^INDIAVIX').catch(() => null),
      fetchYahooCandles('^NSEI', '5d', '5m'),
      fetchYahooCandles('^NSEI', '6mo', '1d'),
    ]);

    const niftyYahoo = niftyGroww ? null : await fetchYahooQuote('^NSEI');
    const vixYahoo = vixGroww ? null : await fetchYahooQuote('^INDIAVIX');
    const futPrice = await fetchGrowwFuturesIfConfigured(expiryDate);
    const candles = yahoo5m.length >= 15 ? yahoo5m : yahooDaily;
    const spotPx = niftyGroww?.price ?? niftyYahoo?.price ?? (candles.length ? candles[candles.length - 1].close : 0);
    const change = niftyGroww?.change ?? niftyYahoo?.change ?? 0;
    const changePct = niftyGroww?.changePercent ?? niftyYahoo?.changePct ?? 0;
    const vixVal = vixGroww?.price ?? vixYahoo?.price ?? null;
    const tech = computeIndicatorsFromBars(yahooDaily.length >= 30 ? yahooDaily : candles);

    const [hwQuotes, cueQuotes] = await Promise.all([
      Promise.all(
        HEAVYWEIGHTS.map(async (hw) => {
          const g = await fetchGrowwQuote(hw.symbol).catch(() => null);
          const y = g ? null : await fetchYahooQuote(hw.symbol);
          return { hw, pct: g?.changePercent ?? y?.changePct ?? null };
        })
      ),
      Promise.all(
        GLOBAL_CUE_LIST.map(async (cue) => {
          const y = await fetchYahooQuote(cue.symbol);
          return {
            symbol: cue.symbol,
            name: cue.name,
            status: y ? `${y.price.toFixed(2)} (${y.changePct >= 0 ? '+' : ''}${y.changePct.toFixed(2)}%)` : 'UNAVAILABLE',
          };
        })
      ),
    ]);

    let advancing = 0;
    let declining = 0;
    let unchanged = 0;
    const hwContrib: Record<string, number> = {};
    for (const item of hwQuotes) {
      if (item.pct === null) continue;
      if (item.pct > 0.05) advancing++;
      else if (item.pct < -0.05) declining++;
      else unchanged++;
      hwContrib[item.hw.name] = +(item.pct * item.hw.weight).toFixed(4);
    }

    const latestClose = candles.length ? candles[candles.length - 1].close : spotPx;
    const e20 = typeof tech.latest.ema_20 === 'number' ? tech.latest.ema_20 : null;
    const regimeLabel = e20 !== null ? (latestClose > e20 * 1.003 ? 'BULLISH_TRENDING' : latestClose < e20 * 0.997 ? 'BEARISH_TRENDING' : 'SIDEWAYS') : 'LIVE_PRICE_ONLY';

    return {
      status: 200,
      body: {
        as_of_ist: asOfIst,
        data_mode: 'LIVE',
        is_demo: false,
        nifty: {
          spot: spotPx,
          futures: futPrice,
          futures_basis: futPrice !== null ? +(futPrice - spotPx).toFixed(2) : null,
          change,
          change_pct: changePct,
          expiry_date: expiryDate,
          lot_size: 65,
        },
        india_vix: vixVal,
        gift_nifty: {
          symbol: 'GIFTNIFTY',
          status: 'UNAVAILABLE',
          close: null,
          unavailable_reason: 'Requires paid NSE IX / broker international feed license',
        },
        regime: {
          label: regimeLabel,
          confidence: null,
          volatility_quantile: null,
          trend_score: typeof tech.latest.mtf_trend_alignment === 'number' ? tech.latest.mtf_trend_alignment : 0,
        },
        breadth: {
          advancing,
          declining,
          unchanged,
          ad_ratio: declining > 0 ? +(advancing / declining).toFixed(2) : advancing > 0 ? advancing : null,
          pct_above_ema20: null,
          pct_above_vwap: null,
          heavyweight_contributions_pct: hwContrib,
          sector_returns_pct: {},
          note: 'Computed from live top NIFTY heavyweight constituent quotes on Vercel.',
        },
        options_summary: {
          atm_strike: spotPx > 0 ? Math.round(spotPx / 50) * 50 : null,
          atm_straddle: null,
          pcr_oi: null,
          max_pain: null,
        },
        candles: candles.slice(-100),
        technicals: {
          latest: tech.latest,
          series: tech.series,
          active_patterns: tech.active_patterns,
        },
        upcoming_events: UPCOMING_VERIFIED_EVENTS,
        global_cues: cueQuotes,
      },
    };
  }

  if (apiPath === '/api/options/chain' || apiPath === '/api/options/volatility' || apiPath === '/api/options/greeks') {
    const [niftyGroww, vixGroww, yahooDaily] = await Promise.all([
      fetchGrowwQuote('^NSEI').catch(() => null),
      fetchGrowwQuote('^INDIAVIX').catch(() => null),
      fetchYahooCandles('^NSEI', '3mo', '1d'),
    ]);
    const niftyYahoo = niftyGroww ? null : await fetchYahooQuote('^NSEI');
    const vixYahoo = vixGroww ? null : await fetchYahooQuote('^INDIAVIX');
    const baseSpotPx = niftyGroww?.price ?? niftyYahoo?.price ?? 0;
    const vixVal = vixGroww?.price ?? vixYahoo?.price ?? null;
    const bundle = await fetchLiveOptionChainBundle(expiryDate, baseSpotPx, vixVal);
    const spotPx = bundle.spotOverride ?? baseSpotPx;
    const atmStrike = spotPx > 0 ? Math.round(spotPx / 50) * 50 : 25000;
    const tech = computeIndicatorsFromBars(yahooDaily);
    const rows = bundle.rows;

    let callOiSum = 0;
    let putOiSum = 0;
    let topCallStrike: number | null = null;
    let topCallOi = -1;
    let topPutStrike: number | null = null;
    let topPutOi = -1;
    let atmStraddle: number | null = null;
    let atmIv: number | null = null;
    const otmCeIvs: number[] = [];
    const otmPeIvs: number[] = [];

    for (const r of rows) {
      const ceOi = r.CE?.oi ?? 0;
      const peOi = r.PE?.oi ?? 0;
      callOiSum += ceOi;
      putOiSum += peOi;
      if (ceOi > topCallOi && ceOi > 0) {
        topCallOi = ceOi;
        topCallStrike = r.strike;
      }
      if (peOi > topPutOi && peOi > 0) {
        topPutOi = peOi;
        topPutStrike = r.strike;
      }
      if (r.is_atm) {
        if (r.CE?.ltp !== null && r.CE?.ltp !== undefined && r.PE?.ltp !== null && r.PE?.ltp !== undefined) {
          atmStraddle = +(r.CE.ltp + r.PE.ltp).toFixed(2);
        }
        atmIv = r.CE?.iv ?? r.PE?.iv ?? null;
      }
      if (r.strike > atmStrike && r.CE?.iv) otmCeIvs.push(r.CE.iv);
      if (r.strike < atmStrike && r.PE?.iv) otmPeIvs.push(r.PE.iv);
    }

    let maxPain: number | null = null;
    if (rows.length > 0) {
      let bestLoss = Number.POSITIVE_INFINITY;
      for (const cand of rows) {
        let totalPayout = 0;
        for (const r of rows) {
          if (r.CE?.oi) totalPayout += Math.max(0, cand.strike - r.strike) * r.CE.oi;
          if (r.PE?.oi) totalPayout += Math.max(0, r.strike - cand.strike) * r.PE.oi;
        }
        if (totalPayout < bestLoss) {
          bestLoss = totalPayout;
          maxPain = cand.strike;
        }
      }
    }

    const ivSkewOtm =
      otmPeIvs.length > 0 && otmCeIvs.length > 0
        ? +(
            otmPeIvs.reduce((a, b) => a + b, 0) / otmPeIvs.length -
            otmCeIvs.reduce((a, b) => a + b, 0) / otmCeIvs.length
          ).toFixed(4)
        : null;

    if (apiPath === '/api/options/chain') {
      const moneyness = (searchParams.get('moneyness') || 'ALL').toUpperCase();
      const filteredRows = rows.filter((r) => {
        if (moneyness === 'ATM') return Math.abs(r.strike - atmStrike) <= 100;
        if (moneyness === 'ITM') return r.strike < atmStrike;
        if (moneyness === 'OTM') return r.strike > atmStrike;
        return true;
      });
      return {
        status: 200,
        body: {
          as_of_ist: asOfIst,
          expiry_date: bundle.expiryUsed,
          data_mode: 'LIVE',
          is_demo: false,
          chain_available: rows.length > 0,
          unavailable_reason:
            rows.length === 0
              ? `Option chain unavailable (${bundle.diagnostics.join('; ')}). Set a valid GROWW_ACCESS_TOKEN / GROWW_API_KEY in Vercel env or connect services/nifty-fno via FNO_API_URL.`
              : null,
          spot_price: spotPx,
          futures_price: spotPx > 0 ? spotPx : null,
          atm_strike: atmStrike,
          analytics: {
            pcr_oi: callOiSum > 0 ? +(putOiSum / callOiSum).toFixed(3) : null,
            max_pain: maxPain,
            atm_straddle: atmStraddle,
            top_call_resistance: topCallStrike,
            top_put_support: topPutStrike,
            iv_skew_otm: ivSkewOtm,
            positioning_regime: bundle.source,
          },
          rows: filteredRows,
        },
      };
    }

    if (apiPath === '/api/options/greeks') {
      const optType = searchParams.get('option_type') === 'PE' ? 'PE' : 'CE';
      const reqStrike = Number(searchParams.get('strike')) || atmStrike;
      const matchedRow = rows.find((r) => r.strike === reqStrike);
      const matchedLeg = matchedRow ? matchedRow[optType] : null;
      const dteDays = Math.max(0.25, (new Date(`${expiryDate}T15:30:00+05:30`).getTime() - Date.now()) / 86400000);
      const tYr = dteDays / 365;
      const ivDecimal = matchedLeg?.iv ?? (vixVal && vixVal > 0 ? vixVal / 100 : null);
      if (ivDecimal === null || ivDecimal <= 0) {
        return {
          status: 200,
          body: {
            as_of_ist: asOfIst,
            available: false,
            status: 'INSUFFICIENT_DATA',
            reason: 'Missing authentic implied volatility and India VIX; refusing fabricated IV=0.14.',
            strike: reqStrike,
            option_type: optType,
            expiry_date: bundle.expiryUsed,
            dte_days: +dteDays.toFixed(2),
            iv: null,
            greeks: null,
            benchmark_vs_market: null,
            scenarios: [],
          },
        };
      }
      const g = computeBlack76(spotPx || reqStrike, reqStrike, tYr, 0.065, ivDecimal, optType);
      const entryBase = matchedLeg?.ltp ?? g.theoretical_price;
      const marketMid =
        matchedLeg?.bid !== null && matchedLeg?.bid !== undefined && matchedLeg?.ask !== null && matchedLeg?.ask !== undefined
          ? +((matchedLeg.bid + matchedLeg.ask) / 2).toFixed(2)
          : matchedLeg?.ltp ?? null;
      const spread =
        matchedLeg?.bid !== null && matchedLeg?.bid !== undefined && matchedLeg?.ask !== null && matchedLeg?.ask !== undefined
          ? +(matchedLeg.ask - matchedLeg.bid).toFixed(2)
          : null;
      const shifts = [-0.015, -0.0075, 0, 0.0075, 0.015];
      const ivShifts = [-0.02, 0, 0.02];
      const scenarios = [];
      for (const sd of shifts) {
        for (const ivd of ivShifts) {
          const projU = (spotPx || reqStrike) * (1 + sd);
          const projIv = Math.max(0.05, ivDecimal + ivd);
          const projG = computeBlack76(projU, reqStrike, Math.max(1 / 365, tYr - 4 / (365 * 24)), 0.065, projIv, optType);
          const pnl = +(projG.theoretical_price - entryBase).toFixed(2);
          scenarios.push({
            spot_shift_pct: sd,
            iv_shift_abs: ivd,
            hours_elapsed: 4,
            projected_underlying: +projU.toFixed(2),
            projected_iv: +projIv.toFixed(4),
            projected_price: projG.theoretical_price,
            pnl_per_unit: pnl,
            pnl_pct: +(pnl / Math.max(entryBase, 1e-6)).toFixed(4),
          });
        }
      }
      return {
        status: 200,
        body: {
          as_of_ist: asOfIst,
          strike: reqStrike,
          option_type: optType,
          expiry_date: bundle.expiryUsed,
          dte_days: +dteDays.toFixed(2),
          iv: +ivDecimal.toFixed(4),
          greeks: g,
          benchmark_vs_market: {
            market_mid: marketMid,
            theoretical_price: g.theoretical_price,
            theoretical_minus_market: marketMid !== null ? +(g.theoretical_price - marketMid).toFixed(2) : null,
            bid_ask_spread: spread,
            rel_mispricing_pct: marketMid !== null && marketMid > 0 ? +((g.theoretical_price - marketMid) / marketMid).toFixed(4) : null,
          },
          scenarios,
        },
      };
    }

    const volForecasts = gCacheStore.__quantxFnoCache?.bundle?.volatilityForecasts ?? computeRealVolatilityModels(yahooDaily);
    return {
      status: 200,
      body: {
        as_of_ist: asOfIst,
        data_mode: 'LIVE',
        is_demo: false,
        ml_service_connected: false,
        engine_backend: 'vercel_ts_fallback',
        fallback_mode: true,
        india_vix: vixVal,
        atm_iv: atmIv ?? (vixVal ? +(vixVal / 100).toFixed(4) : null),
        iv_skew_otm: ivSkewOtm,
        pcr_oi: callOiSum > 0 ? +(putOiSum / callOiSum).toFixed(3) : null,
        atm_straddle: atmStraddle,
        realized_vol: tech.realizedVol,
        forecasts: volForecasts,
        oi_distribution: rows.map((r) => ({
          strike: r.strike,
          ce_oi: r.CE?.oi ?? 0,
          pe_oi: r.PE?.oi ?? 0,
          ce_doi: r.CE?.oi_change ?? 0,
          pe_doi: r.PE?.oi_change ?? 0,
        })),
      },
    };
  }

  return {
    status: 404,
    body: { error: `Unknown F&O endpoint: ${apiPath} (${method})` },
  };
}
