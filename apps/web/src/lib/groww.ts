/**
 * QuantX Groww Trade API Integration Layer
 * 
 * Provides unified, low-latency client utilities to query live quotes,
 * market breadth, index benchmarks, and historical candlestick charts
 * directly from the official Groww Trade API platform (https://api.groww.in/v1).
 */

export interface GrowwCandle {
  time: string | number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

export interface GrowwQuotePayload {
  ticker: string;
  name?: string;
  price: number;
  change: number;
  changePercent: number;
  open: number;
  dayHigh: number;
  dayLow: number;
  prevClose: number;
  volume: number;
  weekHigh52?: number;
  weekLow52?: number;
  marketCap?: number;
  timestamp: string;
  sourceTimestamp?: string;
  source: 'GROWW_LIVE';
  freshness: 'LIVE';
}

const GROWW_BASE_URL = process.env.GROWW_API_BASE_URL || 'https://api.groww.in/v1';

export const GROWW_SYMBOL_MAP: Record<string, string> = {
  '^NSEI': 'NIFTY',
  '^BSESN': 'SENSEX',
  '^NSEBANK': 'BANKNIFTY',
  '^INDIAVIX': 'INDIAVIX',
  'TATAMOTORS.NS': 'TATAMOTORS',
  'TATAMOTORS.BO': 'TATAMOTORS',
  'TATAMOTORS': 'TATAMOTORS',
  'TMCV.NS': 'TATAMOTORS',
  'TMCV': 'TATAMOTORS',
};

/**
 * Normalizes any incoming ticker or symbol to the exact trading symbol expected by Groww
 */
export function toGrowwTradingSymbol(rawTicker: string): string {
  if (!rawTicker) return '';
  const trimmed = rawTicker.trim().toUpperCase();
  if (GROWW_SYMBOL_MAP[trimmed]) {
    return GROWW_SYMBOL_MAP[trimmed];
  }
  return trimmed.replace(/\.(NS|BO)$/i, '');
}

/**
 * Constructs official Groww Trade API request headers
 */
export function getGrowwHeaders(): HeadersInit {
  const apiKey = process.env.GROWW_ACCESS_TOKEN || process.env.GROWW_API_KEY || '';
  return {
    'Authorization': `Bearer ${apiKey}`,
    'Accept': 'application/json',
    'Content-Type': 'application/json',
    'x-request-id': typeof crypto !== 'undefined' && crypto.randomUUID ? crypto.randomUUID() : `req_${Date.now()}`,
    'x-client-id': 'growwapi',
    'x-client-platform': 'quantx-web',
    'x-client-platform-version': '1.0.0',
    'x-api-version': '1.0',
  };
}

/**
 * Formats a Date object to "YYYY-MM-DD HH:mm:ss" as required by Groww
 */
function formatGrowwDateTime(d: Date): string {
  const pad = (n: number) => String(n).padStart(2, '0');
  const year = d.getFullYear();
  const month = pad(d.getMonth() + 1);
  const day = pad(d.getDate());
  const hours = pad(d.getHours());
  const minutes = pad(d.getMinutes());
  const seconds = pad(d.getSeconds());
  return `${year}-${month}-${day} ${hours}:${minutes}:${seconds}`;
}

/**
 * Fetches real-time quote snapshot from Groww Trade API
 */
export async function fetchGrowwQuote(rawTicker: string): Promise<GrowwQuotePayload | null> {
  const apiKey = process.env.GROWW_ACCESS_TOKEN || process.env.GROWW_API_KEY;
  if (!apiKey) return null;

  const symbol = toGrowwTradingSymbol(rawTicker);
  const url = `${GROWW_BASE_URL}/live-data/quote?exchange=NSE&segment=CASH&trading_symbol=${encodeURIComponent(symbol)}`;

  try {
    const res = await fetch(url, {
      headers: getGrowwHeaders(),
      next: { revalidate: 3 },
      signal: AbortSignal.timeout(4000),
    });

    if (!res.ok) return null;

    const json = await res.json();
    if (json.status !== 'SUCCESS' || !json.payload) return null;

    const p = json.payload;
    const price = typeof p.last_price === 'number' ? p.last_price : p.ohlc?.close;
    if (typeof price !== 'number' || price <= 0) return null;

    const prevClose = p.ohlc?.close || (price - (p.day_change || 0));
    const dayChange = typeof p.day_change === 'number' ? p.day_change : price - prevClose;
    const dayChangePerc = typeof p.day_change_perc === 'number'
      ? p.day_change_perc
      : (prevClose > 0 ? (dayChange / prevClose) * 100 : 0);

    const sourceTimestamp = p.last_trade_time
      ? (typeof p.last_trade_time === 'number' ? new Date(p.last_trade_time).toISOString() : new Date(p.last_trade_time).toISOString())
      : new Date().toISOString();

    return {
      ticker: rawTicker.toUpperCase(),
      name: p.company_name || p.trading_symbol || symbol,
      price: parseFloat(price.toFixed(2)),
      change: parseFloat(dayChange.toFixed(2)),
      changePercent: parseFloat(dayChangePerc.toFixed(2)),
      open: parseFloat((p.ohlc?.open || price).toFixed(2)),
      dayHigh: parseFloat((p.high_trade_range || p.ohlc?.high || price).toFixed(2)),
      dayLow: parseFloat((p.low_trade_range || p.ohlc?.low || price).toFixed(2)),
      prevClose: parseFloat(prevClose.toFixed(2)),
      volume: p.volume || 0,
      weekHigh52: p.week_52_high,
      weekLow52: p.week_52_low,
      marketCap: p.market_cap,
      timestamp: new Date().toISOString(),
      sourceTimestamp,
      source: 'GROWW_LIVE',
      freshness: 'LIVE',
    };
  } catch {
    return null;
  }
}

/**
 * Fetches historical candlestick data from Groww Trade API
 */
export async function fetchGrowwHistoricalCandles(
  rawTicker: string,
  range: string = '6mo'
): Promise<GrowwCandle[] | null> {
  const apiKey = process.env.GROWW_ACCESS_TOKEN || process.env.GROWW_API_KEY;
  if (!apiKey) return null;

  const symbol = toGrowwTradingSymbol(rawTicker);
  const now = new Date();
  let startTime: Date;
  let candleInterval: string;
  const isIntraday = range === '5m' || range === '1d' || range === '1w';

  switch (range) {
    case '5m':
    case '1d':
      candleInterval = '5minute';
      startTime = new Date(now.getTime() - 4 * 24 * 60 * 60 * 1000);
      break;
    case '1w':
      candleInterval = '15minute';
      startTime = new Date(now.getTime() - 8 * 24 * 60 * 60 * 1000);
      break;
    case '1mo':
      candleInterval = '1day';
      startTime = new Date(now.getTime() - 35 * 24 * 60 * 60 * 1000);
      break;
    case '3mo':
      candleInterval = '1day';
      startTime = new Date(now.getTime() - 95 * 24 * 60 * 60 * 1000);
      break;
    case '6mo':
      candleInterval = '1day';
      startTime = new Date(now.getTime() - 190 * 24 * 60 * 60 * 1000);
      break;
    case '1y':
      candleInterval = '1day';
      startTime = new Date(now.getTime() - 375 * 24 * 60 * 60 * 1000);
      break;
    case '5y':
      candleInterval = '1week';
      startTime = new Date(now.getTime() - 5 * 365 * 24 * 60 * 60 * 1000);
      break;
    default:
      candleInterval = '1day';
      startTime = new Date(now.getTime() - 190 * 24 * 60 * 60 * 1000);
      break;
  }

  const formattedStart = formatGrowwDateTime(startTime);
  const formattedEnd = formatGrowwDateTime(now);

  const url = `${GROWW_BASE_URL}/historical/candles?exchange=NSE&segment=CASH&groww_symbol=${encodeURIComponent(symbol)}&candle_interval=${candleInterval}&start_time=${encodeURIComponent(formattedStart)}&end_time=${encodeURIComponent(formattedEnd)}`;

  try {
    const res = await fetch(url, {
      headers: getGrowwHeaders(),
      next: { revalidate: isIntraday ? 5 : 60 },
      signal: AbortSignal.timeout(5000),
    });

    if (!res.ok) return null;

    const json = await res.json();
    if (json.status !== 'SUCCESS' || !json.payload) return null;

    const rawCandles = json.payload.candles;
    if (!Array.isArray(rawCandles) || rawCandles.length === 0) return null;

    const candles: GrowwCandle[] = [];
    for (const item of rawCandles) {
      // Groww candle schema: [timestamp_epoch_sec, open, high, low, close, volume]
      if (Array.isArray(item) && item.length >= 5) {
        const [ts, o, h, l, c, v] = item;
        if (typeof c === 'number' && !isNaN(c)) {
          const timeVal = isIntraday
            ? (typeof ts === 'number'
                ? (ts > 1e11 ? Math.floor(ts / 1000) : Math.floor(ts))
                : Math.floor(new Date(ts).getTime() / 1000))
            : (typeof ts === 'number'
                ? new Date((ts > 1e11 ? ts : ts * 1000)).toISOString().split('T')[0]
                : new Date(ts).toISOString().split('T')[0]);

          candles.push({
            time: timeVal,
            open: parseFloat(o.toFixed(2)),
            high: parseFloat(h.toFixed(2)),
            low: parseFloat(l.toFixed(2)),
            close: parseFloat(c.toFixed(2)),
            volume: typeof v === 'number' ? v : 0,
          });
        }
      }
    }

    return candles.length > 0 ? candles : null;
  } catch {
    return null;
  }
}
