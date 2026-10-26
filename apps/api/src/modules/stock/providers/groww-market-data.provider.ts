import { Injectable, Logger, BadRequestException } from '@nestjs/common';
import {
  MarketDataProvider,
  MarketQuote,
  OHLCVCandle,
  MarketStatus,
  MarketIndexBenchmark,
  UniverseStock,
} from './market-data.provider.interface';
import { TOP_300_INDIAN_UNIVERSE } from '../data/indian-universe.data';
import { classifyTradingSession } from '../data/nse-holidays.data';
import { VALID_CHART_RANGES, ValidChartRange, KNOWN_SEED_QUOTES } from './yahoo-market-data.provider';

@Injectable()
export class GrowwMarketDataProvider implements MarketDataProvider {
  private readonly logger = new Logger(GrowwMarketDataProvider.name);
  private universe: UniverseStock[] = TOP_300_INDIAN_UNIVERSE;
  private readonly baseUrl: string;
  private readonly apiKey: string;
  private readonly apiSecret: string;

  private readonly lastQuotes = new Map<string, MarketQuote>();
  private readonly lastIndices = new Map<string, MarketIndexBenchmark>();

  constructor() {
    this.baseUrl = process.env.GROWW_API_BASE_URL || 'https://api.groww.in/v1';
    this.apiKey = process.env.GROWW_API_KEY || '';
    this.apiSecret = process.env.GROWW_API_SECRET || '';

    if (this.apiKey) {
      this.logger.log('GrowwMarketDataProvider initialized with configured Groww API credentials.');
    } else {
      this.logger.warn('GrowwMarketDataProvider initialized without GROWW_API_KEY. Calls will fallback to baseline.');
    }
  }

  /**
   * Generates standard Groww Trade API HTTP headers
   */
  private buildHeaders(): Record<string, string> {
    const reqId = typeof crypto !== 'undefined' && crypto.randomUUID
      ? crypto.randomUUID()
      : `groww_${Date.now()}`;

    return {
      'Authorization': `Bearer ${this.apiKey}`,
      'Accept': 'application/json',
      'Content-Type': 'application/json',
      'x-request-id': reqId,
      'x-client-id': 'growwapi',
      'x-client-platform': 'quantx-nest-server',
      'x-client-platform-version': '1.0.0',
      'x-api-version': '1.0',
    };
  }

  /**
   * Strips exchange postfixes (e.g., RELIANCE.NS -> RELIANCE) and maps index benchmarks
   */
  public normalizeGrowwSymbol(rawTicker: string): string {
    if (!rawTicker) return '';
    const trimmed = rawTicker.trim().toUpperCase();
    const indexMap: Record<string, string> = {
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
    if (indexMap[trimmed]) return indexMap[trimmed];
    return trimmed.replace(/\.(NS|BO)$/i, '').replace(/^\^/, '');
  }

  /**
   * Evaluates current National Stock Exchange session status based on IST clock
   */
  getMarketStatus(referenceDate?: Date): MarketStatus {
    const now = referenceDate || new Date();
    const classification = classifyTradingSession(now);

    return {
      status: classification.status,
      sessionType: classification.sessionType,
      isTradable: classification.isTradable,
      isCalendarStale: classification.isCalendarStale,
      calendarVersion: classification.calendarVersion,
      holidayName: classification.holidayName,
      timestamp: now.toISOString(),
      timezone: 'Asia/Kolkata',
      exchange: 'NSE',
      source: 'GROWW_TRADE_API',
      freshness: 'LIVE',
    };
  }

  /**
   * Fetches authentic real-time stock quote from Groww Trade API
   */
  async getQuote(rawTicker: string): Promise<MarketQuote> {
    const ticker = rawTicker.trim().toUpperCase();
    const growwSymbol = this.normalizeGrowwSymbol(ticker);

    if (this.apiKey) {
      try {
        const url = `${this.baseUrl}/live-data/quote?exchange=NSE&segment=CASH&trading_symbol=${encodeURIComponent(growwSymbol)}`;
        const res = await fetch(url, {
          headers: this.buildHeaders(),
          signal: AbortSignal.timeout(5000),
        });

        if (res.ok) {
          const json: any = await res.json();
          if (json.status === 'SUCCESS' && json.payload) {
            const p = json.payload;
            const price = typeof p.last_price === 'number' ? p.last_price : p.ohlc?.close;

            if (typeof price === 'number' && price > 0) {
              const prevClose = p.ohlc?.close || (price - (p.day_change || 0));
              const change = typeof p.day_change === 'number' ? p.day_change : price - prevClose;
              const changePercent = typeof p.day_change_perc === 'number'
                ? p.day_change_perc
                : (prevClose > 0 ? (change / prevClose) * 100 : 0);

              const sourceTimestamp = p.last_trade_time
                ? new Date(p.last_trade_time).toISOString()
                : new Date().toISOString();
              const serverReceivedAt = new Date().toISOString();

              const quote: MarketQuote = {
                ticker,
                name: p.company_name || p.trading_symbol || ticker.replace('.NS', ''),
                price: parseFloat(price.toFixed(2)),
                change: parseFloat(change.toFixed(2)),
                changePercent: parseFloat(changePercent.toFixed(2)),
                dayHigh: parseFloat((p.high_trade_range || p.ohlc?.high || price).toFixed(2)),
                dayLow: parseFloat((p.low_trade_range || p.ohlc?.low || price).toFixed(2)),
                prevClose: parseFloat(prevClose.toFixed(2)),
                open: parseFloat((p.ohlc?.open || price).toFixed(2)),
                volume: p.volume || 0,
                marketCap: p.market_cap,
                weekHigh52: p.week_52_high,
                weekLow52: p.week_52_low,
                marketState: 'REGULAR',
                exchange: 'NSE',
                timestamp: sourceTimestamp,
                sourceTimestamp,
                serverReceivedAt,
                source: 'GROWW_LIVE',
                freshness: 'LIVE',
                isDegraded: false,
              };

              this.lastQuotes.set(ticker, quote);
              return quote;
            }
          }
        } else {
          this.logger.warn(`Groww Trade API quote rejected for ${ticker} (HTTP ${res.status}). Checking fallback cache/seed.`);
        }
      } catch (err: any) {
        this.logger.warn(`Groww Trade API quote fetch error for ${ticker}: ${err.message}`);
      }
    }

    // Cached fallback
    const cached = this.lastQuotes.get(ticker);
    if (cached) {
      return {
        ...cached,
        freshness: 'CACHED',
        isDegraded: true,
        degradationReason: 'GROWW_FEED_UNAVAILABLE_FALLBACK_TO_CACHE',
      };
    }

    // Static baseline fallback
    const seedKey = ticker.endsWith('.NS') ? ticker : `${ticker}.NS`;
    const seed = KNOWN_SEED_QUOTES[seedKey] || KNOWN_SEED_QUOTES[ticker];
    if (seed) {
      const prevClose = seed.price - seed.change;
      return {
        ticker,
        name: seed.name,
        price: seed.price,
        change: seed.change,
        changePercent: seed.changePercent,
        dayHigh: seed.price,
        dayLow: seed.price,
        prevClose,
        open: seed.price,
        volume: null,
        marketState: 'CLOSED',
        exchange: 'NSE',
        timestamp: '2026-10-18T10:00:00.000Z',
        sourceTimestamp: '2026-10-18T10:00:00.000Z',
        serverReceivedAt: new Date().toISOString(),
        source: 'OFFLINE_HARDCODED_BASELINE',
        freshness: 'OFFLINE_FALLBACK',
        isDegraded: true,
        degradationReason: 'PRIMARY_GROWW_FEED_UNAVAILABLE_FALLBACK_TO_STATIC_BASELINE',
      };
    }

    throw new Error(`Market quote unavailable for ${ticker}`);
  }

  /**
   * Fast batch-fetches quotes for multiple tickers using Groww batch LTP or parallel fetch
   */
  async getQuotes(rawTickers: string[]): Promise<MarketQuote[]> {
    if (!rawTickers || rawTickers.length === 0) return [];
    const results = await Promise.allSettled(rawTickers.map((t) => this.getQuote(t)));
    const quotes: MarketQuote[] = [];

    for (const res of results) {
      if (res.status === 'fulfilled' && res.value) {
        quotes.push(res.value);
      }
    }
    return quotes;
  }

  /**
   * Fetches historical candlestick chart data from Groww Trade API
   */
  async getHistoricalCandles(ticker: string, range: string): Promise<OHLCVCandle[]> {
    if (!VALID_CHART_RANGES.includes(range as any)) {
      throw new BadRequestException(
        `Invalid chart range '${range}'. Valid ranges: ${VALID_CHART_RANGES.join(', ')}`,
      );
    }

    if (this.apiKey) {
      const growwSymbol = this.normalizeGrowwSymbol(ticker);
      const now = new Date();
      let startTime: Date;
      let candleInterval: string;
      const isIntraday = range === '1d' || range === '1w';

      switch (range) {
        case '1d':
          candleInterval = '5minute';
          startTime = new Date(now.getTime() - 2 * 24 * 60 * 60 * 1000);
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
        case '2y':
          candleInterval = '1day';
          startTime = new Date(now.getTime() - 730 * 24 * 60 * 60 * 1000);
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

      const pad = (n: number) => String(n).padStart(2, '0');
      const formatDt = (d: Date) => `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;

      const url = `${this.baseUrl}/historical/candles?exchange=NSE&segment=CASH&groww_symbol=${encodeURIComponent(growwSymbol)}&candle_interval=${candleInterval}&start_time=${encodeURIComponent(formatDt(startTime))}&end_time=${encodeURIComponent(formatDt(now))}`;

      try {
        const res = await fetch(url, {
          headers: this.buildHeaders(),
          signal: AbortSignal.timeout(5000),
        });

        if (res.ok) {
          const json: any = await res.json();
          if (json.status === 'SUCCESS' && Array.isArray(json.payload?.candles)) {
            const candles: OHLCVCandle[] = [];
            const seenTimes = new Set<string | number>();

            for (const item of json.payload.candles) {
              if (Array.isArray(item) && item.length >= 5) {
                const [ts, o, h, l, c, v] = item;
                if (typeof c === 'number' && !isNaN(c)) {
                  const time = isIntraday
                    ? (typeof ts === 'number' ? ts : Math.floor(new Date(ts).getTime() / 1000))
                    : (typeof ts === 'number' ? new Date(ts * 1000).toISOString().split('T')[0] : new Date(ts).toISOString().split('T')[0]);

                  if (!seenTimes.has(time)) {
                    seenTimes.add(time);
                    candles.push({
                      time,
                      open: parseFloat(o.toFixed(2)),
                      high: parseFloat(h.toFixed(2)),
                      low: parseFloat(l.toFixed(2)),
                      close: parseFloat(c.toFixed(2)),
                      volume: typeof v === 'number' ? v : 0,
                    });
                  }
                }
              }
            }

            if (candles.length > 0) return candles;
          }
        }
      } catch (err: any) {
        this.logger.warn(`Groww historical candles failed for ${ticker}: ${err.message}`);
      }
    }

    return [];
  }

  /**
   * Fetches real-time multi-index benchmark suite from Groww Trade API
   */
  async getMarketSummary(): Promise<MarketIndexBenchmark[]> {
    const indices = [
      { name: 'NIFTY 50', symbol: '^NSEI', growwSymbol: 'NIFTY', fallbackVal: 23146.15, fallbackChange: 148.80, fallbackPct: 0.65 },
      { name: 'SENSEX', symbol: '^BSESN', growwSymbol: 'SENSEX', fallbackVal: 74729.27, fallbackChange: 413.66, fallbackPct: 0.56 },
      { name: 'BANK NIFTY', symbol: '^NSEBANK', growwSymbol: 'BANKNIFTY', fallbackVal: 55844.00, fallbackChange: 33.50, fallbackPct: 0.06 },
      { name: 'INDIA VIX', symbol: '^INDIAVIX', growwSymbol: 'INDIAVIX', fallbackVal: 14.03, fallbackChange: 0.00, fallbackPct: 0.00 },
    ];

    const results = await Promise.allSettled(
      indices.map(async (idx): Promise<MarketIndexBenchmark> => {
        if (this.apiKey) {
          try {
            const url = `${this.baseUrl}/live-data/quote?exchange=NSE&segment=CASH&trading_symbol=${encodeURIComponent(idx.growwSymbol)}`;
            const res = await fetch(url, {
              headers: this.buildHeaders(),
              signal: AbortSignal.timeout(3000),
            });

            if (res.ok) {
              const data: any = await res.json();
              if (data.status === 'SUCCESS' && data.payload) {
                const p = data.payload;
                const val = typeof p.last_price === 'number' ? p.last_price : p.ohlc?.close;
                if (typeof val === 'number' && val > 0) {
                  const prevClose = p.ohlc?.close || (val - (p.day_change || 0));
                  const change = typeof p.day_change === 'number' ? p.day_change : val - prevClose;
                  const changePercent = typeof p.day_change_perc === 'number'
                    ? p.day_change_perc
                    : (prevClose > 0 ? (change / prevClose) * 100 : 0);

                  const item: MarketIndexBenchmark = {
                    name: idx.name,
                    symbol: idx.symbol,
                    value: parseFloat(val.toFixed(2)),
                    change: parseFloat(change.toFixed(2)),
                    changePercent: parseFloat(changePercent.toFixed(2)),
                    up: change >= 0,
                    marketState: 'REGULAR',
                    timestamp: new Date().toISOString(),
                    source: 'GROWW_LIVE',
                    sourceTimestamp: p.last_trade_time ? new Date(p.last_trade_time).toISOString() : new Date().toISOString(),
                    freshness: 'LIVE',
                    isDegraded: false,
                  };
                  this.lastIndices.set(idx.symbol, item);
                  return item;
                }
              }
            }
          } catch {}
        }

        const cached = this.lastIndices.get(idx.symbol);
        if (cached) {
          return {
            ...cached,
            freshness: 'CACHED',
            isDegraded: true,
            degradationReason: 'CACHED_GROWW_INDEX_VALUE',
          };
        }

        return {
          name: idx.name,
          symbol: idx.symbol,
          value: idx.fallbackVal,
          change: idx.fallbackChange,
          changePercent: idx.fallbackPct,
          up: idx.fallbackChange >= 0,
          marketState: 'CLOSED',
          timestamp: '2026-10-18T10:00:00.000Z',
          sourceTimestamp: '2026-10-18T10:00:00.000Z',
          source: 'OFFLINE_HARDCODED_BASELINE',
          freshness: 'OFFLINE_FALLBACK',
          isDegraded: true,
          degradationReason: 'GROWW_INDEX_FEED_UNAVAILABLE_FALLBACK_TO_BASELINE',
        };
      })
    );

    const benchmarks: MarketIndexBenchmark[] = [];
    for (const r of results) {
      if (r.status === 'fulfilled') benchmarks.push(r.value);
    }
    return benchmarks;
  }

  getUniverse(): UniverseStock[] {
    return this.universe;
  }

  async search(query: string): Promise<UniverseStock[]> {
    if (!query) return [];
    const q = query.toLowerCase().trim();
    return this.universe.filter(
      (s) => s.ticker.toLowerCase().includes(q) || s.name.toLowerCase().includes(q),
    );
  }

  isSupportedTicker(rawTicker: string): boolean {
    if (!rawTicker || typeof rawTicker !== 'string') return false;
    const t = rawTicker.trim().toUpperCase();
    if (t.endsWith('.BO')) return false;
    const norm = t.endsWith('.NS') ? t : `${t}.NS`;
    return this.universe.some((s) => s.ticker === norm);
  }
}
