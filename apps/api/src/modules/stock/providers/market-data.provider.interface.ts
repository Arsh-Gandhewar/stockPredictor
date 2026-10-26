export interface MarketQuote {
  ticker: string;
  name: string;
  price: number;
  change: number;
  changePercent: number;
  dayHigh: number;
  dayLow: number;
  prevClose: number;
  open: number;
  volume: number | null;
  marketCap?: number;
  pe?: number;
  weekHigh52?: number;
  weekLow52?: number;
  marketState: string;
  exchange: string;
  timestamp?: string | null;
  sourceTimestamp?: string | null;
  serverReceivedAt?: string;
  source: string;
  freshness: 'LIVE' | 'CACHED' | 'DELAYED' | 'STALE' | 'CLOSED' | 'OFFLINE_FALLBACK' | 'DATA_UNAVAILABLE';
  isDegraded?: boolean;
  degradationReason?: string;
}

export interface OHLCVCandle {
  time: string | number;
  timestamp?: string | number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
  isSynthetic?: boolean;
}

export interface MarketStatus {
  status:
    | 'PRE_OPEN'
    | 'OPEN'
    | 'CLOSED'
    | 'HOLIDAY'
    | 'CALENDAR_STALE'
    | 'CALENDAR_CORRUPTED';
  sessionType?:
    | 'REGULAR'
    | 'PRE_MARKET'
    | 'POST_MARKET'
    | 'MUHURAT'
    | 'HOLIDAY'
    | 'WEEKEND'
    | 'CLOSED'
    | 'CALENDAR_STALE'
    | 'CALENDAR_CORRUPTED';
  isTradable?: boolean;
  holidayName?: string;
  isCalendarStale?: boolean;
  calendarVersion?: string;
  timestamp: string;
  timezone: string;
  exchange: string;
  source?: string;
  freshness?: 'LIVE' | 'CACHED' | 'STALE' | 'OFFLINE_FALLBACK';
  isDegraded?: boolean;
}

export interface MarketIndexBenchmark {
  name: string;
  symbol: string;
  value: number;
  change: number;
  changePercent: number;
  up: boolean;
  marketState: string;
  timestamp: string;
  source?: string;
  sourceTimestamp?: string | null;
  freshness?: 'LIVE' | 'CACHED' | 'STALE' | 'OFFLINE_FALLBACK';
  isDegraded?: boolean;
  degradationReason?: string;
}

export interface UniverseStock {
  ticker: string;
  name: string;
  sector: string | null;
  industry?: string | null;
  exchange: string;
  marketCapTier?: 'LARGE_CAP' | 'MID_CAP' | 'SMALL_CAP';
  rank?: number;
}

export interface MarketDataProvider {
  getQuote(ticker: string): Promise<MarketQuote>;
  getQuotes(tickers: string[]): Promise<MarketQuote[]>;
  getHistoricalCandles(ticker: string, range: string): Promise<OHLCVCandle[]>;
  getMarketStatus(): MarketStatus;
  getMarketSummary(): Promise<MarketIndexBenchmark[]>;
  getUniverse(): UniverseStock[];
  search(query: string): Promise<UniverseStock[]>;
}
