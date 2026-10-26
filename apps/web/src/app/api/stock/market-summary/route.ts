import { NextResponse } from 'next/server';
import { fetchGrowwQuote } from '@/lib/groww';

interface MarketIndexBenchmark {
  name: string;
  symbol: string;
  value: number;
  change: number;
  changePercent: number;
  up: boolean;
  marketState: string;
  timestamp: string;
  sourceTimestamp?: string | null;
  source: string;
  freshness: 'LIVE' | 'DELAYED' | 'STALE' | 'CLOSED' | 'OFFLINE_FALLBACK' | 'DATA_UNAVAILABLE';
  isDegraded: boolean;
  degradationReason?: string;
  degradationState?: 'complete' | 'partial' | 'unavailable';
}

const INDICES = [
  { name: 'NIFTY 50', symbol: '^NSEI', fallbackVal: 23146.15, fallbackChange: 148.80, fallbackPct: 0.65 },
  { name: 'SENSEX', symbol: '^BSESN', fallbackVal: 74729.27, fallbackChange: 413.66, fallbackPct: 0.56 },
  { name: 'BANK NIFTY', symbol: '^NSEBANK', fallbackVal: 55844.00, fallbackChange: 33.50, fallbackPct: 0.06 },
  { name: 'INDIA VIX', symbol: '^INDIAVIX', fallbackVal: 14.03, fallbackChange: 0.00, fallbackPct: 0.00 },
];

export async function GET() {
  const results = await Promise.allSettled(
    INDICES.map(async (idx): Promise<MarketIndexBenchmark> => {
      // 1. Primary: Attempt Groww Trade API index quote
      try {
        const growwQuote = await fetchGrowwQuote(idx.symbol);
        if (growwQuote && growwQuote.price > 0) {
          return {
            name: idx.name,
            symbol: idx.symbol,
            value: growwQuote.price,
            change: growwQuote.change,
            changePercent: growwQuote.changePercent,
            up: growwQuote.change >= 0,
            marketState: 'REGULAR',
            timestamp: new Date().toISOString(),
            sourceTimestamp: growwQuote.sourceTimestamp,
            source: 'GROWW_TRADE_API',
            freshness: 'LIVE',
            isDegraded: false,
            degradationState: 'complete',
          };
        }
      } catch {}

      // 2. Secondary Resilience: Fallback to Yahoo chart feed
      try {
        const url = `https://query1.finance.yahoo.com/v8/finance/chart/${encodeURIComponent(idx.symbol)}?interval=1d&range=1d`;
        const res = await fetch(url, {
          headers: { 'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)' },
          next: { revalidate: 3 }, // Cache for 3 seconds on Vercel Edge
          signal: AbortSignal.timeout(5000),
        });

        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        const meta = data?.chart?.result?.[0]?.meta;

        const price = meta?.regularMarketPrice;
        const prevClose = meta?.chartPreviousClose || price;

        if (typeof price !== 'number' || price <= 0) {
          throw new Error('Invalid price');
        }

        const change = parseFloat((price - prevClose).toFixed(2));
        const changePercent = prevClose > 0 ? parseFloat(((change / prevClose) * 100).toFixed(2)) : 0;
        const sourceTime = meta?.regularMarketTime
          ? new Date(meta.regularMarketTime * 1000).toISOString()
          : new Date().toISOString();

        return {
          name: idx.name,
          symbol: idx.symbol,
          value: parseFloat(price.toFixed(2)),
          change,
          changePercent,
          up: change >= 0,
          marketState: meta?.tradingPeriods ? 'REGULAR' : 'CLOSED',
          timestamp: new Date().toISOString(),
          sourceTimestamp: sourceTime,
          source: 'YAHOO_FINANCE_LIVE',
          freshness: 'LIVE',
          isDegraded: false,
          degradationState: 'complete',
        };
      } catch (err: any) {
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
          degradationReason: err?.message || 'Upstream market data provider unreachable',
          degradationState: 'partial',
        };
      }
    })
  );

  const data: MarketIndexBenchmark[] = results.map((r, i) =>
    r.status === 'fulfilled'
      ? r.value
      : {
          name: INDICES[i].name,
          symbol: INDICES[i].symbol,
          value: INDICES[i].fallbackVal,
          change: INDICES[i].fallbackChange,
          changePercent: INDICES[i].fallbackPct,
          up: INDICES[i].fallbackChange >= 0,
          marketState: 'CLOSED',
          timestamp: '2026-10-18T10:00:00.000Z',
          sourceTimestamp: '2026-10-18T10:00:00.000Z',
          source: 'OFFLINE_HARDCODED_BASELINE',
          freshness: 'OFFLINE_FALLBACK' as const,
          isDegraded: true,
          degradationReason: 'Benchmark extraction failure',
          degradationState: 'partial' as const,
        }
  );

  return NextResponse.json(data, {
    headers: {
      'Cache-Control': 'public, s-maxage=3, stale-while-revalidate=2',
    },
  });
}
