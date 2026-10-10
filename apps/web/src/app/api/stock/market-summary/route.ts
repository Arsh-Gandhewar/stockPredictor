import { NextResponse } from 'next/server';

interface MarketIndexBenchmark {
  name: string;
  symbol: string;
  value: number;
  change: number;
  changePercent: number;
  up: boolean;
  marketState: string;
  timestamp: string;
  degradationState?: 'complete' | 'partial' | 'unavailable';
}

const INDICES = [
  { name: 'NIFTY 50', symbol: '^NSEI', fallbackVal: 22520.45, fallbackChange: 288.65, fallbackPct: 1.30 },
  { name: 'SENSEX', symbol: '^BSESN', fallbackVal: 72472.33, fallbackChange: 879.09, fallbackPct: 1.23 },
  { name: 'BANK NIFTY', symbol: '^NSEBANK', fallbackVal: 55256.65, fallbackChange: 741.60, fallbackPct: 1.36 },
  { name: 'INDIA VIX', symbol: '^INDIAVIX', fallbackVal: 14.38, fallbackChange: -0.90, fallbackPct: -5.89 },
];

export async function GET() {
  const results = await Promise.allSettled(
    INDICES.map(async (idx): Promise<MarketIndexBenchmark> => {
      try {
        const url = `https://query1.finance.yahoo.com/v8/finance/chart/${encodeURIComponent(idx.symbol)}?interval=1d&range=1d`;
        const res = await fetch(url, {
          headers: { 'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)' },
          next: { revalidate: 3 }, // Cache for 3 seconds on Vercel Edge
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

        return {
          name: idx.name,
          symbol: idx.symbol,
          value: parseFloat(price.toFixed(2)),
          change,
          changePercent,
          up: change >= 0,
          marketState: 'REGULAR',
          timestamp: new Date().toISOString(),
          degradationState: 'complete',
        };
      } catch (err) {
        return {
          name: idx.name,
          symbol: idx.symbol,
          value: idx.fallbackVal,
          change: idx.fallbackChange,
          changePercent: idx.fallbackPct,
          up: idx.fallbackChange >= 0,
          marketState: 'CLOSED',
          timestamp: new Date().toISOString(),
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
          timestamp: new Date().toISOString(),
          degradationState: 'partial',
        }
  );

  return NextResponse.json(data, {
    headers: {
      'Cache-Control': 'public, s-maxage=3, stale-while-revalidate=2',
    },
  });
}
