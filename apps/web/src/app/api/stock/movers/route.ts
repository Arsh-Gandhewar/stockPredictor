import { NextResponse } from 'next/server';

interface MoverItem {
  ticker: string;
  name: string;
  price: number;
  change: number;
  changePercent: number;
  dayHigh: number;
  dayLow: number;
  prevClose: number;
  open: number;
  volume: number;
  source?: string;
  timestamp?: string;
  sourceTimestamp?: string | null;
  freshness?: 'LIVE' | 'DELAYED' | 'STALE' | 'CLOSED' | 'OFFLINE_FALLBACK' | 'DATA_UNAVAILABLE';
  isDegraded?: boolean;
  degradationReason?: string;
}

const TRACKED_STOCKS = [
  { ticker: 'TCS.NS', name: 'Tata Consultancy Services Limited', fallbackPrice: 2465.00, fallbackChange: 115.00, fallbackPct: 4.89 },
  { ticker: 'INFY.NS', name: 'Infosys Limited', fallbackPrice: 1161.20, fallbackChange: 51.20, fallbackPct: 4.61 },
  { ticker: 'RELIANCE.NS', name: 'Reliance Industries Limited', fallbackPrice: 1211.20, fallbackChange: -3.80, fallbackPct: -0.31 },
  { ticker: 'HDFCBANK.NS', name: 'HDFC Bank Limited', fallbackPrice: 728.85, fallbackChange: 2.00, fallbackPct: 0.28 },
  { ticker: 'LT.NS', name: 'Larsen & Toubro Limited', fallbackPrice: 3627.10, fallbackChange: -4.90, fallbackPct: -0.13 },
  { ticker: 'TMCV.NS', name: 'Tata Motors Limited (TMCV)', fallbackPrice: 421.05, fallbackChange: -1.75, fallbackPct: -0.41 },
  { ticker: 'BAJFINANCE.NS', name: 'Bajaj Finance Limited', fallbackPrice: 982.10, fallbackChange: 16.85, fallbackPct: 1.75 },
  { ticker: 'BHARTIARTL.NS', name: 'Bharti Airtel Limited', fallbackPrice: 1905.00, fallbackChange: 51.00, fallbackPct: 2.75 },
  { ticker: 'ICICIBANK.NS', name: 'ICICI Bank Limited', fallbackPrice: 1397.00, fallbackChange: 7.60, fallbackPct: 0.55 },
  { ticker: 'ITC.NS', name: 'ITC Limited', fallbackPrice: 263.50, fallbackChange: -0.40, fallbackPct: -0.15 },
  { ticker: 'SBIN.NS', name: 'State Bank of India', fallbackPrice: 962.60, fallbackChange: 2.60, fallbackPct: 0.27 },
  { ticker: 'HINDUNILVR.NS', name: 'Hindustan Unilever Limited', fallbackPrice: 1893.80, fallbackChange: -3.30, fallbackPct: -0.17 },
  { ticker: 'KOTAKBANK.NS', name: 'Kotak Mahindra Bank Limited', fallbackPrice: 447.40, fallbackChange: -0.55, fallbackPct: -0.12 },
  { ticker: 'AXISBANK.NS', name: 'Axis Bank Limited', fallbackPrice: 1290.00, fallbackChange: 2.00, fallbackPct: 0.16 },
  { ticker: 'ASIANPAINT.NS', name: 'Asian Paints Limited', fallbackPrice: 2331.90, fallbackChange: -18.10, fallbackPct: -0.77 },
  { ticker: 'MARUTI.NS', name: 'Maruti Suzuki India Limited', fallbackPrice: 11489.00, fallbackChange: 44.00, fallbackPct: 0.38 },
  { ticker: 'SUNPHARMA.NS', name: 'Sun Pharmaceutical Industries Limited', fallbackPrice: 1758.80, fallbackChange: -5.20, fallbackPct: -0.29 },
  { ticker: 'TITAN.NS', name: 'Titan Company Limited', fallbackPrice: 4444.80, fallbackChange: -11.00, fallbackPct: -0.25 },
  { ticker: 'ULTRACEMCO.NS', name: 'UltraTech Cement Limited', fallbackPrice: 10907.00, fallbackChange: 45.00, fallbackPct: 0.41 },
  { ticker: 'WIPRO.NS', name: 'Wipro Limited', fallbackPrice: 184.40, fallbackChange: 10.35, fallbackPct: 5.95 },
];

export async function GET() {
  const settled = await Promise.allSettled(
    TRACKED_STOCKS.map(async (item): Promise<MoverItem> => {
      try {
        const url = `https://query1.finance.yahoo.com/v8/finance/chart/${encodeURIComponent(item.ticker)}?interval=1d&range=1d`;
        const res = await fetch(url, {
          headers: { 'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)' },
          next: { revalidate: 3 },
          signal: AbortSignal.timeout(5000),
        });

        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        const meta = data?.chart?.result?.[0]?.meta;

        const price = meta?.regularMarketPrice;
        const prevClose = meta?.chartPreviousClose || price;

        if (typeof price !== 'number' || price <= 0) throw new Error('Invalid price');

        const change = parseFloat((price - prevClose).toFixed(2));
        const changePercent = prevClose > 0 ? parseFloat(((change / prevClose) * 100).toFixed(2)) : 0;
        const sourceTime = meta?.regularMarketTime
          ? new Date(meta.regularMarketTime * 1000).toISOString()
          : new Date().toISOString();

        return {
          ticker: item.ticker === 'TMCV.NS' ? 'TATAMOTORS.NS' : item.ticker,
          name: meta?.shortName || item.name,
          price: parseFloat(price.toFixed(2)),
          change,
          changePercent,
          dayHigh: meta?.regularMarketDayHigh || parseFloat((price * 1.01).toFixed(2)),
          dayLow: meta?.regularMarketDayLow || parseFloat((price * 0.99).toFixed(2)),
          prevClose,
          open: meta?.regularMarketOpen || price,
          volume: meta?.regularMarketVolume || 1000000,
          source: 'YAHOO_FINANCE_LIVE',
          timestamp: new Date().toISOString(),
          sourceTimestamp: sourceTime,
          freshness: 'LIVE',
          isDegraded: false,
        };
      } catch (err: any) {
        return {
          ticker: item.ticker === 'TMCV.NS' ? 'TATAMOTORS.NS' : item.ticker,
          name: item.name,
          price: item.fallbackPrice,
          change: item.fallbackChange,
          changePercent: item.fallbackPct,
          dayHigh: parseFloat((item.fallbackPrice * 1.01).toFixed(2)),
          dayLow: parseFloat((item.fallbackPrice * 0.99).toFixed(2)),
          prevClose: parseFloat((item.fallbackPrice - item.fallbackChange).toFixed(2)),
          open: item.fallbackPrice,
          volume: 2500000,
          source: 'OFFLINE_HARDCODED_BASELINE',
          timestamp: '2026-10-18T10:00:00.000Z',
          sourceTimestamp: '2026-10-18T10:00:00.000Z',
          freshness: 'OFFLINE_FALLBACK',
          isDegraded: true,
          degradationReason: err?.message || 'Upstream market data provider unreachable',
        };
      }
    })
  );

  const liveQuotes: MoverItem[] = [];
  for (const r of settled) {
    if (r.status === 'fulfilled' && !r.value.isDegraded && r.value.freshness === 'LIVE') {
      liveQuotes.push(r.value);
    }
  }

  if (liveQuotes.length < 4) {
    return NextResponse.json(
      {
        gainers: [],
        losers: [],
        mostActive: [],
        source: 'YAHOO_FINANCE',
        timestamp: new Date().toISOString(),
        freshness: 'DATA_UNAVAILABLE',
        isDegraded: true,
        degradationReason: 'INSUFFICIENT_MARKET_FEED_COVERAGE',
      },
      { headers: { 'Cache-Control': 'no-store, max-age=0' } }
    );
  }

  const sortedByChange = [...liveQuotes].sort((a, b) => b.changePercent - a.changePercent);
  const sortedByVolume = [...liveQuotes].sort((a, b) => b.volume - a.volume);

  const gainers = sortedByChange.filter((q) => q.changePercent >= 0).slice(0, 8);
  const losers = sortedByChange.filter((q) => q.changePercent < 0).reverse().slice(0, 8);
  const mostActive = sortedByVolume.slice(0, 8);

  return NextResponse.json(
    {
      gainers,
      losers,
      mostActive,
      source: 'YAHOO_FINANCE_LIVE',
      timestamp: new Date().toISOString(),
      freshness: 'LIVE',
      isDegraded: false,
    },
    { headers: { 'Cache-Control': 'public, s-maxage=3, stale-while-revalidate=2' } }
  );
}
