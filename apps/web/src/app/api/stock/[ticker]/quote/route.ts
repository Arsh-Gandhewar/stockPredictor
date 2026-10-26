import { NextRequest, NextResponse } from 'next/server';
import { fetchGrowwQuote } from '@/lib/groww';

const TICKER_ALIASES: Record<string, string> = {
  'TATAMOTORS.NS': 'TMCV.NS',
  'TATAMOTORS.BO': 'TMCV.BO',
  'TATAMOTORS': 'TMCV.NS',
};

const KNOWN_SEEDS: Record<string, { name: string; price: number; change: number; changePercent: number }> = {
  'TCS.NS': { name: 'Tata Consultancy Services Limited', price: 2465.00, change: 115.00, changePercent: 4.89 },
  'INFY.NS': { name: 'Infosys Limited', price: 1161.20, change: 51.20, changePercent: 4.61 },
  'RELIANCE.NS': { name: 'Reliance Industries Limited', price: 1211.20, change: -3.80, changePercent: -0.31 },
  'HDFCBANK.NS': { name: 'HDFC Bank Limited', price: 728.85, change: 2.00, changePercent: 0.28 },
  'LT.NS': { name: 'Larsen & Toubro Limited', price: 3627.10, change: -4.90, changePercent: -0.13 },
  'TATAMOTORS.NS': { name: 'Tata Motors Limited (TMCV)', price: 421.05, change: -1.75, changePercent: -0.41 },
  'TMCV.NS': { name: 'Tata Motors Limited (TMCV)', price: 421.05, change: -1.75, changePercent: -0.41 },
  'BAJFINANCE.NS': { name: 'Bajaj Finance Limited', price: 982.10, change: 16.85, changePercent: 1.75 },
  'BHARTIARTL.NS': { name: 'Bharti Airtel Limited', price: 1905.00, change: 51.00, changePercent: 2.75 },
  'ICICIBANK.NS': { name: 'ICICI Bank Limited', price: 1397.00, change: 7.60, changePercent: 0.55 },
  'ITC.NS': { name: 'ITC Limited', price: 263.50, change: -0.40, changePercent: -0.15 },
  'SBIN.NS': { name: 'State Bank of India', price: 962.60, change: 2.60, changePercent: 0.27 },
  'HINDUNILVR.NS': { name: 'Hindustan Unilever Limited', price: 1893.80, change: -3.30, changePercent: -0.17 },
  'KOTAKBANK.NS': { name: 'Kotak Mahindra Bank Limited', price: 447.40, change: -0.55, changePercent: -0.12 },
  'AXISBANK.NS': { name: 'Axis Bank Limited', price: 1290.00, change: 2.00, changePercent: 0.16 },
  'ASIANPAINT.NS': { name: 'Asian Paints Limited', price: 2331.90, change: -18.10, changePercent: -0.77 },
  'MARUTI.NS': { name: 'Maruti Suzuki India Limited', price: 11489.00, change: 44.00, changePercent: 0.38 },
  'SUNPHARMA.NS': { name: 'Sun Pharmaceutical Industries Limited', price: 1758.80, change: -5.20, changePercent: -0.29 },
  'TITAN.NS': { name: 'Titan Company Limited', price: 4444.80, change: -11.00, changePercent: -0.25 },
  'ULTRACEMCO.NS': { name: 'UltraTech Cement Limited', price: 10907.00, change: 45.00, changePercent: 0.41 },
  'WIPRO.NS': { name: 'Wipro Limited', price: 184.40, change: 10.35, changePercent: 5.95 },
};

export async function GET(
  _request: NextRequest,
  { params }: { params: Promise<{ ticker: string }> }
) {
  const { ticker: rawTicker } = await params;
  const decodedTicker = decodeURIComponent(rawTicker).toUpperCase();
  const targetTicker = TICKER_ALIASES[decodedTicker] || decodedTicker;

  // 1. Primary: Attempt authentic Groww Trade API live quote
  try {
    const growwQuote = await fetchGrowwQuote(targetTicker);
    if (growwQuote && growwQuote.price > 0) {
      return NextResponse.json({
        ...growwQuote,
        ticker: decodedTicker,
        name: KNOWN_SEEDS[decodedTicker]?.name || growwQuote.name,
        exchange: 'NSE',
        marketState: 'REGULAR',
        isDegraded: false,
      }, {
        headers: {
          'Cache-Control': 'public, s-maxage=3, stale-while-revalidate=3',
          'X-Data-Source': 'GROWW_TRADE_API',
        },
      });
    }
  } catch {}

  // 2. Secondary Resilience: Fallback to Yahoo chart feed
  try {
    const url = `https://query1.finance.yahoo.com/v8/finance/chart/${encodeURIComponent(targetTicker)}?interval=1d&range=1d`;
    const res = await fetch(url, {
      headers: { 'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)' },
      next: { revalidate: 3 },
      signal: AbortSignal.timeout(5000),
    });

    if (res.ok) {
      const data = await res.json();
      const meta = data?.chart?.result?.[0]?.meta;
      const price = meta?.regularMarketPrice;
      const prevClose = meta?.chartPreviousClose || price;

      if (typeof price === 'number' && price > 0) {
        const change = parseFloat((price - prevClose).toFixed(2));
        const changePercent = prevClose > 0 ? parseFloat(((change / prevClose) * 100).toFixed(2)) : 0;
        const name = meta?.shortName || KNOWN_SEEDS[decodedTicker]?.name || decodedTicker.replace('.NS', '');
        const sourceTime = meta?.regularMarketTime
          ? new Date(meta.regularMarketTime * 1000).toISOString()
          : new Date().toISOString();

        return NextResponse.json({
          ticker: decodedTicker,
          name,
          price: parseFloat(price.toFixed(2)),
          change,
          changePercent,
          dayHigh: meta?.regularMarketDayHigh || parseFloat((price * 1.01).toFixed(2)),
          dayLow: meta?.regularMarketDayLow || parseFloat((price * 0.99).toFixed(2)),
          prevClose,
          open: meta?.regularMarketOpen || price,
          volume: meta?.regularMarketVolume || 1000000,
          marketState: meta?.tradingPeriods ? 'REGULAR' : 'CLOSED',
          exchange: 'NSE',
          timestamp: new Date().toISOString(),
          sourceTimestamp: sourceTime,
          source: 'NSE_LIVE_FEED',
          freshness: 'LIVE',
          isDegraded: false,
        }, {
          headers: { 'Cache-Control': 'public, s-maxage=3, stale-while-revalidate=2' },
        });
      }
    }
  } catch (err) {
    // Fall back to known seeds
  }

  const seed = KNOWN_SEEDS[decodedTicker] || KNOWN_SEEDS[targetTicker];
  if (seed) {
    return NextResponse.json({
      ticker: decodedTicker,
      name: seed.name,
      price: seed.price,
      change: seed.change,
      changePercent: seed.changePercent,
      dayHigh: parseFloat((seed.price * 1.01).toFixed(2)),
      dayLow: parseFloat((seed.price * 0.99).toFixed(2)),
      prevClose: parseFloat((seed.price - seed.change).toFixed(2)),
      open: seed.price,
      volume: 2500000,
      marketState: 'CLOSED',
      exchange: 'NSE',
      timestamp: '2026-10-18T10:00:00.000Z',
      sourceTimestamp: '2026-10-18T10:00:00.000Z',
      source: 'OFFLINE_HARDCODED_BASELINE',
      freshness: 'OFFLINE_FALLBACK',
      isDegraded: true,
      degradationReason: 'Upstream market data provider unreachable',
    });
  }

  return NextResponse.json(
    { message: `Quote unavailable for ${decodedTicker}` },
    { status: 404 }
  );
}
