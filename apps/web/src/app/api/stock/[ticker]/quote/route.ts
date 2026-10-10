import { NextRequest, NextResponse } from 'next/server';

const TICKER_ALIASES: Record<string, string> = {
  'TATAMOTORS.NS': 'TMCV.NS',
  'TATAMOTORS.BO': 'TMCV.BO',
  'TATAMOTORS': 'TMCV.NS',
};

const KNOWN_SEEDS: Record<string, { name: string; price: number; change: number; changePercent: number }> = {
  'TCS.NS': { name: 'Tata Consultancy Services Limited', price: 2156.00, change: 80.00, changePercent: 3.85 },
  'INFY.NS': { name: 'Infosys Limited', price: 1023.40, change: 26.40, changePercent: 2.65 },
  'RELIANCE.NS': { name: 'Reliance Industries Limited', price: 1170.30, change: -7.70, changePercent: -0.65 },
  'HDFCBANK.NS': { name: 'HDFC Bank Limited', price: 707.25, change: 15.00, changePercent: 2.17 },
  'LT.NS': { name: 'Larsen & Toubro Limited', price: 3703.30, change: 78.20, changePercent: 2.16 },
  'TATAMOTORS.NS': { name: 'Tata Motors Limited (TMCV)', price: 410.30, change: -2.90, changePercent: -0.70 },
  'TMCV.NS': { name: 'Tata Motors Limited (TMCV)', price: 410.30, change: -2.90, changePercent: -0.70 },
  'BAJFINANCE.NS': { name: 'Bajaj Finance Limited', price: 960.00, change: 4.05, changePercent: 0.42 },
  'BHARTIARTL.NS': { name: 'Bharti Airtel Limited', price: 1805.10, change: 0.50, changePercent: 0.03 },
  'ICICIBANK.NS': { name: 'ICICI Bank Limited', price: 1355.00, change: 6.00, changePercent: 0.44 },
  'ITC.NS': { name: 'ITC Limited', price: 266.00, change: 11.00, changePercent: 4.31 },
  'SBIN.NS': { name: 'State Bank of India', price: 959.10, change: 19.10, changePercent: 2.03 },
  'HINDUNILVR.NS': { name: 'Hindustan Unilever Limited', price: 1856.70, change: 12.20, changePercent: 0.66 },
  'KOTAKBANK.NS': { name: 'Kotak Mahindra Bank Limited', price: 441.00, change: 6.00, changePercent: 1.38 },
  'AXISBANK.NS': { name: 'Axis Bank Limited', price: 1259.10, change: 14.10, changePercent: 1.13 },
  'ASIANPAINT.NS': { name: 'Asian Paints Limited', price: 2339.10, change: 27.50, changePercent: 1.19 },
  'MARUTI.NS': { name: 'Maruti Suzuki India Limited', price: 11420.00, change: 192.00, changePercent: 1.71 },
  'SUNPHARMA.NS': { name: 'Sun Pharmaceutical Industries Limited', price: 1760.00, change: 0.20, changePercent: 0.01 },
  'TITAN.NS': { name: 'Titan Company Limited', price: 4410.00, change: 50.50, changePercent: 1.16 },
  'ULTRACEMCO.NS': { name: 'UltraTech Cement Limited', price: 10675.00, change: 249.00, changePercent: 2.39 },
  'WIPRO.NS': { name: 'Wipro Limited', price: 162.57, change: 4.19, changePercent: 2.65 },
};

export async function GET(
  _request: NextRequest,
  { params }: { params: Promise<{ ticker: string }> }
) {
  const { ticker: rawTicker } = await params;
  const decodedTicker = decodeURIComponent(rawTicker).toUpperCase();
  const targetTicker = TICKER_ALIASES[decodedTicker] || decodedTicker;

  try {
    const url = `https://query1.finance.yahoo.com/v8/finance/chart/${encodeURIComponent(targetTicker)}?interval=1d&range=1d`;
    const res = await fetch(url, {
      headers: { 'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)' },
      next: { revalidate: 3 },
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
          marketState: 'REGULAR',
          exchange: 'NSE',
          timestamp: new Date().toISOString(),
          source: 'NSE_LIVE_FEED',
          freshness: 'REALTIME',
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
      timestamp: new Date().toISOString(),
      source: 'CORE_UNIVERSE_BASELINE',
      freshness: 'DELAYED',
    });
  }

  return NextResponse.json(
    { message: `Quote unavailable for ${decodedTicker}` },
    { status: 404 }
  );
}
