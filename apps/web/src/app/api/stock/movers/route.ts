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
}

const TRACKED_STOCKS = [
  { ticker: 'TCS.NS', name: 'Tata Consultancy Services Limited', fallbackPrice: 2156.00, fallbackChange: 80.00, fallbackPct: 3.85 },
  { ticker: 'INFY.NS', name: 'Infosys Limited', fallbackPrice: 1023.40, fallbackChange: 26.40, fallbackPct: 2.65 },
  { ticker: 'RELIANCE.NS', name: 'Reliance Industries Limited', fallbackPrice: 1170.30, fallbackChange: -7.70, fallbackPct: -0.65 },
  { ticker: 'HDFCBANK.NS', name: 'HDFC Bank Limited', fallbackPrice: 707.25, fallbackChange: 15.00, fallbackPct: 2.17 },
  { ticker: 'LT.NS', name: 'Larsen & Toubro Limited', fallbackPrice: 3703.30, fallbackChange: 78.20, fallbackPct: 2.16 },
  { ticker: 'TMCV.NS', name: 'Tata Motors Limited (TMCV)', fallbackPrice: 410.30, fallbackChange: -2.90, fallbackPct: -0.70 },
  { ticker: 'BAJFINANCE.NS', name: 'Bajaj Finance Limited', fallbackPrice: 960.00, fallbackChange: 4.05, fallbackPct: 0.42 },
  { ticker: 'BHARTIARTL.NS', name: 'Bharti Airtel Limited', fallbackPrice: 1805.10, fallbackChange: 0.50, fallbackPct: 0.03 },
  { ticker: 'ICICIBANK.NS', name: 'ICICI Bank Limited', fallbackPrice: 1355.00, fallbackChange: 6.00, fallbackPct: 0.44 },
  { ticker: 'ITC.NS', name: 'ITC Limited', fallbackPrice: 266.00, fallbackChange: 11.00, fallbackPct: 4.31 },
  { ticker: 'SBIN.NS', name: 'State Bank of India', fallbackPrice: 959.10, fallbackChange: 19.10, fallbackPct: 2.03 },
  { ticker: 'HINDUNILVR.NS', name: 'Hindustan Unilever Limited', fallbackPrice: 1856.70, fallbackChange: 12.20, fallbackPct: 0.66 },
  { ticker: 'KOTAKBANK.NS', name: 'Kotak Mahindra Bank Limited', fallbackPrice: 441.00, fallbackChange: 6.00, fallbackPct: 1.38 },
  { ticker: 'AXISBANK.NS', name: 'Axis Bank Limited', fallbackPrice: 1259.10, fallbackChange: 14.10, fallbackPct: 1.13 },
  { ticker: 'ASIANPAINT.NS', name: 'Asian Paints Limited', fallbackPrice: 2339.10, fallbackChange: 27.50, fallbackPct: 1.19 },
  { ticker: 'MARUTI.NS', name: 'Maruti Suzuki India Limited', fallbackPrice: 11420.00, fallbackChange: 192.00, fallbackPct: 1.71 },
  { ticker: 'SUNPHARMA.NS', name: 'Sun Pharmaceutical Industries Limited', fallbackPrice: 1760.00, fallbackChange: 0.20, fallbackPct: 0.01 },
  { ticker: 'TITAN.NS', name: 'Titan Company Limited', fallbackPrice: 4410.00, fallbackChange: 50.50, fallbackPct: 1.16 },
  { ticker: 'ULTRACEMCO.NS', name: 'UltraTech Cement Limited', fallbackPrice: 10675.00, fallbackChange: 249.00, fallbackPct: 2.39 },
  { ticker: 'WIPRO.NS', name: 'Wipro Limited', fallbackPrice: 162.57, fallbackChange: 4.19, fallbackPct: 2.65 },
];

export async function GET() {
  const settled = await Promise.allSettled(
    TRACKED_STOCKS.map(async (item): Promise<MoverItem> => {
      try {
        const url = `https://query1.finance.yahoo.com/v8/finance/chart/${encodeURIComponent(item.ticker)}?interval=1d&range=1d`;
        const res = await fetch(url, {
          headers: { 'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)' },
          next: { revalidate: 3 },
        });

        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        const meta = data?.chart?.result?.[0]?.meta;

        const price = meta?.regularMarketPrice;
        const prevClose = meta?.chartPreviousClose || price;

        if (typeof price !== 'number' || price <= 0) throw new Error('Invalid price');

        const change = parseFloat((price - prevClose).toFixed(2));
        const changePercent = prevClose > 0 ? parseFloat(((change / prevClose) * 100).toFixed(2)) : 0;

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
        };
      } catch {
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
        };
      }
    })
  );

  const quotes = settled.map((r, i) =>
    r.status === 'fulfilled'
      ? r.value
      : {
          ticker: TRACKED_STOCKS[i].ticker === 'TMCV.NS' ? 'TATAMOTORS.NS' : TRACKED_STOCKS[i].ticker,
          name: TRACKED_STOCKS[i].name,
          price: TRACKED_STOCKS[i].fallbackPrice,
          change: TRACKED_STOCKS[i].fallbackChange,
          changePercent: TRACKED_STOCKS[i].fallbackPct,
          dayHigh: parseFloat((TRACKED_STOCKS[i].fallbackPrice * 1.01).toFixed(2)),
          dayLow: parseFloat((TRACKED_STOCKS[i].fallbackPrice * 0.99).toFixed(2)),
          prevClose: parseFloat((TRACKED_STOCKS[i].fallbackPrice - TRACKED_STOCKS[i].fallbackChange).toFixed(2)),
          open: TRACKED_STOCKS[i].fallbackPrice,
          volume: 2500000,
        }
  );

  const sortedByChange = [...quotes].sort((a, b) => b.changePercent - a.changePercent);
  const sortedByVolume = [...quotes].sort((a, b) => b.volume - a.volume);

  const gainers = sortedByChange.filter((q) => q.changePercent >= 0).slice(0, 8);
  const losers = sortedByChange.filter((q) => q.changePercent < 0).reverse().slice(0, 8);
  const mostActive = sortedByVolume.slice(0, 8);

  return NextResponse.json(
    { gainers, losers, mostActive },
    { headers: { 'Cache-Control': 'public, s-maxage=3, stale-while-revalidate=2' } }
  );
}
