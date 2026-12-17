import { NextRequest, NextResponse } from 'next/server';
import { fetchGrowwHistoricalCandles } from '@/lib/groww';

const TICKER_ALIASES: Record<string, string> = {
  'TATAMOTORS.NS': 'TMCV.NS',
  'TATAMOTORS.BO': 'TMCV.BO',
  'TATAMOTORS': 'TMCV.NS',
};

export async function GET(
  request: NextRequest,
  { params }: { params: Promise<{ ticker: string }> }
) {
  const { ticker: rawTicker } = await params;
  const decodedTicker = decodeURIComponent(rawTicker).toUpperCase();
  const targetTicker = TICKER_ALIASES[decodedTicker] || decodedTicker;

  const { searchParams } = new URL(request.url);
  const range = searchParams.get('range') || '6mo';

  // 1. Primary: Attempt Groww Trade API authentic candlestick historical data
  try {
    const growwCandles = await fetchGrowwHistoricalCandles(targetTicker, range);
    if (growwCandles && growwCandles.length > 0) {
      return NextResponse.json(growwCandles, {
        headers: {
          'Cache-Control': 'public, s-maxage=5, stale-while-revalidate=5',
          'X-Data-Source': 'GROWW_TRADE_API',
        },
      });
    }
  } catch {}

  // 2. Secondary Resilience: Fallback to Yahoo Finance v8 chart stream
  const is5mIntraday = range === '5m' || range === '1d';
  const isIntraday = is5mIntraday || range === '1w';
  let yahooRange = range;
  let interval = '1d';
  if (is5mIntraday) {
    yahooRange = '5d'; // fetch 5 trading days of 5m bars so opening minutes always show full chart
    interval = '5m';
  } else if (range === '1w') {
    interval = '15m';
  } else if (range === '5y') {
    interval = '1wk';
  } else if (range === 'max') {
    interval = '1mo';
  }

  try {
    const url = `https://query1.finance.yahoo.com/v8/finance/chart/${encodeURIComponent(targetTicker)}?range=${yahooRange}&interval=${interval}`;
    const res = await fetch(url, {
      headers: { 'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)' },
      next: { revalidate: is5mIntraday ? 3 : 60 },
      signal: AbortSignal.timeout(5000),
    });

    if (res.ok) {
      const data = await res.json();
      const result = data?.chart?.result?.[0];
      const timestamps: number[] = result?.timestamp || [];
      const quotes = result?.indicators?.quote?.[0];

      if (timestamps.length > 0 && quotes) {
        const candles = [];
        for (let i = 0; i < timestamps.length; i++) {
          const c = quotes.close?.[i];
          const o = quotes.open?.[i];
          const h = quotes.high?.[i];
          const l = quotes.low?.[i];
          const v = quotes.volume?.[i];

          if (typeof c === 'number' && !isNaN(c)) {
            // lightweight-charts requires Unix seconds (not milliseconds) for intraday series
            const timeVal = isIntraday
              ? Math.floor(timestamps[i])
              : new Date(timestamps[i] * 1000).toISOString().split('T')[0];

            candles.push({
              time: timeVal,
              open: parseFloat((o ?? c).toFixed(2)),
              high: parseFloat((h ?? c).toFixed(2)),
              low: parseFloat((l ?? c).toFixed(2)),
              close: parseFloat(c.toFixed(2)),
              volume: v || 0,
            });
          }
        }

        const outCandles = is5mIntraday && candles.length > 85 ? candles.slice(-85) : candles;
        if (outCandles.length > 0) {
          return NextResponse.json(outCandles, {
            headers: {
              'Cache-Control': 'public, s-maxage=5, stale-while-revalidate=5',
              'X-Data-Source': 'YAHOO_FALLBACK',
            },
          });
        }
      }
    }
  } catch (err) {}

  return NextResponse.json(
    { message: `Chart unavailable for ${decodedTicker}` },
    { status: 404 }
  );
}
