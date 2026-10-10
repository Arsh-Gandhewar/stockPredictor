import { NextRequest, NextResponse } from 'next/server';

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

  let interval = '1d';
  if (range === '1d') interval = '5m';
  else if (range === '1w') interval = '15m';
  else if (range === '5y') interval = '1wk';
  else if (range === 'max') interval = '1mo';

  try {
    const url = `https://query1.finance.yahoo.com/v8/finance/chart/${encodeURIComponent(targetTicker)}?range=${range}&interval=${interval}`;
    const res = await fetch(url, {
      headers: { 'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)' },
      next: { revalidate: range === '1d' ? 3 : 60 },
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
            const timeVal = range === '1d' || range === '1w'
              ? timestamps[i] * 1000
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

        if (candles.length > 0) {
          return NextResponse.json(candles, {
            headers: { 'Cache-Control': 'public, s-maxage=5, stale-while-revalidate=5' },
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
