import { NextResponse } from 'next/server';

export async function GET() {
  // Determine if NSE is currently open (Monday-Friday 09:15 - 15:30 IST)
  const now = new Date();
  const utcHours = now.getUTCHours();
  const utcMinutes = now.getUTCMinutes();
  const istTotalMinutes = utcHours * 60 + utcMinutes + 330; // +5:30
  const normalizedIstMinutes = istTotalMinutes % (24 * 60);

  const istDay = (now.getUTCDay() + Math.floor(istTotalMinutes / (24 * 60))) % 7;
  const isWeekday = istDay >= 1 && istDay <= 5;
  const isMarketHours = normalizedIstMinutes >= (9 * 60 + 15) && normalizedIstMinutes <= (15 * 60 + 30);
  const isOpen = isWeekday && isMarketHours;

  return NextResponse.json({
    status: isOpen ? 'OPEN' : 'CLOSED',
    timestamp: new Date().toISOString(),
    timezone: 'IST',
    exchange: 'NSE',
    session: isOpen ? 'REGULAR_TRADING' : 'POST_MARKET_SETTLEMENT',
  }, {
    headers: {
      'Cache-Control': 'public, s-maxage=10, stale-while-revalidate=5',
    },
  });
}
