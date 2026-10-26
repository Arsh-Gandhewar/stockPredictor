import { NextResponse } from 'next/server';

const NSE_HOLIDAYS_2026: Record<string, { name: string; muhurat?: boolean }> = {
  '2026-01-26': { name: 'Republic Day' },
  '2026-02-16': { name: 'Mahashivratri' },
  '2026-03-03': { name: 'Holi' },
  '2026-03-20': { name: 'Id-Ul-Fitr' },
  '2026-04-03': { name: 'Good Friday' },
  '2026-04-14': { name: 'Dr. Ambedkar Jayanti' },
  '2026-05-01': { name: 'Maharashtra Day' },
  '2026-05-28': { name: 'Bakri Id' },
  '2026-08-15': { name: 'Independence Day' },
  '2026-09-15': { name: 'Ganesh Chaturthi' },
  '2026-10-02': { name: 'Mahatma Gandhi Jayanti' },
  '2026-10-20': { name: 'Dussehra' },
  '2026-11-09': { name: 'Diwali Laxmi Pujan', muhurat: true },
  '2026-11-24': { name: 'Guru Nanak Jayanti' },
  '2026-12-25': { name: 'Christmas' },
};

export async function GET() {
  const now = new Date();
  // Format current date and time strictly in Asia/Kolkata timezone
  const istFormatter = new Intl.DateTimeFormat('en-CA', {
    timeZone: 'Asia/Kolkata',
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    hour12: false,
  });

  const parts = istFormatter.formatToParts(now);
  const partMap: Record<string, string> = {};
  for (const p of parts) partMap[p.type] = p.value;

  const yyyyMmDd = `${partMap.year}-${partMap.month}-${partMap.day}`;
  const hours = parseInt(partMap.hour, 10);
  const minutes = parseInt(partMap.minute, 10);
  const totalMins = hours * 60 + minutes;

  // Day of week in IST
  const dayOfWeek = new Date(`${yyyyMmDd}T12:00:00Z`).getUTCDay(); // 0 is Sunday, 6 is Saturday
  const isWeekend = dayOfWeek === 0 || dayOfWeek === 6;

  const holiday = NSE_HOLIDAYS_2026[yyyyMmDd];

  let status: 'OPEN' | 'CLOSED' | 'PRE_OPEN' | 'HOLIDAY' = 'CLOSED';
  let session = 'CLOSED';
  let isTradable = false;

  if (holiday && !holiday.muhurat) {
    status = 'HOLIDAY';
    session = `HOLIDAY_${holiday.name.toUpperCase().replace(/\s+/g, '_')}`;
  } else if (holiday?.muhurat) {
    // Muhurat trading session: 18:00 - 19:15 IST
    if (totalMins >= 18 * 60 && totalMins <= 19 * 60 + 15) {
      status = 'OPEN';
      session = 'MUHURAT_TRADING';
      isTradable = true;
    } else {
      status = 'CLOSED';
      session = 'MUHURAT_AWAITING';
    }
  } else if (isWeekend) {
    status = 'CLOSED';
    session = 'WEEKEND_CLOSED';
  } else {
    // Regular trading day: Monday - Friday
    if (totalMins >= 9 * 60 && totalMins < 9 * 60 + 15) {
      status = 'PRE_OPEN';
      session = 'PRE_MARKET_AUCTION';
      isTradable = false;
    } else if (totalMins >= 9 * 60 + 15 && totalMins <= 15 * 60 + 30) {
      status = 'OPEN';
      session = 'REGULAR_TRADING';
      isTradable = true;
    } else if (totalMins > 15 * 60 + 30 && totalMins <= 16 * 60) {
      status = 'CLOSED';
      session = 'POST_MARKET_SETTLEMENT';
    } else {
      status = 'CLOSED';
      session = 'AFTER_HOURS_CLOSED';
    }
  }

  return NextResponse.json({
    status,
    session,
    isTradable,
    timestamp: now.toISOString(),
    timezone: 'Asia/Kolkata',
    exchange: 'NSE',
    holidayName: holiday?.name || null,
    source: 'NSE_CALENDAR_ENGINE',
    freshness: 'LIVE',
    isDegraded: false,
  }, {
    headers: {
      'Cache-Control': 'public, s-maxage=10, stale-while-revalidate=5',
    },
  });
}
