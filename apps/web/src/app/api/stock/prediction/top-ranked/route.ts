import { NextResponse } from 'next/server';
import { resolveUniverseScreeningRoute } from '@/lib/equity-screener';

export async function GET() {
  const { items, source } = await resolveUniverseScreeningRoute('top-ranked');
  return NextResponse.json(items, {
    headers: {
      'Cache-Control': 'public, s-maxage=30, stale-while-revalidate=30',
      'X-Prediction-Source': source,
    },
  });
}
