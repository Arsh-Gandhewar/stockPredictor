export const FNO_API_BASE =
  process.env.NEXT_PUBLIC_FNO_API_URL || 'http://localhost:8000';

export const FNO_WS_URL = FNO_API_BASE.replace(/^http/i, 'ws') + '/ws/live';

export interface FnoOverviewResponse {
  as_of_ist: string;
  data_mode: 'LIVE' | 'REPLAY' | 'DEMO';
  is_demo: boolean;
  nifty: {
    spot: number;
    futures: number;
    futures_basis: number;
    change: number;
    change_pct: number;
    expiry_date: string;
    lot_size: number;
  };
  india_vix: number | null;
  gift_nifty: {
    symbol: string;
    status: string;
    close?: number | null;
    unavailable_reason?: string | null;
  };
  regime: {
    label: string;
    confidence: number;
    volatility_quantile: number;
    trend_score: number;
  };
  breadth: {
    advancing: number;
    declining: number;
    unchanged: number;
    ad_ratio: number | null;
    pct_above_ema20: number | null;
    pct_above_vwap: number | null;
    heavyweight_contributions_pct: Record<string, number>;
    sector_returns_pct: Record<string, number>;
    note?: string;
  };
  options_summary: {
    atm_strike: number | null;
    atm_straddle: number | null;
    pcr_oi: number | null;
    max_pain: number | null;
  };
  candles: Array<{
    time: number;
    open: number;
    high: number;
    low: number;
    close: number;
    volume: number;
  }>;
  upcoming_events: Array<{
    event_id: string;
    title: string;
    category: string;
    country: string;
    event_time: string;
    known_at: string;
    source: string;
  }>;
  global_cues: Array<{
    symbol: string;
    name: string;
    status: string;
  }>;
}

export async function fetchFnoJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${FNO_API_BASE}${path}`, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...(init?.headers || {}),
    },
    cache: 'no-store',
  });
  if (!res.ok) {
    const errText = await res.text().catch(() => res.statusText);
    throw new Error(`F&O API ${res.status}: ${errText}`);
  }
  return res.json() as Promise<T>;
}
