const RAW_EXPLICIT_FNO_URL = (process.env.NEXT_PUBLIC_FNO_API_URL || '').trim().replace(/\/$/, '');

function getExplicitExternalFnoUrl(): string {
  if (!RAW_EXPLICIT_FNO_URL) return '';
  if (
    typeof window !== 'undefined' &&
    !['localhost', '127.0.0.1'].includes(window.location.hostname) &&
    /^https?:\/\/(localhost|127\.0\.0\.1)(:\d+)?$/i.test(RAW_EXPLICIT_FNO_URL)
  ) {
    return '';
  }
  return RAW_EXPLICIT_FNO_URL;
}

export const FNO_API_BASE = RAW_EXPLICIT_FNO_URL || '/api/fno';

export function getFnoWsUrl(): string | null {
  const ext = getExplicitExternalFnoUrl();
  if (ext) {
    return ext.replace(/^http/i, 'ws') + '/ws/live';
  }
  if (typeof window !== 'undefined' && ['localhost', '127.0.0.1'].includes(window.location.hostname)) {
    return 'ws://localhost:8000/ws/live';
  }
  return null;
}

export const FNO_WS_URL = getFnoWsUrl() || '';

export interface FnoOverviewResponse {
  as_of_ist: string;
  data_mode: 'LIVE' | 'REPLAY' | 'DEMO';
  is_demo: boolean;
  nifty: {
    spot: number;
    futures: number | null;
    futures_basis: number | null;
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
    confidence: number | null;
    volatility_quantile: number | null;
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

async function rawFetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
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

export async function fetchFnoJson<T>(path: string, init?: RequestInit): Promise<T> {
  const ext = getExplicitExternalFnoUrl();
  if (ext) {
    return rawFetchJson<T>(`${ext}${path}`, init);
  }
  const isLocalHost =
    typeof window !== 'undefined' && ['localhost', '127.0.0.1'].includes(window.location.hostname);
  if (isLocalHost) {
    try {
      return await rawFetchJson<T>(`http://localhost:8000${path}`, init);
    } catch {
      return rawFetchJson<T>(`/api/fno${path}`, init);
    }
  }
  return rawFetchJson<T>(`/api/fno${path}`, init);
}
