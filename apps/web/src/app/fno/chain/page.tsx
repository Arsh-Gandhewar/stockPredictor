'use client';

import { useEffect, useState } from 'react';
import { fetchFnoJson } from '@/lib/fno-api';

interface OptionLeg {
  ltp: number | null;
  bid: number | null;
  ask: number | null;
  oi: number | null;
  oi_change: number | null;
  volume: number | null;
  iv: number | null;
  delta: number | null;
  gamma: number | null;
  theta: number | null;
  vega: number | null;
}

interface ChainPayload {
  as_of_ist: string;
  expiry_date: string;
  data_mode: string;
  is_demo: boolean;
  chain_available?: boolean;
  unavailable_reason?: string | null;
  spot_price: number;
  futures_price: number | null;
  atm_strike: number;
  analytics: {
    pcr_oi: number | null;
    max_pain: number | null;
    atm_straddle: number | null;
    top_call_resistance: number | null;
    top_put_support: number | null;
    iv_skew_otm: number | null;
    positioning_regime: string | null;
  };
  rows: Array<{
    strike: number;
    is_atm: boolean;
    CE: OptionLeg | null;
    PE: OptionLeg | null;
  }>;
}

export default function FnoOptionsChainPage() {
  const [moneyness, setMoneyness] = useState<'ALL' | 'ATM' | 'ITM' | 'OTM'>('ALL');
  const [data, setData] = useState<ChainPayload | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    fetchFnoJson<ChainPayload>(`/api/options/chain?moneyness=${moneyness}`)
      .then((res) => {
        if (active) {
          setData(res);
          setError(null);
        }
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : 'Failed to load chain');
      });
    return () => {
      active = false;
    };
  }, [moneyness]);

  if (error) return <div className="rounded border border-rose-500/40 p-4 text-sm text-rose-200">{error}</div>;
  if (!data) return <div className="p-6 text-sm text-muted-foreground">Loading NIFTY option chain...</div>;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-border bg-card p-4 text-xs">
        <div className="flex flex-wrap gap-4 font-mono tabular-nums text-foreground/85">
          <span>Expiry: <strong className="text-white">{data.expiry_date}</strong></span>
          <span>Spot: <strong className="text-white">{data.spot_price.toFixed(2)}</strong></span>
          <span>ATM: <strong className="text-sky-300">{data.atm_strike}</strong></span>
          <span>PCR(OI): <strong>{data.analytics.pcr_oi ?? 'N/A'}</strong></span>
          <span>Max Pain: <strong>{data.analytics.max_pain ?? 'N/A'}</strong></span>
          <span>Straddle: <strong>{data.analytics.atm_straddle ?? 'N/A'}</strong></span>
          <span>Regime: <strong>{data.analytics.positioning_regime ?? 'N/A'}</strong></span>
        </div>

        <div className="flex items-center gap-1.5">
          {(['ALL', 'ATM', 'ITM', 'OTM'] as const).map((f) => (
            <button
              key={f}
              onClick={() => setMoneyness(f)}
              className={`rounded px-2.5 py-1 text-xs font-mono ${
                moneyness === f ? 'bg-slate-700 text-white' : 'bg-secondary text-muted-foreground hover:bg-slate-800'
              }`}
            >
              {f}
            </button>
          ))}
        </div>
      </div>

      {data.rows.length === 0 ? (
        <div className="rounded-lg border border-amber-500/40 bg-amber-950/20 p-5 text-xs text-amber-200">
          {data.unavailable_reason ||
            'Option chain quotes unavailable for this filter. Configure GROWW_API_KEY in Vercel or connect services/nifty-fno via FNO_API_URL for live/replay option chains.'}
        </div>
      ) : (
        <div className="overflow-x-auto rounded-lg border border-border bg-card">
        <table className="w-full border-collapse text-right text-xs font-mono tabular-nums">
          <thead>
            <tr className="border-b border-border bg-muted/70 text-[11px] text-muted-foreground">
              <th className="px-2 py-2">CE OI</th>
              <th className="px-2 py-2">ΔOI</th>
              <th className="px-2 py-2">Vol</th>
              <th className="px-2 py-2">IV</th>
              <th className="px-2 py-2">Delta</th>
              <th className="px-2 py-2">Bid / Ask</th>
              <th className="px-2 py-2">CE LTP</th>
              <th className="bg-slate-800/70 px-3 py-2 text-center text-foreground">STRIKE</th>
              <th className="px-2 py-2">PE LTP</th>
              <th className="px-2 py-2">Bid / Ask</th>
              <th className="px-2 py-2">Delta</th>
              <th className="px-2 py-2">IV</th>
              <th className="px-2 py-2">Vol</th>
              <th className="px-2 py-2">ΔOI</th>
              <th className="px-2 py-2">PE OI</th>
            </tr>
          </thead>
          <tbody>
            {data.rows.map((row) => (
              <tr
                key={row.strike}
                className={`border-b border-slate-900 hover:bg-muted/30 ${
                  row.is_atm ? 'bg-sky-950/30' : ''
                }`}
              >
                <td className="px-2 py-1.5 text-foreground/85">{row.CE?.oi?.toLocaleString() ?? '-'}</td>
                <td className="px-2 py-1.5 text-muted-foreground">{row.CE?.oi_change?.toLocaleString() ?? '-'}</td>
                <td className="px-2 py-1.5 text-muted-foreground">{row.CE?.volume?.toLocaleString() ?? '-'}</td>
                <td className="px-2 py-1.5 text-foreground/85">{row.CE?.iv !== null && row.CE?.iv !== undefined ? `${(row.CE.iv * 100).toFixed(1)}%` : '-'}</td>
                <td className="px-2 py-1.5 text-foreground/85">{row.CE?.delta?.toFixed(2) ?? '-'}</td>
                <td className="px-2 py-1.5 text-muted-foreground">{row.CE?.bid ?? '-'}/{row.CE?.ask ?? '-'}</td>
                <td className="px-2 py-1.5 font-semibold text-emerald-300">{row.CE?.ltp?.toFixed(2) ?? '-'}</td>
                <td className="bg-secondary px-3 py-1.5 text-center font-bold text-white">
                  {row.strike} {row.is_atm ? 'ATM' : ''}
                </td>
                <td className="px-2 py-1.5 font-semibold text-rose-300">{row.PE?.ltp?.toFixed(2) ?? '-'}</td>
                <td className="px-2 py-1.5 text-muted-foreground">{row.PE?.bid ?? '-'}/{row.PE?.ask ?? '-'}</td>
                <td className="px-2 py-1.5 text-foreground/85">{row.PE?.delta?.toFixed(2) ?? '-'}</td>
                <td className="px-2 py-1.5 text-foreground/85">{row.PE?.iv !== null && row.PE?.iv !== undefined ? `${(row.PE.iv * 100).toFixed(1)}%` : '-'}</td>
                <td className="px-2 py-1.5 text-muted-foreground">{row.PE?.volume?.toLocaleString() ?? '-'}</td>
                <td className="px-2 py-1.5 text-muted-foreground">{row.PE?.oi_change?.toLocaleString() ?? '-'}</td>
                <td className="px-2 py-1.5 text-foreground/85">{row.PE?.oi?.toLocaleString() ?? '-'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      )}
    </div>
  );
}
