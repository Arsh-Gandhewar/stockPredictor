'use client';

import { useEffect, useState } from 'react';
import CandlestickChart from '@/components/charts/candlestick-chart';
import { fetchFnoJson, FnoOverviewResponse } from '@/lib/fno-api';

export default function FnoMarketOverviewPage() {
  const [data, setData] = useState<FnoOverviewResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    const load = () =>
      fetchFnoJson<FnoOverviewResponse>('/api/market/overview')
        .then((res) => {
          if (active) {
            setData(res);
            setError(null);
          }
        })
        .catch((err) => {
          if (active) setError(err instanceof Error ? err.message : 'Failed to load market overview');
        });
    load();
    const timer = setInterval(load, 5000);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, []);

  if (error && !data) {
    return (
      <div className="rounded-lg border border-rose-500/40 bg-rose-950/20 p-5 text-sm text-rose-200">
        F&amp;O Analytics Backend unreachable ({error}). Start FastAPI (`uvicorn nifty_fno.api.main:app --port 8000`) to inspect live/replay metrics.
      </div>
    );
  }

  if (!data) {
    return <div className="p-6 text-sm text-muted-foreground">Loading NIFTY 50 overview...</div>;
  }

  const pos = data.nifty.change >= 0;

  return (
    <div className="space-y-4">
      {data.is_demo && (
        <div className="rounded-lg border border-amber-500/40 bg-amber-950/25 px-4 py-2 text-xs text-amber-200">
          DEMO MODE ACTIVE — Displayed figures are clearly labelled synthetic/replay data, not live NSE exchange quotes.
        </div>
      )}

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-6">
        <div className="rounded-lg border border-border bg-card p-3.5">
          <div className="text-[11px] uppercase tracking-wider text-muted-foreground">NIFTY 50 Spot</div>
          <div className="mt-1 text-xl font-semibold text-white tabular-nums">{data.nifty.spot.toFixed(2)}</div>
          <div className={`text-xs font-mono tabular-nums ${pos ? 'text-emerald-400' : 'text-rose-400'}`}>
            {pos ? '+' : ''}{data.nifty.change.toFixed(2)} ({pos ? '+' : ''}{data.nifty.change_pct.toFixed(2)}%)
          </div>
        </div>

        <div className="rounded-lg border border-border bg-card p-3.5">
          <div className="text-[11px] uppercase tracking-wider text-muted-foreground">Futures / Basis</div>
          <div className="mt-1 text-xl font-semibold text-white tabular-nums">
            {data.nifty.futures !== null ? data.nifty.futures.toFixed(2) : 'UNAVAILABLE'}
          </div>
          <div className="text-xs font-mono text-muted-foreground tabular-nums">
            {data.nifty.futures_basis !== null
              ? `Basis ${data.nifty.futures_basis >= 0 ? '+' : ''}${data.nifty.futures_basis.toFixed(2)} | Lot ${data.nifty.lot_size}`
              : `Spot Feed | Lot ${data.nifty.lot_size}`}
          </div>
        </div>

        <div className="rounded-lg border border-border bg-card p-3.5">
          <div className="text-[11px] uppercase tracking-wider text-muted-foreground">India VIX</div>
          <div className="mt-1 text-xl font-semibold text-white tabular-nums">
            {data.india_vix !== null ? data.india_vix.toFixed(2) : 'UNAVAILABLE'}
          </div>
          <div className="text-xs font-mono text-muted-foreground">Expiry {data.nifty.expiry_date}</div>
        </div>

        <div className="rounded-lg border border-border bg-card p-3.5">
          <div className="text-[11px] uppercase tracking-wider text-muted-foreground">GIFT NIFTY</div>
          <div className="mt-1 text-lg font-semibold text-foreground tabular-nums">
            {data.gift_nifty.close ? data.gift_nifty.close.toFixed(2) : data.gift_nifty.status}
          </div>
          <div className="truncate text-[11px] text-muted-foreground" title={data.gift_nifty.unavailable_reason || ''}>
            {data.gift_nifty.unavailable_reason || 'NSE IX Feed'}
          </div>
        </div>

        <div className="rounded-lg border border-border bg-card p-3.5">
          <div className="text-[11px] uppercase tracking-wider text-muted-foreground">Market Breadth</div>
          <div className="mt-1 text-xl font-semibold text-white tabular-nums">
            {data.breadth.advancing} / {data.breadth.declining}
          </div>
          <div className="text-xs font-mono text-muted-foreground tabular-nums">
            A/D {data.breadth.ad_ratio ?? 'N/A'} | EMA20 {data.breadth.pct_above_ema20 !== null ? `${(data.breadth.pct_above_ema20 * 100).toFixed(0)}%` : 'N/A'}
          </div>
        </div>

        <div className="rounded-lg border border-border bg-card p-3.5">
          <div className="text-[11px] uppercase tracking-wider text-muted-foreground">Market Regime</div>
          <div className="mt-1 text-sm font-semibold text-sky-300">{data.regime.label}</div>
          <div className="text-xs font-mono text-muted-foreground tabular-nums">
            {data.regime.confidence !== null ? `Conf ${(data.regime.confidence * 100).toFixed(0)}%` : 'Spot Technical Regime'} | PCR {data.options_summary.pcr_oi ?? 'N/A'}
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <div className="rounded-lg border border-border bg-card p-4 lg:col-span-2">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="text-sm font-semibold text-foreground">NIFTY Underlying Intraday / Historical Chart</h2>
            <span className="text-xs font-mono text-muted-foreground">As of {data.as_of_ist}</span>
          </div>
          <CandlestickChart data={data.candles} height={360} ticker="NIFTY 50" showVolume />
        </div>

        <div className="space-y-4">
          <div className="rounded-lg border border-border bg-card p-4">
            <h2 className="mb-2 text-sm font-semibold text-foreground">Global Market Overview</h2>
            <div className="space-y-2 text-xs">
              {data.global_cues.map((cue) => (
                <div key={cue.symbol} className="flex items-center justify-between border-b border-slate-900 pb-1.5">
                  <span className="text-foreground/85">{cue.name} ({cue.symbol})</span>
                  <span className="font-mono text-muted-foreground">{cue.status}</span>
                </div>
              ))}
            </div>
          </div>

          <div className="rounded-lg border border-border bg-card p-4">
            <h2 className="mb-2 text-sm font-semibold text-foreground">Upcoming Economic Events</h2>
            <div className="space-y-2 text-xs">
              {data.upcoming_events.map((ev) => (
                <div key={ev.event_id} className="rounded border border-border bg-muted/30 p-2">
                  <div className="flex items-center justify-between">
                    <span className="font-medium text-foreground">{ev.title}</span>
                    <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-foreground/85">
                      {ev.category}
                    </span>
                  </div>
                  <div className="mt-1 font-mono text-[11px] text-muted-foreground">
                    Event: {ev.event_time} ({ev.source})
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
