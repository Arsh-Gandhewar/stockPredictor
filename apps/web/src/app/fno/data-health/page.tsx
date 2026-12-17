'use client';

import { useEffect, useState } from 'react';
import { fetchFnoJson } from '@/lib/fno-api';

interface DataHealthPayload {
  provider: string;
  data_mode: string;
  is_demo: boolean;
  connection_state: string;
  reconnect_count: number;
  last_event_time_ist: string | null;
  last_known_at_ist: string | null;
  missing_data_pct: number;
  duplicates_suppressed: number;
  out_of_order_events: number;
  stale_quotes_detected: number;
  database_backend: string;
  cache_backend: string;
  model_inference_status: string;
  unavailable_feeds: string[];
  limitations: string[];
}

interface SourceEntry {
  url: string;
  terms: string;
  available: string[];
  unavailable: string[];
}

interface SourcesRegistryPayload {
  verified_date: string;
  sources: Record<string, SourceEntry>;
}

export default function FnoDataHealthPage() {
  const [health, setHealth] = useState<DataHealthPayload | null>(null);
  const [sources, setSources] = useState<SourcesRegistryPayload | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    Promise.all([
      fetchFnoJson<DataHealthPayload>('/api/system/data-health'),
      fetchFnoJson<SourcesRegistryPayload>('/api/v1/sources'),
    ])
      .then(([h, s]) => {
        if (!active) return;
        setHealth(h);
        setSources(s);
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : 'Failed to load system data health');
      });
    return () => {
      active = false;
    };
  }, []);

  if (error) {
    return <div className="rounded-lg border border-rose-500/40 bg-rose-950/20 p-4 text-sm text-rose-200">{error}</div>;
  }
  if (!health) {
    return <div className="rounded-lg border border-border bg-card p-6 text-sm text-muted-foreground">Probing feed health, TimescaleDB/SQLite store &amp; Redis cache...</div>;
  }

  return (
    <div className="space-y-4">
      <div
        className={`rounded-lg border px-4 py-2.5 text-xs ${
          health.is_demo
            ? 'border-amber-500/40 bg-amber-500/10 text-amber-200'
            : 'border-emerald-500/40 bg-emerald-500/10 text-emerald-200'
        }`}
      >
        <strong>DATA PROVENANCE ({health.data_mode}):</strong> Active adapter is{' '}
        <span className="font-mono">{health.provider}</span>.{' '}
        {health.is_demo
          ? 'Synthetic / replay quotes are explicitly quarantined from live status claims.'
          : 'Authenticated live broker stream with event_time and known_at verification.'}
      </div>

      {/* Infrastructure Health Grid */}
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4 font-mono tabular-nums">
        <div className="rounded-lg border border-border bg-card p-3">
          <div className="text-[11px] uppercase text-muted-foreground">Stream Connection</div>
          <div className="mt-1 break-all text-sm font-semibold text-white">{health.connection_state}</div>
          <div className="text-[10px] text-muted-foreground">Reconnects: {health.reconnect_count}</div>
        </div>
        <div className="rounded-lg border border-border bg-card p-3">
          <div className="text-[11px] uppercase text-muted-foreground">Database &amp; Cache</div>
          <div className="mt-1 break-words text-sm font-semibold text-white uppercase">
            {health.database_backend} / {health.cache_backend}
          </div>
          <div className="text-[10px] text-muted-foreground">20 schema tables active</div>
        </div>
        <div className="rounded-lg border border-border bg-card p-3">
          <div className="text-[11px] uppercase text-muted-foreground">Model Inference</div>
          <div className="mt-1 break-all text-sm font-semibold text-emerald-300">{health.model_inference_status}</div>
          <div className="text-[10px] text-muted-foreground">Missing data: {health.missing_data_pct}%</div>
        </div>
        <div className="rounded-lg border border-border bg-card p-3">
          <div className="text-[11px] uppercase text-muted-foreground">Quality Counters</div>
          <div className="mt-1 text-xs text-foreground">
            Dupes: {health.duplicates_suppressed} · Out-of-order: {health.out_of_order_events}
          </div>
          <div className="text-[10px] text-muted-foreground">Stale quotes: {health.stale_quotes_detected}</div>
        </div>
      </div>

      {/* Timestamps & Limitations */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="rounded-lg border border-border bg-card p-4 space-y-2">
          <h2 className="text-sm font-semibold text-foreground">Timestamp Provenance &amp; Missing Feeds</h2>
          <div className="space-y-1 font-mono text-xs tabular-nums">
            <div className="flex justify-between border-b border-border py-1">
              <span className="text-muted-foreground">Last Exchange Event (IST)</span>
              <span className="text-foreground">{health.last_event_time_ist ?? 'NONE'}</span>
            </div>
            <div className="flex justify-between border-b border-border py-1">
              <span className="text-muted-foreground">Last Ingestion known_at (IST)</span>
              <span className="text-foreground">{health.last_known_at_ist ?? 'NONE'}</span>
            </div>
          </div>
          <div className="pt-2">
            <div className="text-[11px] font-semibold uppercase text-rose-300">Unavailable Feeds</div>
            <ul className="mt-1 list-disc pl-4 text-xs text-foreground/85 space-y-0.5">
              {health.unavailable_feeds.map((item) => (
                <li key={item}>{item}</li>
              ))}
            </ul>
          </div>
        </div>

        <div className="rounded-lg border border-border bg-card p-4 space-y-2">
          <h2 className="text-sm font-semibold text-foreground">Declared Operational Limitations</h2>
          {health.limitations.length === 0 ? (
            <div className="text-xs text-muted-foreground">No feed limitations reported beyond data-mode flag.</div>
          ) : (
            <ul className="list-disc pl-4 text-xs text-foreground/85 space-y-1">
              {health.limitations.map((lim) => (
                <li key={lim}>{lim}</li>
              ))}
            </ul>
          )}
        </div>
      </div>

      {/* Verified Data Source Terms Matrix */}
      {sources && (
        <div className="rounded-lg border border-border bg-card p-4">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="text-sm font-semibold text-foreground">Official Provider Terms &amp; Coverage Matrix</h2>
            <span className="text-[11px] font-mono text-muted-foreground">Verified: {sources.verified_date}</span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-border text-[10px] uppercase text-muted-foreground font-mono">
                <tr>
                  <th className="py-2 pr-3">Source</th>
                  <th className="py-2 pr-3">Terms &amp; Rate Caps</th>
                  <th className="py-2 pr-3">Available</th>
                  <th className="py-2">Unavailable / Gated</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border">
                {Object.entries(sources.sources).map(([key, src]) => (
                  <tr key={key} className="align-top">
                    <td className="py-2 pr-3 font-mono text-foreground">
                      <div>{key}</div>
                      <div className="text-[10px] text-muted-foreground break-all">{src.url}</div>
                    </td>
                    <td className="py-2 pr-3 text-foreground/85 max-w-xs">{src.terms}</td>
                    <td className="py-2 pr-3 font-mono text-[11px] text-emerald-300">
                      {src.available.join(', ')}
                    </td>
                    <td className="py-2 font-mono text-[11px] text-rose-300">
                      {src.unavailable.join(', ')}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
