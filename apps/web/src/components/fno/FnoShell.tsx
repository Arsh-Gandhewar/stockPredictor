'use client';

import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { ReactNode, useEffect, useState } from 'react';
import { MessageSquare, X } from 'lucide-react';
import { fetchFnoJson, FnoOverviewResponse, getFnoWsUrl } from '@/lib/fno-api';
import { ModelPredictionChat } from '@/components/fno/ModelPredictionChat';

const TRADE_VIEW_UI_ENABLED = process.env.NEXT_PUBLIC_TRADE_VIEW_ENABLED === 'true';

const FNO_TABS = [
  { href: '/fno', label: 'Overview' },
  { href: '/fno/chain', label: 'Option Chain' },
  { href: '/fno/predictions', label: 'Predictions' },
  { href: '/fno/signals', label: 'Signals' },
  { href: '/fno/technicals', label: 'Technicals' },
  { href: '/fno/volatility', label: 'Volatility' },
  { href: '/fno/backtesting', label: 'Backtest' },
  { href: '/fno/models', label: 'Models' },
  { href: '/fno/data-health', label: 'Data Health' },
  { href: '/fno/chat', label: 'AI Chat' },
  ...(TRADE_VIEW_UI_ENABLED ? [{ href: '/fno/paper-view', label: 'Paper View' }] : []),
];

export function FnoShell({ children }: { children: ReactNode }) {
  const pathname = usePathname();
  const [wsState, setWsState] = useState<'CONNECTING' | 'CONNECTED' | 'LIVE_HTTP'>('CONNECTING');
  const [liveBadge, setLiveBadge] = useState<{ mode?: string; spot?: number; time?: string }>({});
  const [chatOpen, setChatOpen] = useState(false);

  useEffect(() => {
    let active = true;
    let ws: WebSocket | null = null;
    const wsUrl = getFnoWsUrl();

    const syncViaHttp = () => {
      fetchFnoJson<FnoOverviewResponse>('/api/market/overview')
        .then((res) => {
          if (!active) return;
          setLiveBadge({
            mode: res.data_mode,
            spot: res.nifty?.spot,
            time: res.as_of_ist,
          });
          setWsState((prev) => (prev === 'CONNECTED' ? 'CONNECTED' : 'LIVE_HTTP'));
        })
        .catch(() => {});
    };

    if (wsUrl) {
      try {
        ws = new WebSocket(wsUrl);
        ws.onopen = () => {
          if (active) setWsState('CONNECTED');
        };
        ws.onmessage = (evt) => {
          if (!active) return;
          try {
            const msg = JSON.parse(evt.data);
            setLiveBadge({
              mode: msg.data_mode,
              spot: msg.nifty?.spot,
              time: msg.timestamp_ist,
            });
          } catch {}
        };
        ws.onerror = () => {
          if (active) syncViaHttp();
        };
        ws.onclose = () => {
          if (active) syncViaHttp();
        };
      } catch {
        syncViaHttp();
      }
    } else {
      syncViaHttp();
    }

    const pollTimer = setInterval(syncViaHttp, 15000);
    return () => {
      active = false;
      clearInterval(pollTimer);
      ws?.close();
    };
  }, []);

  return (
    <div className="mx-auto max-w-7xl space-y-5">
      <div className="border-b border-border pb-0">
        <div className="flex flex-wrap items-center justify-between gap-3 pb-3">
          <div className="flex items-baseline gap-3">
            <h1 className="text-base font-semibold tracking-tight text-foreground">
              NIFTY 50 Derivatives
            </h1>
            {liveBadge.spot !== undefined && liveBadge.spot > 0 && (
              <span className="font-mono text-sm font-semibold text-foreground tabular-nums">
                {liveBadge.spot.toLocaleString('en-IN', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
              </span>
            )}
          </div>
          <div className="flex items-center gap-2 text-[11px] font-mono">
            {liveBadge.mode === 'DEMO' && (
              <span className="rounded bg-amber-500/15 px-2 py-0.5 text-amber-300">
                DEMO DATA
              </span>
            )}
            <span className="text-muted-foreground">
              {wsState === 'CONNECTED' ? 'WebSocket Live' : wsState === 'LIVE_HTTP' ? 'Live Feed' : 'Connecting'}
            </span>
          </div>
        </div>

        <nav className="-mb-px flex items-center gap-5 overflow-x-auto">
          {FNO_TABS.map((tab) => {
            const active = pathname === tab.href;
            return (
              <Link
                key={tab.href}
                href={tab.href}
                className={`whitespace-nowrap border-b-2 pb-2.5 text-xs font-medium transition-colors ${
                  active
                    ? 'border-primary text-foreground'
                    : 'border-transparent text-muted-foreground hover:text-foreground'
                }`}
              >
                {tab.label}
              </Link>
            );
          })}
        </nav>
      </div>

      {children}

      <p className="pt-2 text-[11px] text-muted-foreground/80">
        Statistical research &amp; paper-simulation terminal only — no real broker orders executed.
      </p>

      {pathname !== '/fno/chat' && (
        <div className="fixed bottom-5 right-5 z-40">
          {chatOpen ? (
            <div className="flex max-h-[calc(100vh-2.5rem)] w-[26rem] max-w-[calc(100vw-2.5rem)] flex-col shadow-2xl">
              <div className="mb-1.5 flex shrink-0 justify-end">
                <button
                  type="button"
                  onClick={() => setChatOpen(false)}
                  aria-label="Close AI assistant"
                  className="inline-flex items-center gap-1 rounded-md border border-border bg-card px-2.5 py-1 text-[11px] text-muted-foreground hover:text-foreground"
                >
                  <X className="h-3.5 w-3.5" /> Close
                </button>
              </div>
              <div className="min-h-0 flex-1 overflow-hidden">
                <ModelPredictionChat compact />
              </div>
            </div>
          ) : (
            <button
              type="button"
              onClick={() => setChatOpen(true)}
              className="inline-flex items-center gap-2 rounded-lg border border-border bg-card px-3.5 py-2 text-xs font-medium text-foreground shadow-lg hover:bg-accent transition-colors"
            >
              <MessageSquare className="h-3.5 w-3.5 text-primary" />
              Ask AI Assistant
            </button>
          )}
        </div>
      )}
    </div>
  );
}
