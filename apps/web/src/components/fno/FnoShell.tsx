'use client';

import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { ReactNode, useEffect, useState } from 'react';
import { Bot, X } from 'lucide-react';
import { fetchFnoJson, FnoOverviewResponse, getFnoWsUrl } from '@/lib/fno-api';
import { ModelPredictionChat } from '@/components/fno/ModelPredictionChat';

const FNO_TABS = [
  { href: '/fno', label: 'Market Overview' },
  { href: '/fno/chain', label: 'Options Chain' },
  { href: '/fno/predictions', label: 'AI Predictions' },
  { href: '/fno/signals', label: 'Live Signals' },
  { href: '/fno/technicals', label: 'Technical Analysis' },
  { href: '/fno/volatility', label: 'Volatility & OI' },
  { href: '/fno/backtesting', label: 'Backtesting' },
  { href: '/fno/models', label: 'Model Performance' },
  { href: '/fno/data-health', label: 'Data Health' },
  { href: '/fno/chat', label: 'Prediction Bot' },
];

export function FnoShell({ children }: { children: ReactNode }) {
  const pathname = usePathname();
  const [wsState, setWsState] = useState<'CONNECTING' | 'CONNECTED' | 'HTTP_POLLING'>('CONNECTING');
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
          setWsState((prev) => (prev === 'CONNECTED' ? 'CONNECTED' : 'HTTP_POLLING'));
        })
        .catch(() => {
          // ignore silent poll errors; individual page banners surface API state
        });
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
          } catch {
            // ignore malformed frames
          }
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
    <div className="mx-auto max-w-7xl space-y-4">
      <div className="rounded-lg border border-slate-800 bg-slate-950/90 px-4 py-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h1 className="text-base font-semibold tracking-tight text-slate-100">
              NIFTY 50 Options &amp; F&amp;O Analytics Terminal
            </h1>
            <p className="text-xs text-slate-400">
              Research, probabilistic forecasting &amp; paper-simulation only — zero automatic order execution.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-xs font-mono">
            {liveBadge.spot !== undefined && liveBadge.spot > 0 && (
              <span className="rounded border border-slate-700 bg-slate-900 px-2 py-1 text-slate-200 tabular-nums">
                NIFTY {liveBadge.spot.toFixed(2)}
              </span>
            )}
            <span className="rounded border border-amber-500/30 bg-amber-500/10 px-2 py-1 text-amber-300">
              MODE: {liveBadge.mode || 'LIVE_SYNC'}
            </span>
            <span
              className={`rounded border px-2 py-1 ${
                wsState === 'CONNECTED'
                  ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
                  : wsState === 'HTTP_POLLING'
                    ? 'border-sky-500/30 bg-sky-500/10 text-sky-300'
                    : 'border-slate-700 bg-slate-900 text-slate-400'
              }`}
            >
              FEED: {wsState}
            </span>
          </div>
        </div>

        <nav className="mt-3 flex flex-wrap gap-1.5 border-t border-slate-800 pt-3">
          {FNO_TABS.map((tab) => {
            const active = pathname === tab.href;
            return (
              <Link
                key={tab.href}
                href={tab.href}
                className={`rounded-md px-2.5 py-1.5 text-xs font-medium transition-colors ${
                  active
                    ? 'bg-slate-800 text-white border border-slate-600'
                    : 'text-slate-400 hover:bg-slate-900 hover:text-slate-200 border border-transparent'
                }`}
              >
                {tab.label}
              </Link>
            );
          })}
        </nav>
      </div>

      {children}

      <footer className="rounded-lg border border-slate-800/80 bg-slate-950/60 px-4 py-2.5 text-[11px] text-slate-500">
        Risk Disclaimer: Outputs reflect calibrated statistical models and point-in-time historical archives. Past or simulated backtest results do not guarantee future returns. No real broker orders are placed by this platform.
      </footer>

      {pathname !== '/fno/chat' && (
        <div className="fixed bottom-5 right-5 z-40">
          {chatOpen ? (
            <div className="flex max-h-[calc(100vh-2.5rem)] w-[26rem] max-w-[calc(100vw-2.5rem)] flex-col shadow-2xl">
              <div className="mb-1 flex shrink-0 justify-end">
                <button
                  type="button"
                  onClick={() => setChatOpen(false)}
                  aria-label="Close prediction assistant"
                  className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-900 px-2 py-1 text-[11px] text-slate-300 hover:text-white"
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
              className="inline-flex items-center gap-2 rounded-full border border-sky-500/40 bg-slate-950 px-4 py-2.5 text-xs font-semibold text-sky-200 shadow-lg hover:bg-slate-900"
            >
              <Bot className="h-4 w-4 text-sky-400" />
              Prediction Bot
            </button>
          )}
        </div>
      )}
    </div>
  );
}
