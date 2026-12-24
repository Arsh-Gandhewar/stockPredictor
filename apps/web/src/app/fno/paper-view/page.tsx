'use client';

import { useEffect, useState } from 'react';
import { fetchFnoJson } from '@/lib/fno-api';

interface TradeViewCard {
  view_id: string;
  horizon: string;
  as_of_ist: string;
  spot: number;
  reliability_label: string;
  lean: 'CE' | 'PE' | 'NONE';
  upside_level: number | null;
  touch_up_prob: number | null;
  downside_level: number | null;
  touch_down_prob: number | null;
  chain_status: string;
  strike: number | null;
  premium: number | null;
  breakeven: number | null;
  max_loss_inr: number | null;
  exit_level: number | null;
  exit_time_ist: string;
  slippage_label: string;
  measured_hit_rate: number | null;
  sample_size: number;
  order_execution: string;
}

interface TradeViewHistorySummary {
  sample_size: number;
  measured_hit_rate: number | null;
  random_ce_pe_hit_rate: number | null;
  mean_option_net_pnl_inr: number | null;
  no_trade_pnl_inr: number;
  mean_random_ce_pe_pnl_inr: number | null;
}

const ENABLED = process.env.NEXT_PUBLIC_TRADE_VIEW_ENABLED === 'true';

export default function PaperTradeViewPage() {
  const [horizon, setHorizon] = useState<'15m' | '30m' | '60m' | '1d'>('15m');
  const [card, setCard] = useState<TradeViewCard | null>(null);
  const [summary, setSummary] = useState<TradeViewHistorySummary | null>(null);
  const [reworded, setReworded] = useState<{ mode: string; text: string } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!ENABLED) return;
    let active = true;
    setLoading(true);
    setError(null);
    setReworded(null);
    Promise.all([
      fetchFnoJson<TradeViewCard>(`/api/trade-view?horizon=${horizon}`),
      fetchFnoJson<{ summary: TradeViewHistorySummary }>(`/api/trade-view/history?horizon=${horizon}`),
    ])
      .then(([c, h]) => {
        if (!active) return;
        setCard(c);
        setSummary(h.summary);
      })
      .catch((err) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : 'Unable to load paper-trade view.');
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [horizon]);

  if (!ENABLED) {
    return (
      <div className="rounded-lg border border-border bg-card p-6 text-xs text-muted-foreground">
        Paper-trade view is local-only and disabled by default (`TRADE_VIEW_ENABLED=false`).
      </div>
    );
  }

  const handleReword = async () => {
    try {
      const res = await fetchFnoJson<{ mode: string; text: string }>('/api/trade-view/reword', {
        method: 'POST',
        body: JSON.stringify({ horizon }),
      });
      setReworded({ mode: res.mode, text: res.text });
    } catch {
      setReworded(null);
    }
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <span className="rounded border border-amber-500/40 bg-amber-500/15 px-2.5 py-1 text-xs font-semibold text-amber-300">
            {card?.reliability_label ?? 'UNPROVEN - paper trade'}
          </span>
          <span className="text-[11px] font-mono text-muted-foreground">Paper view only — zero order execution</span>
        </div>
        <div className="flex items-center gap-2">
          <select
            aria-label="Paper view horizon"
            value={horizon}
            onChange={(e) => setHorizon(e.target.value as '15m' | '30m' | '60m' | '1d')}
            className="rounded-md border border-border bg-background px-2.5 py-1.5 text-xs text-foreground"
          >
            <option value="15m">15m</option>
            <option value="30m">30m</option>
            <option value="60m">60m</option>
            <option value="1d">1d</option>
          </select>
          <button
            type="button"
            onClick={() => void handleReword()}
            className="rounded-md border border-border bg-card px-3 py-1.5 text-xs text-foreground hover:bg-muted"
          >
            Reword with local AI
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-lg border border-destructive/40 bg-destructive/10 p-4 text-xs text-destructive">
          {error}
        </div>
      )}

      {loading && <div className="text-xs text-muted-foreground">Loading paper-trade view...</div>}

      {card && !loading && (
        <div className="grid gap-4 md:grid-cols-2">
          <div className="space-y-3 rounded-lg border border-border bg-card p-4 text-xs">
            <div className="flex items-baseline justify-between">
              <span className="text-muted-foreground">Lean ({card.horizon.toUpperCase()})</span>
              <span className="font-mono text-lg font-semibold text-foreground">{card.lean}</span>
            </div>
            <div className="grid grid-cols-2 gap-3 border-t border-border pt-3">
              <div>
                <div className="text-muted-foreground">Upside level</div>
                <div className="font-mono font-semibold text-foreground">
                  {card.upside_level !== null ? card.upside_level.toFixed(2) : '—'}
                </div>
                <div className="text-[11px] text-muted-foreground">
                  Touch: {card.touch_up_prob !== null ? `${(card.touch_up_prob * 100).toFixed(1)}%` : 'n/a'}
                </div>
              </div>
              <div>
                <div className="text-muted-foreground">Downside level</div>
                <div className="font-mono font-semibold text-foreground">
                  {card.downside_level !== null ? card.downside_level.toFixed(2) : '—'}
                </div>
                <div className="text-[11px] text-muted-foreground">
                  Touch: {card.touch_down_prob !== null ? `${(card.touch_down_prob * 100).toFixed(1)}%` : 'n/a'}
                </div>
              </div>
            </div>
            <div className="border-t border-border pt-3 text-[11px] text-muted-foreground">
              Measured hit rate:{' '}
              <span className="font-mono text-foreground">
                {card.measured_hit_rate !== null ? `${(card.measured_hit_rate * 100).toFixed(1)}%` : 'n/a'} (n=
                {card.sample_size})
              </span>
            </div>
          </div>

          <div className="space-y-2 rounded-lg border border-border bg-card p-4 text-xs">
            <div className="font-semibold text-foreground">Option Reference (Fresh Live Chain Only)</div>
            {card.strike !== null && card.premium !== null ? (
              <div className="grid grid-cols-2 gap-2 font-mono">
                <span className="text-muted-foreground">Strike:</span>
                <span>{card.strike} {card.lean}</span>
                <span className="text-muted-foreground">Ask premium:</span>
                <span>₹{card.premium.toFixed(2)}</span>
                <span className="text-muted-foreground">Breakeven (incl. costs):</span>
                <span>{card.breakeven !== null ? card.breakeven.toFixed(2) : '—'}</span>
                <span className="text-muted-foreground">Max loss:</span>
                <span>{card.max_loss_inr !== null ? `₹${card.max_loss_inr.toLocaleString('en-IN')}` : '—'}</span>
                <span className="text-muted-foreground">Exit level / time:</span>
                <span>{card.exit_level ?? '—'} @ {card.exit_time_ist}</span>
              </div>
            ) : (
              <div className="rounded border border-border bg-background p-3 text-muted-foreground">
                No strike or premium shown ({card.chain_status}). Fresh live option quotes are required.
              </div>
            )}
            <div className="pt-2 text-[11px] text-muted-foreground">
              Slippage basis: {card.slippage_label}
            </div>
          </div>
        </div>
      )}

      {summary && (
        <div className="rounded-lg border border-border bg-card p-4 text-xs text-muted-foreground">
          Resolved paper views: <span className="font-mono text-foreground">{summary.sample_size}</span> | Model net P&amp;L:{' '}
          <span className="font-mono text-foreground">
            {summary.mean_option_net_pnl_inr !== null ? `₹${summary.mean_option_net_pnl_inr.toFixed(2)}` : 'n/a'}
          </span>{' '}
          vs No Trade: <span className="font-mono text-foreground">₹0.00</span> | Random CE/PE hit rate:{' '}
          <span className="font-mono text-foreground">
            {summary.random_ce_pe_hit_rate !== null ? `${(summary.random_ce_pe_hit_rate * 100).toFixed(1)}%` : 'n/a'}
          </span>
        </div>
      )}

      {reworded && (
        <div className="rounded-lg border border-border bg-background p-4 text-xs whitespace-pre-line">
          <div className="mb-1 text-[10px] font-mono text-muted-foreground">{reworded.mode}</div>
          {reworded.text}
        </div>
      )}
    </div>
  );
}
