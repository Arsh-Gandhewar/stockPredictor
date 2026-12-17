'use client';

import { useEffect, useState } from 'react';
import { fetchFnoJson } from '@/lib/fno-api';

interface SignalItem {
  signal_id: string;
  horizon: string;
  action: 'BUY_CE' | 'BUY_PE' | 'NO_TRADE';
  underlying_price: number;
  instrument: string | null;
  strike: number | null;
  expiry_date: string | null;
  entry_low: number | null;
  entry_high: number | null;
  stop_loss: number | null;
  target_1: number | null;
  target_2: number | null;
  holding_period_label: string;
  prob_target_before_sl: number | null;
  expected_net_return: number;
  estimated_costs_inr: number;
  regime: string;
  confidence: number;
  reasons: string[];
  invalidation_conditions: string[];
  is_demo: boolean;
}

export default function FnoLiveSignalsPage() {
  const [signals, setSignals] = useState<SignalItem[]>([]);
  const [mlConnected, setMlConnected] = useState<boolean>(true);
  const [actionFilter, setActionFilter] = useState<string>('ALL');
  const [paperMsg, setPaperMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [killSwitch, setKillSwitch] = useState<boolean>(false);

  const loadAll = async () => {
    const res = await fetchFnoJson<{ signals: SignalItem[]; ml_service_connected?: boolean }>('/api/signals');
    setSignals(res.signals);
    setMlConnected(res.ml_service_connected !== false);
    const port = await fetchFnoJson<{ kill_switch_active: boolean }>('/api/paper/portfolio');
    setKillSwitch(port.kill_switch_active);
    setError(null);
  };

  useEffect(() => {
    loadAll().catch((err) => setError(err instanceof Error ? err.message : 'Failed to load signal engine'));
  }, []);

  const handlePaperSimulate = async (sig: SignalItem) => {
    if (!sig.instrument || sig.entry_high === null || sig.stop_loss === null || sig.target_1 === null) return;
    try {
      const res = await fetchFnoJson<{ status: string; trade_id: string; lots: number }>(
        '/api/paper/trades',
        {
          method: 'POST',
          body: JSON.stringify({
            instrument: sig.instrument,
            instrument_kind: 'OPTIDX',
            entry_price: sig.entry_high,
            stop_loss: sig.stop_loss,
            target_1: sig.target_1,
            delta: 0.5,
            underlying_price: sig.underlying_price,
            signal_id: sig.signal_id,
          }),
        }
      );
      setPaperMsg(`Paper trade logged (${res.trade_id}, ${res.lots} lot) — no real order placed.`);
    } catch (err) {
      setPaperMsg(err instanceof Error ? err.message : 'Paper trade blocked by risk engine');
    }
  };

  const toggleKillSwitch = async () => {
    const res = await fetchFnoJson<{ kill_switch_active: boolean }>('/api/paper/kill-switch', {
      method: 'POST',
      body: JSON.stringify({ active: !killSwitch, reason: 'Operator toggled via Signal Console' }),
    });
    setKillSwitch(res.kill_switch_active);
  };

  const filtered = signals.filter((s) => (actionFilter === 'ALL' ? true : s.action === actionFilter));

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-border bg-card p-3.5 text-xs">
        <div className="flex gap-1.5">
          {(['ALL', 'BUY_CE', 'BUY_PE', 'NO_TRADE'] as const).map((a) => (
            <button
              key={a}
              onClick={() => setActionFilter(a)}
              className={`rounded px-2.5 py-1 font-mono ${
                actionFilter === a ? 'bg-slate-700 text-white' : 'bg-secondary text-muted-foreground'
              }`}
            >
              {a}
            </button>
          ))}
        </div>

        <button
          onClick={toggleKillSwitch}
          className={`rounded border px-3 py-1 font-mono text-xs ${
            killSwitch
              ? 'border-rose-500 bg-rose-950/60 text-rose-200'
              : 'border-border bg-secondary text-foreground/85'
          }`}
        >
          Paper Kill Switch: {killSwitch ? 'ACTIVE (BLOCKED)' : 'ARMED'}
        </button>
      </div>

      {error && (
        <div className="rounded border border-rose-500/40 bg-rose-950/20 px-3 py-2 text-xs text-rose-200">
          {error}
        </div>
      )}

      {!mlConnected && (
        <div className="rounded border border-amber-500/40 bg-amber-950/20 px-3 py-2 text-xs text-amber-200">
          Fail-Closed Guardrail Active: Python ML Forecasting Engine (`services/nifty-fno`) is not connected via `FNO_API_URL`. All 9 horizons default safely to `NO_TRADE` with zero fabricated signals.
        </div>
      )}

      {paperMsg && (
        <div className="rounded border border-border bg-secondary px-3 py-2 text-xs font-mono text-foreground">
          {paperMsg}
        </div>
      )}

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {filtered.map((sig) => (
          <div key={sig.signal_id} className="rounded-lg border border-border bg-card p-4 space-y-3">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <span
                  className={`rounded px-2 py-0.5 text-xs font-mono font-semibold ${
                    sig.action === 'BUY_CE'
                      ? 'bg-emerald-950 text-emerald-300 border border-emerald-800'
                      : sig.action === 'BUY_PE'
                        ? 'bg-rose-950 text-rose-300 border border-rose-800'
                        : 'bg-secondary text-foreground/85 border border-border'
                  }`}
                >
                  {sig.action}
                </span>
                <span className="text-sm font-semibold text-white">{sig.horizon.toUpperCase()}</span>
                {sig.instrument && <span className="text-xs font-mono text-foreground/85">{sig.instrument}</span>}
              </div>
              <span className="text-xs font-mono text-muted-foreground">Conf {(sig.confidence * 100).toFixed(1)}%</span>
            </div>

            {sig.action !== 'NO_TRADE' && (
              <div className="grid grid-cols-4 gap-2 rounded border border-border bg-muted/30 p-2.5 text-xs font-mono tabular-nums">
                <div>
                  <div className="text-[10px] text-muted-foreground">ENTRY</div>
                  <div className="text-white">{sig.entry_low}–{sig.entry_high}</div>
                </div>
                <div>
                  <div className="text-[10px] text-rose-400">STOP LOSS</div>
                  <div className="text-rose-300">{sig.stop_loss}</div>
                </div>
                <div>
                  <div className="text-[10px] text-emerald-400">TARGET 1 / 2</div>
                  <div className="text-emerald-300">{sig.target_1} / {sig.target_2}</div>
                </div>
                <div>
                  <div className="text-[10px] text-muted-foreground">P(T1 &lt; SL)</div>
                  <div className="text-white">{sig.prob_target_before_sl !== null ? `${(sig.prob_target_before_sl * 100).toFixed(1)}%` : 'N/A'}</div>
                </div>
              </div>
            )}

            <div className="space-y-1 text-xs text-foreground/85">
              <div className="font-medium text-muted-foreground">Decision Rationale:</div>
              <ul className="list-disc space-y-0.5 pl-4">
                {sig.reasons.map((r, i) => (
                  <li key={i}>{r}</li>
                ))}
              </ul>
              <div className="pt-1 font-medium text-muted-foreground">Invalidation Criteria:</div>
              <ul className="list-disc space-y-0.5 pl-4 text-muted-foreground">
                {sig.invalidation_conditions.map((inv, i) => (
                  <li key={i}>{inv}</li>
                ))}
              </ul>
            </div>

            {sig.action !== 'NO_TRADE' && (
              <button
                onClick={() => handlePaperSimulate(sig)}
                className="rounded border border-border bg-secondary px-3 py-1.5 text-xs font-mono text-foreground hover:bg-slate-800"
              >
                Log Paper Trade Simulation ({sig.holding_period_label})
              </button>
            )}
          </div>
        ))}
      </div>
    </div>
  );
}
