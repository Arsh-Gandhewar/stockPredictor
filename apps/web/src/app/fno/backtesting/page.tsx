'use client';

import { useEffect, useState } from 'react';
import { fetchFnoJson } from '@/lib/fno-api';

interface SliceStat {
  trades: number;
  win_rate: number;
  net_pnl_inr: number;
  expectancy_inr: number;
}

interface BacktestResponse {
  data_mode: string;
  is_demo: boolean;
  warning: string;
  summary: {
    trades_count: number;
    win_rate: number;
    win_rate_ci_95: [number, number];
    avg_win_inr: number;
    avg_loss_inr: number;
    profit_factor: number;
    expectancy_inr: number;
    total_net_pnl_inr: number;
    max_drawdown_pct: number;
    avg_holding_minutes: number;
  };
  by_timeframe: Record<string, SliceStat>;
  by_regime: Record<string, SliceStat>;
  by_rule_period: Record<string, SliceStat>;
  by_expiry: Record<string, SliceStat>;
  trades: Array<{
    signal_id: string;
    instrument: string;
    horizon: string;
    regime: string;
    rule_period: string;
    entry_time: string;
    exit_time: string;
    entry_ask: number;
    exit_bid: number;
    charges_inr: number;
    slippage_inr: number;
    net_pnl_inr: number;
    exit_reason: string;
  }>;
}

function SliceTable({ title, data }: { title: string; data: Record<string, SliceStat> }) {
  const entries = Object.entries(data);
  return (
    <div className="rounded-lg border border-border bg-card p-4">
      <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-foreground/85">{title}</h3>
      {entries.length === 0 ? (
        <div className="text-xs text-muted-foreground">No trades recorded in slice.</div>
      ) : (
        <table className="w-full text-left font-mono text-xs tabular-nums">
          <thead className="border-b border-border text-[10px] uppercase text-muted-foreground">
            <tr>
              <th className="py-1.5 pr-2">Bucket</th>
              <th className="py-1.5 pr-2">N</th>
              <th className="py-1.5 pr-2">Win Rate</th>
              <th className="py-1.5 pr-2">Expectancy</th>
              <th className="py-1.5">Net P&amp;L</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-border">
            {entries.map(([key, row]) => (
              <tr key={key}>
                <td className="py-1.5 pr-2 text-foreground">{key}</td>
                <td className="py-1.5 pr-2">{row.trades}</td>
                <td className="py-1.5 pr-2">{(row.win_rate * 100).toFixed(1)}%</td>
                <td className="py-1.5 pr-2">Rs {row.expectancy_inr.toFixed(0)}</td>
                <td className={row.net_pnl_inr >= 0 ? 'text-emerald-400' : 'text-rose-400'}>
                  Rs {row.net_pnl_inr.toFixed(0)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}

export default function FnoBacktestingPage() {
  const [data, setData] = useState<BacktestResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    fetchFnoJson<BacktestResponse>('/api/backtesting/results')
      .then((res) => {
        if (active) setData(res);
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : 'Failed to load backtest results');
      });
    return () => {
      active = false;
    };
  }, []);

  if (error) {
    return <div className="rounded-lg border border-rose-500/40 bg-rose-950/20 p-4 text-sm text-rose-200">{error}</div>;
  }
  if (!data) {
    return <div className="rounded-lg border border-border bg-card p-6 text-sm text-muted-foreground">Loading historical replay &amp; execution-cost analysis...</div>;
  }

  const s = data.summary;

  return (
    <div className="space-y-4">
      <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 px-4 py-2 text-xs text-amber-200">
        <strong>STATISTICAL DISCLOSURE ({data.data_mode}):</strong> {data.warning} Ask-side entries, Bid-side exits, dated NSE/SEBI charges (STT, SEBI, stamp, GST, exchange), and conservative SL-first tie-breaking enforced.
      </div>

      {/* Summary KPIs */}
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4 lg:grid-cols-5 font-mono tabular-nums">
        <div className="rounded-lg border border-border bg-card p-3">
          <div className="text-[11px] uppercase text-muted-foreground">Total Net P&amp;L</div>
          <div className={`mt-1 text-lg font-semibold ${s.total_net_pnl_inr >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
            Rs {s.total_net_pnl_inr.toLocaleString('en-IN')}
          </div>
          <div className="text-[10px] text-muted-foreground">N = {s.trades_count} trades</div>
        </div>
        <div className="rounded-lg border border-border bg-card p-3">
          <div className="text-[11px] uppercase text-muted-foreground">Win Rate (95% Wilson CI)</div>
          <div className="mt-1 text-lg font-semibold text-white">{(s.win_rate * 100).toFixed(1)}%</div>
          <div className="text-[10px] text-muted-foreground">
            CI: [{(s.win_rate_ci_95[0] * 100).toFixed(1)}%, {(s.win_rate_ci_95[1] * 100).toFixed(1)}%]
          </div>
        </div>
        <div className="rounded-lg border border-border bg-card p-3">
          <div className="text-[11px] uppercase text-muted-foreground">Profit Factor &amp; Expectancy</div>
          <div className="mt-1 text-lg font-semibold text-white">{s.profit_factor.toFixed(2)}</div>
          <div className="text-[10px] text-muted-foreground">Expectancy Rs {s.expectancy_inr.toFixed(0)} / trade</div>
        </div>
        <div className="rounded-lg border border-border bg-card p-3">
          <div className="text-[11px] uppercase text-muted-foreground">Avg Win / Avg Loss</div>
          <div className="mt-1 text-sm font-semibold text-emerald-400">+Rs {s.avg_win_inr.toFixed(0)}</div>
          <div className="text-xs font-semibold text-rose-400">Rs {s.avg_loss_inr.toFixed(0)}</div>
        </div>
        <div className="rounded-lg border border-border bg-card p-3">
          <div className="text-[11px] uppercase text-muted-foreground">Max Drawdown / Hold</div>
          <div className="mt-1 text-lg font-semibold text-white">{s.max_drawdown_pct.toFixed(2)}%</div>
          <div className="text-[10px] text-muted-foreground">Avg hold {s.avg_holding_minutes.toFixed(0)} min</div>
        </div>
      </div>

      {/* Dimensional Slices */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <SliceTable title="By Forecast Horizon" data={data.by_timeframe} />
        <SliceTable title="By Market Regime" data={data.by_regime} />
        <SliceTable title="By NSE/SEBI Dated Rule Period" data={data.by_rule_period} />
        <SliceTable title="By Contract Expiry" data={data.by_expiry} />
      </div>

      {/* Trade Replay Ledger */}
      <div className="rounded-lg border border-border bg-card p-4">
        <h2 className="mb-3 text-sm font-semibold text-foreground">Historical Replay Execution Ledger</h2>
        <div className="overflow-x-auto">
          <table className="w-full text-left font-mono text-xs tabular-nums">
            <thead className="border-b border-border text-[10px] uppercase text-muted-foreground">
              <tr>
                <th className="py-2 pr-3">Signal ID</th>
                <th className="py-2 pr-3">Instrument</th>
                <th className="py-2 pr-3">Horizon</th>
                <th className="py-2 pr-3">Rule Period</th>
                <th className="py-2 pr-3">Entry (Ask)</th>
                <th className="py-2 pr-3">Exit (Bid)</th>
                <th className="py-2 pr-3">Charges</th>
                <th className="py-2 pr-3">Slippage</th>
                <th className="py-2 pr-3">Net P&amp;L</th>
                <th className="py-2">Exit Reason</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border">
              {data.trades.map((t) => (
                <tr key={t.signal_id} className="hover:bg-muted/30">
                  <td className="py-2 pr-3 text-foreground/85">{t.signal_id}</td>
                  <td className="py-2 pr-3 text-foreground">{t.instrument}</td>
                  <td className="py-2 pr-3">{t.horizon}</td>
                  <td className="py-2 pr-3 text-[11px] text-muted-foreground">{t.rule_period}</td>
                  <td className="py-2 pr-3">{t.entry_ask.toFixed(2)}</td>
                  <td className="py-2 pr-3">{t.exit_bid.toFixed(2)}</td>
                  <td className="py-2 pr-3 text-foreground/85">Rs {t.charges_inr.toFixed(2)}</td>
                  <td className="py-2 pr-3 text-foreground/85">Rs {t.slippage_inr.toFixed(2)}</td>
                  <td className={`py-2 pr-3 font-semibold ${t.net_pnl_inr >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                    Rs {t.net_pnl_inr.toFixed(2)}
                  </td>
                  <td className="py-2 text-[11px] text-foreground/85">{t.exit_reason}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
