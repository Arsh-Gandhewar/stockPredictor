'use client';

import { useEffect, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { fetchFnoJson } from '@/lib/fno-api';

interface OiRow {
  strike: number;
  ce_oi: number;
  pe_oi: number;
  ce_doi: number | null;
  pe_doi: number | null;
}

interface VolatilityPayload {
  as_of_ist: string;
  data_mode: string;
  is_demo: boolean;
  india_vix: number | null;
  atm_iv: number | null;
  iv_skew_otm: number | null;
  pcr_oi: number | null;
  atm_straddle: number | null;
  realized_vol: {
    close_to_close: number | null;
    parkinson: number | null;
    garman_klass: number | null;
    yang_zhang: number | null;
  };
  forecasts: {
    garch_annual_vol: number | null;
    egarch_annual_vol: number | null;
    har_rv_annual_vol: number | null;
    quantile_range_p10: number | null;
    quantile_range_p50: number | null;
    quantile_range_p90: number | null;
    blended_annual_vol: number | null;
    vol_regime_signal: string;
    tail_move_probability: number | null;
  };
  oi_distribution: OiRow[];
}

interface GreeksScenarioPayload {
  as_of_ist: string;
  strike: number;
  option_type: 'CE' | 'PE';
  expiry_date: string;
  dte_days: number;
  iv: number;
  greeks: {
    model: string;
    option_type: 'CE' | 'PE';
    theoretical_price: number;
    delta: number;
    gamma: number;
    theta_daily: number;
    vega_1pct: number;
    rho_1pct: number;
    moneyness_label: string;
  };
  benchmark_vs_market: {
    market_mid: number | null;
    theoretical_price: number | null;
    theoretical_minus_market: number | null;
    bid_ask_spread: number | null;
    rel_mispricing_pct: number | null;
  };
  scenarios: Array<{
    spot_shift_pct: number;
    iv_shift_abs: number;
    hours_elapsed: number;
    projected_underlying: number;
    projected_iv: number;
    projected_price: number;
    pnl_per_unit: number;
    pnl_pct: number;
  }>;
}

function fmtPct(v: number | null | undefined, digits = 2): string {
  if (v === null || v === undefined || Number.isNaN(v)) return 'UNAVAILABLE';
  return `${(v * 100).toFixed(digits)}%`;
}

function fmtNum(v: number | null | undefined, digits = 2): string {
  if (v === null || v === undefined || Number.isNaN(v)) return 'UNAVAILABLE';
  return v.toFixed(digits);
}

export default function FnoVolatilityPage() {
  const [vol, setVol] = useState<VolatilityPayload | null>(null);
  const [greeks, setGreeks] = useState<GreeksScenarioPayload | null>(null);
  const [optType, setOptType] = useState<'CE' | 'PE'>('CE');
  const [selectedStrike, setSelectedStrike] = useState<number | ''>('');
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    fetchFnoJson<VolatilityPayload>('/api/options/volatility')
      .then((res) => {
        if (!active) return;
        setVol(res);
        if (res.oi_distribution.length > 0 && selectedStrike === '') {
          const mid = res.oi_distribution[Math.floor(res.oi_distribution.length / 2)];
          if (mid) setSelectedStrike(mid.strike);
        }
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : 'Failed to load volatility analytics');
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    let active = true;
    const qs = new URLSearchParams({ option_type: optType });
    if (selectedStrike !== '') qs.set('strike', String(selectedStrike));
    fetchFnoJson<GreeksScenarioPayload>(`/api/options/greeks?${qs.toString()}`)
      .then((res) => {
        if (active) setGreeks(res);
      })
      .catch(() => {
        // Ignore transient strike lookup error while keeping primary vol panel intact
      });
    return () => {
      active = false;
    };
  }, [optType, selectedStrike]);

  if (error) {
    return (
      <div className="rounded-lg border border-rose-500/40 bg-rose-950/20 p-4 text-sm text-rose-200">
        {error}
      </div>
    );
  }

  if (!vol) {
    return (
      <div className="rounded-lg border border-border bg-card p-6 text-sm text-muted-foreground">
        Loading volatility surface, OI distribution &amp; Black-76 scenario matrix...
      </div>
    );
  }

  const strikes = vol.oi_distribution.map((r) => r.strike);

  return (
    <div className="space-y-4">
      {vol.is_demo && (
        <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 px-4 py-2 text-xs text-amber-200">
          DEMO MODE ({vol.data_mode}): Option-chain IV, OI distribution &amp; volatility forecasts reflect deterministic replay/synthetic snapshots for research validation.
        </div>
      )}

      {/* KPI Strip */}
      <div className="grid grid-cols-2 gap-3 md:grid-cols-3 lg:grid-cols-6 font-mono tabular-nums">
        <div className="rounded-lg border border-border bg-card p-3">
          <div className="text-[11px] uppercase text-muted-foreground">India VIX</div>
          <div className="mt-1 text-lg font-semibold text-white">{fmtNum(vol.india_vix, 2)}</div>
        </div>
        <div className="rounded-lg border border-border bg-card p-3">
          <div className="text-[11px] uppercase text-muted-foreground">ATM Implied Vol</div>
          <div className="mt-1 text-lg font-semibold text-white">{fmtPct(vol.atm_iv, 2)}</div>
        </div>
        <div className="rounded-lg border border-border bg-card p-3">
          <div className="text-[11px] uppercase text-muted-foreground">OTM IV Skew</div>
          <div className="mt-1 text-lg font-semibold text-foreground">{fmtPct(vol.iv_skew_otm, 2)}</div>
        </div>
        <div className="rounded-lg border border-border bg-card p-3">
          <div className="text-[11px] uppercase text-muted-foreground">PCR (OI)</div>
          <div className="mt-1 text-lg font-semibold text-white">{fmtNum(vol.pcr_oi, 3)}</div>
        </div>
        <div className="rounded-lg border border-border bg-card p-3">
          <div className="text-[11px] uppercase text-muted-foreground">ATM Straddle</div>
          <div className="mt-1 text-lg font-semibold text-white">
            {vol.atm_straddle !== null ? `Rs ${vol.atm_straddle.toFixed(2)}` : 'UNAVAILABLE'}
          </div>
        </div>
        <div className="rounded-lg border border-border bg-card p-3">
          <div className="text-[11px] uppercase text-muted-foreground">Vol Regime</div>
          <div className="mt-1 break-all text-xs font-semibold text-cyan-300">{vol.forecasts.vol_regime_signal}</div>
          <div className="text-[10px] text-muted-foreground">
            Tail prob: {fmtPct(vol.forecasts.tail_move_probability, 1)}
          </div>
        </div>
      </div>

      {/* OI Distribution Chart + Volatility Model Comparison */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <div className="rounded-lg border border-border bg-card p-4 lg:col-span-2">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="text-sm font-semibold text-foreground">Strike-Wise Call vs Put Open Interest</h2>
            <span className="text-[11px] font-mono text-muted-foreground">As of {vol.as_of_ist}</span>
          </div>
          <div className="h-72 w-full">
            {vol.oi_distribution.length === 0 ? (
              <div className="flex h-full items-center justify-center rounded border border-border bg-muted/30 p-6 text-center text-xs text-muted-foreground">
                Option-chain strike OI unavailable without active F&amp;O broker key (`GROWW_API_KEY`) or connected Python engine (`FNO_API_URL`). Range-based Realized Volatility &amp; Black-76 Scenario Stress Matrices below reflect live spot &amp; India VIX.
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={vol.oi_distribution} margin={{ top: 8, right: 12, left: 4, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="strike" stroke="#94a3b8" fontSize={11} />
                  <YAxis stroke="#94a3b8" fontSize={11} />
                  <Tooltip
                    contentStyle={{ backgroundColor: '#020617', borderColor: '#334155', fontSize: 12 }}
                    labelStyle={{ color: '#e2e8f0' }}
                  />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Bar dataKey="ce_oi" name="Call (CE) OI" fill="#ef4444" radius={[2, 2, 0, 0]} />
                  <Bar dataKey="pe_oi" name="Put (PE) OI" fill="#10b981" radius={[2, 2, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            )}
          </div>
        </div>

        <div className="rounded-lg border border-border bg-card p-4 space-y-3 font-mono text-xs tabular-nums">
          <h2 className="font-sans text-sm font-semibold text-foreground">
            Realized vs Forecasted Volatility
          </h2>
          <div className="space-y-1.5 border-b border-border pb-3">
            <div className="text-[11px] uppercase text-muted-foreground">Range-Based Realized (Annualized)</div>
            <div className="flex justify-between">
              <span className="text-muted-foreground">Close-to-Close</span>
              <span className="text-foreground">{fmtPct(vol.realized_vol.close_to_close)}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-muted-foreground">Parkinson</span>
              <span className="text-foreground">{fmtPct(vol.realized_vol.parkinson)}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-muted-foreground">Garman-Klass</span>
              <span className="text-foreground">{fmtPct(vol.realized_vol.garman_klass)}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-muted-foreground">Yang-Zhang</span>
              <span className="text-foreground">{fmtPct(vol.realized_vol.yang_zhang)}</span>
            </div>
          </div>

          <div className="space-y-1.5">
            <div className="text-[11px] uppercase text-muted-foreground">Model C Forecasts</div>
            <div className="flex justify-between">
              <span className="text-muted-foreground">GARCH(1,1)</span>
              <span className="text-foreground">{fmtPct(vol.forecasts.garch_annual_vol)}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-muted-foreground">EGARCH(1,1)</span>
              <span className="text-foreground">{fmtPct(vol.forecasts.egarch_annual_vol)}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-muted-foreground">HAR-RV (OLS)</span>
              <span className="text-foreground">{fmtPct(vol.forecasts.har_rv_annual_vol)}</span>
            </div>
            <div className="flex justify-between font-semibold text-cyan-300">
              <span>Blended Vol Forecast</span>
              <span>{fmtPct(vol.forecasts.blended_annual_vol)}</span>
            </div>
            <div className="flex justify-between pt-1 border-t border-border text-[11px]">
              <span className="text-muted-foreground">LGBM Quantile Range</span>
              <span className="text-foreground">
                P10 {fmtPct(vol.forecasts.quantile_range_p10, 2)} / P50 {fmtPct(vol.forecasts.quantile_range_p50, 2)} / P90 {fmtPct(vol.forecasts.quantile_range_p90, 2)}
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Black-76 Greeks & Stress Scenario Matrix */}
      <div className="rounded-lg border border-border bg-card p-4 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-foreground">
              Black-76 Greeks Benchmark &amp; Premium Scenario Matrix
            </h2>
            <p className="text-xs text-muted-foreground">
              Evaluates model price against quoted bid/ask midpoint and recomputes future premium under spot, IV &amp; time shifts.
            </p>
          </div>
          <div className="flex items-center gap-2 text-xs font-mono">
            <select
              value={optType}
              onChange={(e) => setOptType(e.target.value as 'CE' | 'PE')}
              className="rounded border border-border bg-secondary px-2.5 py-1.5 text-foreground"
            >
              <option value="CE">CE (Call)</option>
              <option value="PE">PE (Put)</option>
            </select>
            <select
              value={selectedStrike}
              onChange={(e) => setSelectedStrike(e.target.value ? Number(e.target.value) : '')}
              className="rounded border border-border bg-secondary px-2.5 py-1.5 text-foreground"
            >
              {strikes.map((s) => (
                <option key={s} value={s}>
                  Strike {s}
                </option>
              ))}
            </select>
          </div>
        </div>

        {greeks && (
          <>
            <div className="grid grid-cols-2 gap-2 md:grid-cols-6 font-mono text-xs tabular-nums">
              <div className="rounded border border-border bg-muted/40 p-2.5">
                <div className="text-[10px] text-muted-foreground">Contract ({greeks.greeks.moneyness_label})</div>
                <div className="mt-0.5 font-semibold text-white">
                  {greeks.strike} {greeks.option_type} ({greeks.dte_days.toFixed(1)}d)
                </div>
              </div>
              <div className="rounded border border-border bg-muted/40 p-2.5">
                <div className="text-[10px] text-muted-foreground">Delta / Gamma</div>
                <div className="mt-0.5 font-semibold text-white">
                  {greeks.greeks.delta.toFixed(3)} / {greeks.greeks.gamma.toFixed(5)}
                </div>
              </div>
              <div className="rounded border border-border bg-muted/40 p-2.5">
                <div className="text-[10px] text-muted-foreground">Theta /day &amp; Vega 1%</div>
                <div className="mt-0.5 font-semibold text-white">
                  {greeks.greeks.theta_daily.toFixed(2)} / {greeks.greeks.vega_1pct.toFixed(2)}
                </div>
              </div>
              <div className="rounded border border-border bg-muted/40 p-2.5">
                <div className="text-[10px] text-muted-foreground">Theo vs Market Mid</div>
                <div className="mt-0.5 font-semibold text-white">
                  {fmtNum(greeks.benchmark_vs_market.theoretical_price)} vs {fmtNum(greeks.benchmark_vs_market.market_mid)}
                </div>
              </div>
              <div className="rounded border border-border bg-muted/40 p-2.5">
                <div className="text-[10px] text-muted-foreground">Bid/Ask Spread</div>
                <div className="mt-0.5 font-semibold text-foreground">
                  {fmtNum(greeks.benchmark_vs_market.bid_ask_spread)}
                </div>
              </div>
              <div className="rounded border border-border bg-muted/40 p-2.5">
                <div className="text-[10px] text-muted-foreground">Model Mispricing</div>
                <div className="mt-0.5 font-semibold text-foreground">
                  {fmtPct(greeks.benchmark_vs_market.rel_mispricing_pct, 2)}
                </div>
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left font-mono text-xs tabular-nums">
                <thead className="border-b border-border text-[11px] uppercase text-muted-foreground">
                  <tr>
                    <th className="py-2 pr-3">Spot Shift</th>
                    <th className="py-2 pr-3">IV Shift</th>
                    <th className="py-2 pr-3">Hours Elapsed</th>
                    <th className="py-2 pr-3">Proj Futures</th>
                    <th className="py-2 pr-3">Proj IV</th>
                    <th className="py-2 pr-3">Proj Premium</th>
                    <th className="py-2 pr-3">P&amp;L / Unit</th>
                    <th className="py-2">Return %</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border">
                  {greeks.scenarios.slice(0, 12).map((sc, i) => (
                    <tr key={i} className="hover:bg-muted/30">
                      <td className="py-1.5 pr-3">{(sc.spot_shift_pct * 100).toFixed(2)}%</td>
                      <td className="py-1.5 pr-3">{(sc.iv_shift_abs * 100).toFixed(1)} vol pts</td>
                      <td className="py-1.5 pr-3">{sc.hours_elapsed}h</td>
                      <td className="py-1.5 pr-3">{sc.projected_underlying.toFixed(1)}</td>
                      <td className="py-1.5 pr-3">{(sc.projected_iv * 100).toFixed(2)}%</td>
                      <td className="py-1.5 pr-3 font-semibold text-white">{sc.projected_price.toFixed(2)}</td>
                      <td className={`py-1.5 pr-3 ${sc.pnl_per_unit >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                        {sc.pnl_per_unit >= 0 ? '+' : ''}
                        {sc.pnl_per_unit.toFixed(2)}
                      </td>
                      <td className={sc.pnl_pct >= 0 ? 'text-emerald-400' : 'text-rose-400'}>
                        {(sc.pnl_pct * 100).toFixed(1)}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
