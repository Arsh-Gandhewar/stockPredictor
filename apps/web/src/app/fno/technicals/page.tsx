'use client';

import { useEffect, useState } from 'react';
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { fetchFnoJson } from '@/lib/fno-api';

interface BreadthTechPayload {
  technicals: {
    latest: Record<string, number | null>;
    series: Array<{
      time: string;
      close: number;
      vwap: number | null;
      ema_20: number | null;
      ema_50: number | null;
      rsi_14: number | null;
      macd_hist: number | null;
      bb_upper: number | null;
      bb_lower: number | null;
      volume: number;
    }>;
  };
}

export default function FnoTechnicalsPage() {
  const [data, setData] = useState<BreadthTechPayload | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchFnoJson<BreadthTechPayload>('/api/market/breadth')
      .then(setData)
      .catch((err) => setError(err instanceof Error ? err.message : 'Failed to load technical indicators'));
  }, []);

  if (error) return <div className="rounded border border-rose-500/40 p-4 text-sm text-rose-200">{error}</div>;
  if (!data) return <div className="p-6 text-sm text-slate-400">Loading technical analysis...</div>;
  const l = data.technicals.latest;

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-6 text-xs font-mono tabular-nums">
        {[
          ['EMA 9 / 20', `${l.ema_9 ?? '-'} / ${l.ema_20 ?? '-'}`],
          ['EMA 50 / 200', `${l.ema_50 ?? '-'} / ${l.ema_200 ?? '-'}`],
          ['VWAP', `${l.vwap ?? '-'}`],
          ['RSI (14)', `${l.rsi_14 ?? '-'}`],
          ['MACD Hist', `${l.macd_hist ?? '-'}`],
          ['ATR (14)', `${l.atr_14 ?? '-'}`],
          ['PDH / PDL', `${l.pdh ?? '-'} / ${l.pdl ?? '-'}`],
          ['ORB Hi / Lo', `${l.orb_high ?? '-'} / ${l.orb_low ?? '-'}`],
          ['Sup / Res 20', `${l.support_20 ?? '-'} / ${l.resistance_20 ?? '-'}`],
          ['RVOL', `${l.rvol ?? '-'}`],
          ['MTF Align', `${l.mtf_trend_alignment ?? '-'}`],
          ['False Brk', `${l.false_breakout_flag ?? 0}`],
        ].map(([k, v]) => (
          <div key={k} className="rounded border border-slate-800 bg-slate-950 p-3">
            <div className="text-[10px] text-slate-400">{k}</div>
            <div className="mt-1 font-semibold text-white">{v}</div>
          </div>
        ))}
      </div>

      <div className="rounded-lg border border-slate-800 bg-slate-950 p-4">
        <h2 className="mb-3 text-sm font-semibold text-slate-100">Price, VWAP, EMA 20 &amp; Bollinger Bands</h2>
        <div className="h-72 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={data.technicals.series}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="time" hide />
              <YAxis domain={['auto', 'auto']} stroke="#64748b" fontSize={11} />
              <Tooltip contentStyle={{ backgroundColor: '#020617', borderColor: '#334155', fontSize: '12px' }} />
              <Line type="monotone" dataKey="close" stroke="#f8fafc" dot={false} strokeWidth={2} name="Close" />
              <Line type="monotone" dataKey="vwap" stroke="#38bdf8" dot={false} strokeWidth={1.5} name="VWAP" />
              <Line type="monotone" dataKey="ema_20" stroke="#34d399" dot={false} strokeWidth={1.5} name="EMA 20" />
              <Line type="monotone" dataKey="bb_upper" stroke="#64748b" strokeDasharray="4 4" dot={false} name="BB Upper" />
              <Line type="monotone" dataKey="bb_lower" stroke="#64748b" strokeDasharray="4 4" dot={false} name="BB Lower" />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="rounded-lg border border-slate-800 bg-slate-950 p-4">
        <h2 className="mb-3 text-sm font-semibold text-slate-100">RSI (14) &amp; MACD Histogram</h2>
        <div className="h-48 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={data.technicals.series}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="time" hide />
              <YAxis stroke="#64748b" fontSize={11} />
              <Tooltip contentStyle={{ backgroundColor: '#020617', borderColor: '#334155', fontSize: '12px' }} />
              <Line type="monotone" dataKey="rsi_14" stroke="#a78bfa" dot={false} name="RSI(14)" />
              <Line type="monotone" dataKey="macd_hist" stroke="#f59e0b" dot={false} name="MACD Hist" />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}
