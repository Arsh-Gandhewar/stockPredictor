'use client';

import { useEffect, useState } from 'react';
import { fetchFnoJson } from '@/lib/fno-api';

interface HorizonPrediction {
  prediction_id: string;
  horizon: string;
  holding_label: string;
  decision_time: string;
  prob_up: number;
  prob_down: number;
  prob_sideways: number;
  expected_return: number;
  expected_range_pct: number;
  expected_range_pts: number;
  volatility_forecast: number;
  confidence: number;
  regime: string;
  model_version: string;
  calibration_degraded: boolean;
}

export default function FnoAiPredictionsPage() {
  const [preds, setPreds] = useState<HorizonPrediction[]>([]);
  const [notice, setNotice] = useState<string | null>(null);
  const [loaded, setLoaded] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    fetchFnoJson<{ predictions: HorizonPrediction[]; notice?: string }>('/api/predictions')
      .then((res) => {
        if (active) {
          setPreds(res.predictions);
          setNotice(res.notice ?? null);
          setLoaded(true);
        }
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : 'Failed to fetch predictions');
      });
    return () => {
      active = false;
    };
  }, []);

  if (error) return <div className="rounded border border-rose-500/40 p-4 text-sm text-rose-200">{error}</div>;
  if (!loaded) return <div className="rounded-lg border border-slate-800 bg-slate-950 p-6 text-sm text-slate-400">Loading 9-horizon AI predictions...</div>;
  if (preds.length === 0) {
    return (
      <div className="rounded-lg border border-amber-500/40 bg-amber-950/20 p-5 text-xs text-amber-200">
        {notice || 'No multi-horizon forecasts returned. Connect the Python FastAPI ML service (services/nifty-fno) via FNO_API_URL to run LightGBM/XGBoost/HMM/GARCH inference.'}
      </div>
    );
  }

  return (
    <div className="space-y-4">
      {notice && (
        <div className="rounded-lg border border-sky-500/30 bg-sky-950/20 px-4 py-2 text-xs text-sky-200">
          {notice}
        </div>
      )}
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-3">
        {preds.map((p) => (
        <div key={p.prediction_id} className="rounded-lg border border-slate-800 bg-slate-950 p-4 space-y-3">
          <div className="flex items-center justify-between">
            <div>
              <div className="text-sm font-semibold text-white">Horizon: {p.horizon.toUpperCase()}</div>
              <div className="text-[11px] text-slate-400">{p.holding_label}</div>
            </div>
            <span className="rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-[11px] font-mono text-slate-300">
              {p.regime}
            </span>
          </div>

          <div className="grid grid-cols-3 gap-2 text-center font-mono text-xs tabular-nums">
            <div className="rounded bg-emerald-950/30 border border-emerald-900/50 p-2">
              <div className="text-[10px] text-emerald-400">BULLISH</div>
              <div className="mt-0.5 font-semibold text-white">{(p.prob_up * 100).toFixed(1)}%</div>
            </div>
            <div className="rounded bg-slate-900 border border-slate-800 p-2">
              <div className="text-[10px] text-slate-400">SIDEWAYS</div>
              <div className="mt-0.5 font-semibold text-slate-200">{(p.prob_sideways * 100).toFixed(1)}%</div>
            </div>
            <div className="rounded bg-rose-950/30 border border-rose-900/50 p-2">
              <div className="text-[10px] text-rose-400">BEARISH</div>
              <div className="mt-0.5 font-semibold text-white">{(p.prob_down * 100).toFixed(1)}%</div>
            </div>
          </div>

          <div className="space-y-1 text-xs font-mono tabular-nums text-slate-300">
            <div className="flex justify-between">
              <span className="text-slate-400">Expected Move:</span>
              <span>{(p.expected_return * 100).toFixed(2)}%</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">Expected Range:</span>
              <span>±{p.expected_range_pts.toFixed(1)} pts ({(p.expected_range_pct * 100).toFixed(2)}%)</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">Vol Forecast:</span>
              <span>{(p.volatility_forecast * 100).toFixed(1)}% ann.</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">Calibrated Confidence:</span>
              <span>{(p.confidence * 100).toFixed(1)}%</span>
            </div>
          </div>

          <div className="border-t border-slate-800 pt-2 text-[10px] font-mono text-slate-500">
            <div>Model: {p.model_version}</div>
            <div>Timestamp: {p.decision_time}</div>
          </div>
        </div>
      ))}
      </div>
    </div>
  );
}
