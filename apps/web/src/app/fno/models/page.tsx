'use client';

import { useEffect, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { fetchFnoJson } from '@/lib/fno-api';

interface HorizonModelMetric {
  horizon: string;
  model_version: string;
  sample_count: number;
  directional_accuracy: number;
  brier_score: number;
  log_loss: number;
  ece: number;
  suspected_leakage: boolean;
  calibration_degraded: boolean;
  feature_importances: Record<string, number>;
}

interface ModelsPayload {
  data_mode: string;
  is_demo: boolean;
  notice?: string;
  ml_service_connected?: boolean;
  feature_drift_psi: Record<string, number>;
  models: HorizonModelMetric[];
}

export default function FnoModelPerformancePage() {
  const [data, setData] = useState<ModelsPayload | null>(null);
  const [selectedHorizon, setSelectedHorizon] = useState<string>('15m');
  const [error, setError] = useState<string | null>(null);
  const [trainingShortTerm, setTrainingShortTerm] = useState(false);
  const [trainBanner, setTrainBanner] = useState<string | null>(null);

  const loadPerformance = () => {
    fetchFnoJson<ModelsPayload>('/api/models/performance')
      .then((res) => {
        setData(res);
        if (res.models.length > 0 && !res.models.some((m) => m.horizon === selectedHorizon)) {
          setSelectedHorizon(res.models[0].horizon);
        }
      })
      .catch((err) => {
        setError(err instanceof Error ? err.message : 'Failed to load model diagnostics');
      });
  };

  useEffect(() => {
    let active = true;
    fetchFnoJson<ModelsPayload>('/api/models/performance')
      .then((res) => {
        if (!active) return;
        setData(res);
        if (res.models.length > 0 && !res.models.some((m) => m.horizon === selectedHorizon)) {
          setSelectedHorizon(res.models[0].horizon);
        }
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : 'Failed to load model diagnostics');
      });
    return () => {
      active = false;
    };
  }, []);

  const handleTrainShortTerm = async () => {
    setTrainingShortTerm(true);
    setTrainBanner(null);
    try {
      const res = await fetchFnoJson<{ status: string; generated_at_ist?: string }>('/api/models/train-short-term', {
        method: 'POST',
      });
      loadPerformance();
      setTrainBanner(`Short-term 15m–60m models synced (${res.status}) at ${res.generated_at_ist ?? 'now'}.`);
    } catch (err) {
      setTrainBanner(err instanceof Error ? err.message : 'Short-term evaluation failed');
    } finally {
      setTrainingShortTerm(false);
    }
  };

  if (error) {
    return <div className="rounded-lg border border-rose-500/40 bg-rose-950/20 p-4 text-sm text-rose-200">{error}</div>;
  }
  if (!data) {
    return <div className="rounded-lg border border-border bg-card p-6 text-sm text-muted-foreground">Loading MLflow model versions, calibration scores &amp; PSI drift...</div>;
  }

  const activeModel = data.models.find((m) => m.horizon === selectedHorizon) ?? data.models[0];
  const importanceData = activeModel
    ? Object.entries(activeModel.feature_importances)
        .map(([feature, importance]) => ({ feature, importance }))
        .sort((a, b) => b.importance - a.importance)
        .slice(0, 10)
    : [];

  return (
    <div className="space-y-4">
      {data.is_demo && (
        <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 px-4 py-2 text-xs text-amber-200">
          DEMO / REPLAY VALIDATION ({data.data_mode}): Directional accuracy above 60% automatically raises a suspected-leakage flag; calibration degradation forces NO TRADE.
        </div>
      )}

      {data.notice && (
        <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 px-4 py-2 text-xs text-amber-200">
          {data.notice}
        </div>
      )}

      {/* Drift & Status Header */}
      <div className="grid grid-cols-1 gap-3 md:grid-cols-3 font-mono tabular-nums">
        {Object.entries(data.feature_drift_psi).map(([feat, psi]) => (
          <div key={feat} className="rounded-lg border border-border bg-card p-3">
            <div className="text-[11px] uppercase text-muted-foreground">Feature Drift PSI ({feat})</div>
            <div className="mt-1 flex items-baseline justify-between">
              <span className="text-lg font-semibold text-white">{psi.toFixed(4)}</span>
              <span
                className={`rounded px-2 py-0.5 text-[10px] border ${
                  psi > 0.25
                    ? 'border-rose-500/40 bg-rose-500/10 text-rose-300'
                    : psi > 0.1
                    ? 'border-amber-500/40 bg-amber-500/10 text-amber-300'
                    : 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300'
                }`}
              >
                {psi > 0.25 ? 'DRIFT_ALERT' : psi > 0.1 ? 'SHIFT_MONITOR' : 'STABLE'}
              </span>
            </div>
          </div>
        ))}
        <div className="rounded-lg border border-border bg-card p-3">
          <div className="text-[11px] uppercase text-muted-foreground">Horizon Pipelines Active</div>
          <div className="mt-1 text-lg font-semibold text-white">{data.models.length} / 9</div>
          <div className="text-[10px] text-muted-foreground">Purged walk-forward + Isotonic calibration</div>
        </div>
        <div className="rounded-lg border border-border bg-card p-3">
          <div className="text-[11px] uppercase text-muted-foreground">Guardrail Rejections</div>
          <div className="mt-1 text-lg font-semibold text-white">
            {data.models.filter((m) => m.calibration_degraded || m.suspected_leakage).length} degraded
          </div>
          <div className="text-[10px] text-muted-foreground">Fail-closed NO TRADE if ECE/Brier fails</div>
        </div>
      </div>

      {/* Multi-Horizon Performance Matrix */}
      <div className="rounded-lg border border-border bg-card p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-foreground">Independent Multi-Horizon Model Registry</h2>
            <span className="text-xs text-muted-foreground">Click any row to inspect top feature importances (15m–60m trained with LightGBM + LogReg + Isotonic + 22 chart patterns)</span>
          </div>
          <button
            type="button"
            onClick={handleTrainShortTerm}
            disabled={trainingShortTerm}
            className="rounded border border-sky-500/40 bg-sky-500/10 px-3 py-1.5 font-mono text-xs text-sky-300 hover:bg-sky-500/20 disabled:opacity-50"
          >
            {trainingShortTerm ? 'Syncing 15m–60m AI...' : 'Refresh / Train 15m–60m AI'}
          </button>
        </div>
        {trainBanner && (
          <div className="mb-3 rounded border border-emerald-500/30 bg-emerald-500/10 px-3 py-1.5 font-mono text-[11px] text-emerald-300">
            {trainBanner}
          </div>
        )}
        <div className="overflow-x-auto">
          <table className="w-full text-left font-mono text-xs tabular-nums">
            <thead className="border-b border-border text-[10px] uppercase text-muted-foreground">
              <tr>
                <th className="py-2 pr-3">Horizon</th>
                <th className="py-2 pr-3">Model Version</th>
                <th className="py-2 pr-3">Samples</th>
                <th className="py-2 pr-3">Dir Accuracy</th>
                <th className="py-2 pr-3">Brier Score</th>
                <th className="py-2 pr-3">Log Loss</th>
                <th className="py-2 pr-3">ECE</th>
                <th className="py-2 pr-3">Leakage Check</th>
                <th className="py-2">Calibration Gate</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border">
              {data.models.map((m) => {
                const isSelected = m.horizon === activeModel?.horizon;
                return (
                  <tr
                    key={m.horizon}
                    onClick={() => setSelectedHorizon(m.horizon)}
                    className={`cursor-pointer transition-colors ${
                      isSelected ? 'bg-accent' : 'hover:bg-muted/30'
                    }`}
                  >
                    <td className="py-2 pr-3 font-semibold text-white">{m.horizon.toUpperCase()}</td>
                    <td className="py-2 pr-3 text-foreground/85">{m.model_version}</td>
                    <td className="py-2 pr-3">{m.sample_count}</td>
                    <td className="py-2 pr-3">{(m.directional_accuracy * 100).toFixed(1)}%</td>
                    <td className="py-2 pr-3">{m.brier_score.toFixed(4)}</td>
                    <td className="py-2 pr-3">{m.log_loss.toFixed(4)}</td>
                    <td className="py-2 pr-3">{m.ece.toFixed(4)}</td>
                    <td className="py-2 pr-3">
                      <span
                        className={`rounded border px-1.5 py-0.5 text-[10px] ${
                          m.suspected_leakage
                            ? 'border-rose-500/40 bg-rose-500/10 text-rose-300'
                            : 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300'
                        }`}
                      >
                        {m.suspected_leakage ? 'SUSPECT >60%' : 'PASS'}
                      </span>
                    </td>
                    <td className="py-2">
                      <span
                        className={`rounded border px-1.5 py-0.5 text-[10px] ${
                          m.calibration_degraded
                            ? 'border-rose-500/40 bg-rose-500/10 text-rose-300'
                            : 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300'
                        }`}
                      >
                        {m.calibration_degraded ? 'DEGRADED (NO_TRADE)' : 'CALIBRATED'}
                      </span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Feature Importance Bar Chart for Selected Horizon */}
      <div className="rounded-lg border border-border bg-card p-4">
        <div className="mb-3 flex items-center justify-between">
          <h2 className="text-sm font-semibold text-foreground">
            Top Feature Importances — Horizon {activeModel?.horizon.toUpperCase()} ({activeModel?.model_version})
          </h2>
          <span className="text-xs font-mono text-muted-foreground">Strictly causal features (known_at &lt;= decision_time)</span>
        </div>
        {importanceData.length === 0 ? (
          <div className="py-8 text-center text-xs text-muted-foreground">
            No tree-split feature importances exported for {activeModel?.model_version}.
          </div>
        ) : (
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={importanceData} layout="vertical" margin={{ top: 4, right: 20, left: 60, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis type="number" stroke="#94a3b8" fontSize={11} />
                <YAxis dataKey="feature" type="category" stroke="#cbd5e1" fontSize={11} width={140} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#020617', borderColor: '#334155', fontSize: 12 }}
                  labelStyle={{ color: '#e2e8f0' }}
                />
                <Bar dataKey="importance" name="Importance Weight" fill="#38bdf8" radius={[0, 2, 2, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}
      </div>
    </div>
  );
}
