'use client';

import { FormEvent, useState } from 'react';
import { Bot, Send, ShieldCheck } from 'lucide-react';
import { fetchFnoJson } from '@/lib/fno-api';

interface ChatCitation {
  label: string;
  value: string;
}

interface ChatResponse {
  answer: string;
  grounded: boolean;
  mode:
    | 'GEMINI_GROUNDED'
    | 'DETERMINISTIC_GROUNDED'
    | 'REFUSED_OUT_OF_SCOPE'
    | 'UNAVAILABLE_NO_PREDICTIONS';
  data_mode: string;
  as_of_ist: string;
  referenced_horizons: string[];
  citations: ChatCitation[];
  limitations: string[];
}

interface ChatTurn {
  id: string;
  role: 'user' | 'assistant';
  text: string;
  meta?: ChatResponse;
}

const SUGGESTED_QUESTIONS = [
  'What is the 15m prediction and active signal?',
  'Why is 1d signal BUY or NO_TRADE?',
  'Summarize PCR(OI), Max Pain, and ATM Straddle',
  'What do Volatility, India VIX, and IV Skew indicate?',
  'What is the model calibration and backtest summary?',
];

export function ModelPredictionChat({ compact = false }: { compact?: boolean }) {
  const [turns, setTurns] = useState<ChatTurn[]>([
    {
      id: 'welcome',
      role: 'assistant',
      text: 'Ask any question about active NIFTY 50 model predictions (1m–7d), BUY_CE / BUY_PE / NO_TRADE rationale, entry/stop/target levels, PCR / Max Pain / Straddle, volatility models, or calibration metrics. Questions outside active model outputs are declined.',
    },
  ]);
  const [input, setInput] = useState('');
  const [horizon, setHorizon] = useState<string>('');
  const [loading, setLoading] = useState(false);

  const submitQuestion = async (rawQuestion: string) => {
    const q = rawQuestion.trim();
    if (!q || loading) return;

    const userTurn: ChatTurn = { id: `u-${Date.now()}`, role: 'user', text: q };
    setTurns((prev) => [...prev, userTurn]);
    setInput('');
    setLoading(true);

    try {
      const res = await fetchFnoJson<ChatResponse>('/api/chat', {
        method: 'POST',
        body: JSON.stringify({
          question: q,
          horizon: horizon || null,
        }),
      });
      setTurns((prev) => [
        ...prev,
        {
          id: `a-${Date.now()}`,
          role: 'assistant',
          text: res.answer,
          meta: res,
        },
      ]);
    } catch (err) {
      setTurns((prev) => [
        ...prev,
        {
          id: `e-${Date.now()}`,
          role: 'assistant',
          text: err instanceof Error ? `Unable to reach grounded assistant: ${err.message}` : 'Unable to process query.',
        },
      ]);
    } finally {
      setLoading(false);
    }
  };

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    void submitQuestion(input);
  };

  return (
    <div className="flex h-full max-h-full flex-col overflow-hidden rounded-lg border border-slate-800 bg-slate-950">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 px-4 py-3">
        <div className="flex items-center gap-2">
          <Bot className="h-4 w-4 text-sky-400" />
          <div>
            <div className="text-xs font-semibold text-slate-100">Model Prediction Assistant</div>
            <div className="text-[11px] text-slate-400">
              Grounded strictly in active QuantX NIFTY 50 model outputs — zero fabricated forecasts.
            </div>
          </div>
        </div>
        <div className="flex items-center gap-2">
          <select
            aria-label="Horizon focus"
            value={horizon}
            onChange={(e) => setHorizon(e.target.value)}
            className="rounded border border-slate-700 bg-slate-900 px-2 py-1 font-mono text-[11px] text-slate-200"
          >
            <option value="">All Horizons</option>
            <option value="1m">1m</option>
            <option value="5m">5m</option>
            <option value="15m">15m</option>
            <option value="30m">30m</option>
            <option value="60m">60m</option>
            <option value="intraday">Intraday</option>
            <option value="1d">1d</option>
            <option value="3d">3d</option>
            <option value="7d">7d</option>
          </select>
          <span className="inline-flex items-center gap-1 rounded border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 font-mono text-[10px] text-emerald-300">
            <ShieldCheck className="h-3 w-3" /> PREDICTIONS ONLY
          </span>
        </div>
      </div>

      {/* Quick Prompt Chips */}
      <div className="flex flex-wrap gap-1.5 border-b border-slate-800/80 bg-slate-900/40 px-4 py-2">
        {SUGGESTED_QUESTIONS.map((q) => (
          <button
            key={q}
            type="button"
            disabled={loading}
            onClick={() => void submitQuestion(q)}
            className="rounded border border-slate-700/80 bg-slate-900 px-2 py-1 text-[11px] text-slate-300 hover:border-slate-500 hover:text-white disabled:opacity-50"
          >
            {q}
          </button>
        ))}
      </div>

      {/* Message Stream */}
      <div className={`${compact ? 'max-h-[18rem] min-h-[10rem]' : 'h-[28rem]'} flex-1 min-h-0 space-y-3 overflow-y-auto p-4`}>
        {turns.map((turn) => (
          <div key={turn.id} className={`flex ${turn.role === 'user' ? 'justify-end' : 'justify-start'}`}>
            <div
              className={`max-w-[88%] rounded-lg border px-3.5 py-2.5 text-xs leading-relaxed ${
                turn.role === 'user'
                  ? 'border-sky-500/40 bg-sky-950/40 text-slate-100'
                  : 'border-slate-800 bg-slate-900/70 text-slate-200'
              }`}
            >
              <div className="whitespace-pre-wrap">{turn.text}</div>

              {turn.meta && (
                <div className="mt-2.5 space-y-1.5 border-t border-slate-800 pt-2">
                  <div className="flex flex-wrap items-center gap-1.5 font-mono text-[10px]">
                    <span
                      className={`rounded border px-1.5 py-0.5 ${
                        turn.meta.grounded
                          ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
                          : 'border-amber-500/40 bg-amber-500/10 text-amber-300'
                      }`}
                    >
                      {turn.meta.mode}
                    </span>
                    <span className="rounded border border-slate-700 bg-slate-950 px-1.5 py-0.5 text-slate-400">
                      DATA: {turn.meta.data_mode}
                    </span>
                    {turn.meta.as_of_ist && (
                      <span className="text-slate-500">{turn.meta.as_of_ist}</span>
                    )}
                  </div>

                  {turn.meta.citations.length > 0 && (
                    <div className="flex flex-wrap gap-1 font-mono text-[10px]">
                      {turn.meta.citations.map((c, idx) => (
                        <span
                          key={idx}
                          className="rounded border border-slate-800 bg-slate-950 px-1.5 py-0.5 text-slate-300"
                        >
                          {c.label}: <strong className="text-white">{c.value}</strong>
                        </span>
                      ))}
                    </div>
                  )}

                  {turn.meta.limitations.length > 0 && (
                    <div className="text-[10px] text-amber-300/90">
                      {turn.meta.limitations.join(' ')}
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        ))}
        {loading && (
          <div className="text-xs font-mono text-slate-400">
            Querying active NIFTY 50 model outputs...
          </div>
        )}
      </div>

      {/* Input Bar */}
      <form onSubmit={handleSubmit} className="flex items-center gap-2 border-t border-slate-800 p-3">
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask about active predictions, NO_TRADE reasons, PCR, Max Pain, IV or calibration..."
          className="flex-1 rounded border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-slate-100 placeholder-slate-500 focus:border-sky-500 focus:outline-none"
        />
        <button
          type="submit"
          disabled={loading || !input.trim()}
          className="inline-flex items-center gap-1.5 rounded border border-sky-500/40 bg-sky-600/20 px-3.5 py-2 text-xs font-medium text-sky-200 hover:bg-sky-600/30 disabled:opacity-50"
        >
          <Send className="h-3.5 w-3.5" />
          Ask
        </button>
      </form>
    </div>
  );
}
