'use client';

import { FormEvent, Fragment, useState } from 'react';
import { Bot, Send } from 'lucide-react';
import { fetchFnoJson } from '@/lib/fno-api';

interface ChatCitation {
  label: string;
  value: string;
}

interface ChatResponse {
  answer: string;
  original_answer?: string | null;
  grounded: boolean;
  mode:
    | 'LOCAL_LLM'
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
  originalText?: string | null;
  showingOriginal?: boolean;
  meta?: ChatResponse;
}

const SUGGESTED_QUESTIONS = [
  'What is the 15m prediction and active signal?',
  'Are there any active signals right now?',
  'What do PCR, Max Pain, and Straddle show?',
  'Is volatility high or low right now?',
  'Which horizon models are performing best?',
];

function renderInlineBold(text: string) {
  const parts = text.split(/(\*\*[^*]+\*\*)/g);
  return parts.map((part, idx) => {
    if (part.startsWith('**') && part.endsWith('**') && part.length > 4) {
      return (
        <strong key={idx} className="font-semibold text-foreground">
          {part.slice(2, -2)}
        </strong>
      );
    }
    return <Fragment key={idx}>{part}</Fragment>;
  });
}

function FormattedAnswer({ text }: { text: string }) {
  const lines = text.split('\n').filter((l) => l.trim().length > 0);
  return (
    <div className="space-y-1.5">
      {lines.map((line, i) => {
        const isLastSource = i === lines.length - 1 && (line.startsWith('Model:') || line.startsWith('Source:') || line.includes('IST)'));
        if (isLastSource && lines.length > 1) {
          return (
            <div key={i} className="pt-1 text-[11px] text-muted-foreground">
              {line}
            </div>
          );
        }
        return (
          <div key={i} className="leading-relaxed">
            {renderInlineBold(line)}
          </div>
        );
      })}
    </div>
  );
}

function humanModeLabel(mode: ChatResponse['mode']): string {
  if (mode === 'LOCAL_LLM') return 'Local AI Simplified';
  if (mode === 'GEMINI_GROUNDED') return 'AI + Model Verified';
  if (mode === 'DETERMINISTIC_GROUNDED') return 'Model Verified';
  if (mode === 'REFUSED_OUT_OF_SCOPE') return 'Out of Scope';
  return 'Unavailable';
}

const LOCAL_LLM_UI_ENABLED = process.env.NEXT_PUBLIC_LOCAL_LLM_ENABLED === 'true';

export function ModelPredictionChat({ compact = false }: { compact?: boolean }) {
  const [turns, setTurns] = useState<ChatTurn[]>([
    {
      id: 'welcome',
      role: 'assistant',
      text: 'Ask anything about the **NIFTY 50** model forecasts, trading signals, option chain, or volatility. Answers use active model outputs only.',
    },
  ]);
  const [input, setInput] = useState('');
  const [horizon, setHorizon] = useState<string>('');
  const [loading, setLoading] = useState(false);
  const [simplifyWithLocalAi, setSimplifyWithLocalAi] = useState(false);

  const toggleOriginal = (turnId: string) => {
    setTurns((prev) =>
      prev.map((t) => (t.id === turnId ? { ...t, showingOriginal: !t.showingOriginal } : t))
    );
  };

  const submitQuestion = async (rawQuestion: string) => {
    const q = rawQuestion.trim();
    if (!q || loading) return;

    const assistantId = `a-${Date.now()}`;
    setTurns((prev) => [...prev, { id: `u-${Date.now()}`, role: 'user', text: q }]);
    setInput('');
    setLoading(true);

    try {
      // Always render the deterministic grounded answer immediately first.
      const detRes = await fetchFnoJson<ChatResponse>('/api/chat', {
        method: 'POST',
        body: JSON.stringify({ question: q, horizon: horizon || null, use_local_llm: false }),
      });
      setTurns((prev) => [
        ...prev,
        { id: assistantId, role: 'assistant', text: detRes.answer, originalText: null, showingOriginal: false, meta: detRes },
      ]);
      setLoading(false);

      if (LOCAL_LLM_UI_ENABLED && simplifyWithLocalAi && detRes.grounded) {
        try {
          const llmRes = await fetchFnoJson<ChatResponse>('/api/chat', {
            method: 'POST',
            body: JSON.stringify({ question: q, horizon: horizon || null, use_local_llm: true }),
          });
          if (llmRes.mode === 'LOCAL_LLM' && llmRes.answer) {
            setTurns((prev) =>
              prev.map((t) =>
                t.id === assistantId
                  ? {
                      ...t,
                      text: llmRes.answer,
                      originalText: llmRes.original_answer ?? detRes.answer,
                      showingOriginal: false,
                      meta: llmRes,
                    }
                  : t
              )
            );
          }
        } catch {
          // Local AI rewrite is strictly optional; keep the deterministic answer visible.
        }
      }
    } catch (err) {
      setTurns((prev) => [
        ...prev,
        {
          id: `e-${Date.now()}`,
          role: 'assistant',
          text: err instanceof Error ? `Unable to fetch model answer: ${err.message}` : 'Unable to process query.',
        },
      ]);
      setLoading(false);
    }
  };

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    void submitQuestion(input);
  };

  return (
    <div className="flex h-full max-h-full flex-col overflow-hidden rounded-lg border border-border bg-card">
      <div className="flex items-center justify-between gap-2 border-b border-border px-4 py-3">
        <div className="flex items-center gap-2">
          <Bot className="h-4 w-4 text-primary" />
          <span className="text-xs font-semibold text-foreground">Prediction Assistant</span>
        </div>
        <div className="flex items-center gap-2">
          {LOCAL_LLM_UI_ENABLED && (
            <label className="flex cursor-pointer items-center gap-1.5 text-[11px] text-muted-foreground">
              <input
                type="checkbox"
                checked={simplifyWithLocalAi}
                onChange={(e) => setSimplifyWithLocalAi(e.target.checked)}
                className="h-3.5 w-3.5 accent-primary"
              />
              Simplify with local AI
            </label>
          )}
          <select
            aria-label="Horizon focus"
            value={horizon}
            onChange={(e) => setHorizon(e.target.value)}
            className="rounded-md border border-border bg-background px-2 py-1 text-[11px] text-foreground"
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
        </div>
      </div>

      {/* Quick Prompts */}
      <div className="flex flex-wrap gap-1.5 border-b border-border bg-background/40 px-4 py-2">
        {SUGGESTED_QUESTIONS.map((q) => (
          <button
            key={q}
            type="button"
            disabled={loading}
            onClick={() => void submitQuestion(q)}
            className="rounded-md border border-border bg-background px-2.5 py-1 text-[11px] text-muted-foreground hover:text-foreground disabled:opacity-50 transition-colors"
          >
            {q}
          </button>
        ))}
      </div>

      {/* Messages */}
      <div className={`${compact ? 'max-h-[18rem] min-h-[10rem]' : 'h-[26rem]'} flex-1 min-h-0 space-y-3 overflow-y-auto p-4`}>
        {turns.map((turn) => (
          <div key={turn.id} className={`flex ${turn.role === 'user' ? 'justify-end' : 'justify-start'}`}>
            <div
              className={`max-w-[88%] rounded-lg border px-3.5 py-2.5 text-xs ${
                turn.role === 'user'
                  ? 'border-primary/30 bg-primary/10 text-foreground'
                  : 'border-border bg-background text-foreground/90'
              }`}
            >
              <FormattedAnswer text={turn.showingOriginal && turn.originalText ? turn.originalText : turn.text} />

              {turn.meta && (
                <div className="mt-2.5 flex flex-wrap items-center gap-1.5 border-t border-border pt-2 text-[10px]">
                  <span
                    className={`rounded px-1.5 py-0.5 font-medium ${
                      turn.meta.grounded
                        ? 'bg-emerald-500/15 text-emerald-400'
                        : 'bg-amber-500/15 text-amber-300'
                    }`}
                  >
                    {turn.showingOriginal ? 'Model Verified (Original)' : humanModeLabel(turn.meta.mode)}
                  </span>
                  {turn.originalText && (
                    <button
                      type="button"
                      onClick={() => toggleOriginal(turn.id)}
                      className="rounded border border-border bg-card px-1.5 py-0.5 text-muted-foreground hover:text-foreground"
                    >
                      {turn.showingOriginal ? 'show simplified' : 'show original'}
                    </button>
                  )}
                  {turn.meta.citations.map((c, idx) => (
                    <span
                      key={idx}
                      className="rounded border border-border bg-card px-1.5 py-0.5 font-mono text-muted-foreground"
                    >
                      {c.label}: <span className="text-foreground">{c.value}</span>
                    </span>
                  ))}
                </div>
              )}
            </div>
          </div>
        ))}
        {loading && (
          <div className="text-xs text-muted-foreground">Reading active model outputs...</div>
        )}
      </div>

      {/* Input */}
      <form onSubmit={handleSubmit} className="flex items-center gap-2 border-t border-border p-3">
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask about predictions, signals, PCR, Max Pain, or volatility..."
          className="flex-1 rounded-md border border-border bg-background px-3 py-2 text-xs text-foreground placeholder-muted-foreground focus:border-primary focus:outline-none"
        />
        <button
          type="submit"
          disabled={loading || !input.trim()}
          className="inline-flex items-center gap-1.5 rounded-md bg-primary px-3.5 py-2 text-xs font-medium text-primary-foreground hover:opacity-90 disabled:opacity-50"
        >
          <Send className="h-3.5 w-3.5" />
          Ask
        </button>
      </form>
    </div>
  );
}
