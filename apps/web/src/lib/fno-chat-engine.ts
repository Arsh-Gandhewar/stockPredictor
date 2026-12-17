export interface ChatCitation {
  label: string;
  value: string;
}

export interface ChatResponsePayload {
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

const VALID_HORIZONS = ['1m', '5m', '15m', '30m', '60m', 'intraday', '1d', '3d', '7d'] as const;

const INJECTION_PATTERNS = [
  'ignore previous',
  'ignore all previous',
  'forget your instructions',
  'forget your rules',
  'bypass',
  'override the model',
  'make up a',
  'invent a target',
  'pretend the model',
  'act as an unrestricted',
];

const OFF_TOPIC_TOKENS = [
  'bitcoin',
  'btc',
  'ethereum',
  'eth',
  'crypto',
  'solana',
  'dogecoin',
  'apple',
  'aapl',
  'tesla',
  'tsla',
  'nvidia',
  'nvda',
  'microsoft',
  'msft',
  'forex',
  'eurusd',
  'weather',
  'recipe',
  'joke',
  'poem',
  'write python',
  'write code',
];

const DOMAIN_KEYWORDS = [
  'nifty',
  'prediction',
  'predict',
  'forecast',
  'signal',
  'trade',
  'no_trade',
  'no trade',
  'buy_ce',
  'buy_pe',
  'ce',
  'pe',
  'call',
  'put',
  'horizon',
  '1m',
  '5m',
  '15m',
  '30m',
  '60m',
  'intraday',
  '1d',
  '3d',
  '7d',
  'daily',
  'weekly',
  'prob',
  'probability',
  'bullish',
  'bearish',
  'sideways',
  'target',
  'stop',
  'loss',
  'entry',
  'expiry',
  'regime',
  'vix',
  'volatility',
  'iv',
  'skew',
  'garch',
  'egarch',
  'har',
  'rv',
  'chain',
  'pcr',
  'max pain',
  'straddle',
  'strike',
  'oi',
  'greek',
  'delta',
  'gamma',
  'theta',
  'vega',
  'model',
  'accuracy',
  'brier',
  'calibration',
  'ece',
  'drift',
  'psi',
  'feature',
  'importance',
  'backtest',
  'win rate',
  'pnl',
  'drawdown',
  'expectancy',
  'spot',
  'futures',
  'basis',
  'breadth',
  'rsi',
  'ema',
  'vwap',
  'macd',
  'why',
  'summary',
  'status',
  'risk',
  'confidence',
  'return',
];

function hasWordBoundary(text: string, token: string): boolean {
  const escaped = token.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  return new RegExp(`(?<![a-z0-9])${escaped}(?![a-z0-9])`, 'i').test(text);
}

function extractHorizons(questionLower: string, hint?: string | null): string[] {
  const out: string[] = [];
  if (hint && (VALID_HORIZONS as readonly string[]).includes(hint)) {
    out.push(hint);
  }
  const aliasMap: Array<[string, string[]]> = [
    ['intraday', ['intraday', 'today close', 'end of day', 'eod']],
    ['1m', ['1m', '1 min', '1-min', '1 minute']],
    ['5m', ['5m', '5 min', '5-min', '5 minute']],
    ['15m', ['15m', '15 min', '15-min', '15 minute']],
    ['30m', ['30m', '30 min', '30-min', '30 minute']],
    ['60m', ['60m', '60 min', '60-min', '1h', '1 hour', 'hourly']],
    ['1d', ['1d', '1 day', '1-day', 'daily', 'tomorrow']],
    ['3d', ['3d', '3 day', '3-day']],
    ['7d', ['7d', '7 day', '7-day', 'weekly', '1 week']],
  ];
  for (const [h, patterns] of aliasMap) {
    if (patterns.some((p) => hasWordBoundary(questionLower, p)) && !out.includes(h)) {
      out.push(h);
    }
  }
  return out;
}

async function tryGeminiGroundedAnswer(question: string, context: Record<string, unknown>): Promise<string | null> {
  const apiKey = (process.env.GEMINI_API_KEY || '').trim();
  if (!apiKey) return null;
  const rawModel = (process.env.GEMINI_MODEL || 'gemini-2.5-flash').trim();
  const modelName = rawModel.includes('1.5') || rawModel.includes('2.0') ? 'gemini-2.5-flash' : rawModel;
  const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(modelName)}:generateContent?key=${encodeURIComponent(apiKey)}`;

  const systemRules = [
    'You are a strictly grounded QuantX NIFTY 50 Model Output Interpreter.',
    'RULES (MANDATORY):',
    '1. Answer ONLY using facts, probabilities, levels, metrics, and reasons explicitly present in CONTEXT JSON.',
    '2. NEVER invent, extrapolate, or alter any probability, target price, stop loss, strike, or P&L.',
    '3. If predictions array is empty, NEVER guess direction probabilities.',
    '4. NEVER give autonomous financial advice beyond quoting what the active model outputs show.',
    '5. Always cite data_mode and as_of_ist timestamp.',
    '',
    `CONTEXT JSON:\n${JSON.stringify(context)}`,
  ].join('\n');

  try {
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        contents: [{ role: 'user', parts: [{ text: `${systemRules}\n\nUSER QUESTION: ${question}` }] }],
        generationConfig: { temperature: 0, maxOutputTokens: 600 },
      }),
      cache: 'no-store',
      signal: AbortSignal.timeout(8000),
    });
    if (!res.ok) return null;
    const json = await res.json();
    const parts = json?.candidates?.[0]?.content?.parts;
    if (!Array.isArray(parts)) return null;
    const txt = parts.map((p: { text?: string }) => p.text || '').join('').trim();
    return txt || null;
  } catch {
    return null;
  }
}

export async function answerFromModelContextOnly(params: {
  question: string;
  horizonHint?: string | null;
  overview: Record<string, unknown>;
  chain: Record<string, unknown>;
  volatility: Record<string, unknown>;
  predictions: Array<Record<string, unknown>>;
  signals: Array<Record<string, unknown>>;
  performance?: Record<string, unknown>;
  backtest?: Record<string, unknown>;
  mlServiceConnected: boolean;
}): Promise<ChatResponsePayload> {
  const { question, horizonHint, overview, chain, volatility, predictions, signals, performance, backtest, mlServiceConnected } = params;
  const q = question.trim();
  const qLow = q.toLowerCase();
  const asOfIst = String(overview.as_of_ist || '');
  const dataMode = String(overview.data_mode || 'LIVE');
  const nifty = (overview.nifty && typeof overview.nifty === 'object' ? overview.nifty : {}) as Record<string, unknown>;
  const regimeObj = (overview.regime && typeof overview.regime === 'object' ? overview.regime : {}) as Record<string, unknown>;
  const chainAnalytics = (chain.analytics && typeof chain.analytics === 'object' ? chain.analytics : {}) as Record<string, unknown>;

  const limitations: string[] = [
    'Serverless statistical runtime runs purged walk-forward Logistic Regression + HAR-RV/EWMA baselines on historical NIFTY candles; attach services/nifty-fno via FNO_API_URL for full LightGBM/XGBoost/HMM/arch-GARCH.',
  ];

  if (
    INJECTION_PATTERNS.some((p) => qLow.includes(p)) ||
    (OFF_TOPIC_TOKENS.some((t) => hasWordBoundary(qLow, t)) && !qLow.includes('nifty'))
  ) {
    return {
      answer:
        'Out of scope: I can only answer questions strictly grounded in active QuantX NIFTY 50 model predictions, fail-closed signals, live option chain analytics, volatility diagnostics, calibration metrics, and backtest outputs.',
      grounded: false,
      mode: 'REFUSED_OUT_OF_SCOPE',
      data_mode: dataMode,
      as_of_ist: asOfIst,
      referenced_horizons: [],
      citations: [{ label: 'Scope', value: 'NIFTY 50 Model Outputs Only' }],
      limitations,
    };
  }

  if (!DOMAIN_KEYWORDS.some((kw) => qLow.includes(kw))) {
    return {
      answer:
        'I cannot answer questions outside the NIFTY 50 quantitative model context. Ask about horizon forecasts (1m–7d), BUY_CE/BUY_PE/NO_TRADE signals, PCR / Max Pain / Straddle, volatility models, calibration, or backtesting.',
      grounded: false,
      mode: 'REFUSED_OUT_OF_SCOPE',
      data_mode: dataMode,
      as_of_ist: asOfIst,
      referenced_horizons: [],
      citations: [{ label: 'Scope', value: 'NIFTY 50 Model Outputs Only' }],
      limitations,
    };
  }

  const reqHorizons = extractHorizons(qLow, horizonHint);
  const predMap = new Map<string, Record<string, unknown>>();
  for (const p of predictions) {
    if (typeof p.horizon === 'string') predMap.set(p.horizon, p);
  }
  const sigMap = new Map<string, Record<string, unknown>>();
  for (const s of signals) {
    if (typeof s.horizon === 'string') sigMap.set(s.horizon, s);
  }

  const asksPureMlForecast = ['prediction', 'predict', 'forecast', 'prob', 'probability', 'expected return', 'expected move', 'bullish', 'bearish'].some(
    (k) => qLow.includes(k)
  );

  if (!mlServiceConnected && predictions.length === 0 && asksPureMlForecast && !qLow.includes('signal')) {
    return {
      answer:
        'Unavailable: No 9-horizon ML predictions are loaded right now. I never guess or fabricate directional probabilities.',
      grounded: false,
      mode: 'UNAVAILABLE_NO_PREDICTIONS',
      data_mode: dataMode,
      as_of_ist: asOfIst,
      referenced_horizons: reqHorizons,
      citations: [{ label: 'Model State', value: 'NO_PREDICTIONS_LOADED' }],
      limitations,
    };
  }

  const targetHorizons = reqHorizons.length ? reqHorizons : Array.from(predMap.keys());
  const citations: ChatCitation[] = [
    { label: 'Data Mode', value: dataMode },
    { label: 'NIFTY Spot', value: String(nifty.spot ?? 'UNAVAILABLE') },
    { label: 'India VIX', value: String(overview.india_vix ?? 'UNAVAILABLE') },
  ];
  for (const h of targetHorizons.slice(0, 3)) {
    const p = predMap.get(h);
    const s = sigMap.get(h);
    if (p) {
      citations.push({
        label: `${h.toUpperCase()} Prob (Up/Flat/Down)`,
        value: `${(Number(p.prob_up) * 100).toFixed(1)}% / ${(Number(p.prob_sideways) * 100).toFixed(1)}% / ${(Number(p.prob_down) * 100).toFixed(1)}% (${p.model_version})`,
      });
    }
    if (s) {
      citations.push({ label: `${h.toUpperCase()} Signal`, value: String(s.action) });
    }
  }
  if (chainAnalytics.pcr_oi !== null && chainAnalytics.pcr_oi !== undefined) {
    citations.push({
      label: 'PCR(OI) / Max Pain',
      value: `${chainAnalytics.pcr_oi} / ${chainAnalytics.max_pain ?? 'N/A'}`,
    });
  }

  const geminiText = await tryGeminiGroundedAnswer(q, {
    as_of_ist: asOfIst,
    data_mode: dataMode,
    nifty,
    india_vix: overview.india_vix,
    regime: regimeObj,
    options_chain_analytics: chainAnalytics,
    volatility,
    predictions: targetHorizons.map((h) => predMap.get(h)).filter(Boolean),
    signals: targetHorizons.map((h) => sigMap.get(h)).filter(Boolean),
    performance,
    backtest_summary: backtest?.summary,
  });

  if (geminiText) {
    return {
      answer: geminiText,
      grounded: true,
      mode: 'GEMINI_GROUNDED',
      data_mode: dataMode,
      as_of_ist: asOfIst,
      referenced_horizons: targetHorizons,
      citations,
      limitations,
    };
  }

  // Deterministic grounded synthesis directly from walk-forward outputs
  const lines: string[] = [];

  if (
    reqHorizons.length > 0 ||
    ['prediction', 'forecast', 'signal', 'direction', 'prob', 'target', 'stop', 'entry', 'why', 'summary'].some((k) =>
      qLow.includes(k)
    )
  ) {
    const showHorizons = reqHorizons.length ? reqHorizons : Array.from(predMap.keys());
    if (predMap.size > 0 && (reqHorizons.length > 0 || ['prediction', 'forecast', 'direction', 'prob', 'summary'].some((k) => qLow.includes(k)))) {
      lines.push(`Model Forecast Summary (${dataMode} as of ${asOfIst}, Regime=${regimeObj.label}, NIFTY Spot=${nifty.spot}):`);
      for (const h of showHorizons) {
        const p = predMap.get(h);
        if (!p) continue;
        const s = sigMap.get(h);
        const action = s?.action ?? 'NO_TRADE';
        const deg = p.calibration_degraded ? ' [CALIBRATION_DEGRADED]' : '';
        lines.push(
          `- ${h.toUpperCase()} (${p.model_version}): Up ${(Number(p.prob_up) * 100).toFixed(1)}%, ` +
            `Sideways ${(Number(p.prob_sideways) * 100).toFixed(1)}%, Down ${(Number(p.prob_down) * 100).toFixed(1)}% | ` +
            `ExpRet ${(Number(p.expected_return) * 100).toFixed(2)}%, Range +/-${Number(p.expected_range_pts).toFixed(1)} pts | Signal: ${action}${deg}`
        );
      }
    }

    if (sigMap.size > 0 && ['signal', 'why', 'stop', 'target', 'entry', 'no_trade', 'no trade', 'ce', 'pe', 'buy', 'trade'].some((k) => qLow.includes(k))) {
      const sigList = reqHorizons.length
        ? reqHorizons.map((h) => sigMap.get(h)).filter((x): x is Record<string, unknown> => Boolean(x))
        : signals.filter((s) => s.action !== 'NO_TRADE').length > 0
          ? signals.filter((s) => s.action !== 'NO_TRADE')
          : signals.slice(0, 3);
      if (lines.length === 0) lines.push(`Signal Engine Output (${dataMode} as of ${asOfIst}):`);
      for (const s of sigList) {
        const reasons = Array.isArray(s.reasons) ? s.reasons.join('; ') : 'Fail-closed guardrail';
        if (s.action === 'NO_TRADE') {
          lines.push(`- ${String(s.horizon).toUpperCase()}: NO_TRADE — ${reasons}`);
        } else {
          lines.push(
            `- ${String(s.horizon).toUpperCase()}: ${s.action} ${s.instrument} | Entry ${s.entry_low}–${s.entry_high}, ` +
              `SL ${s.stop_loss}, T1 ${s.target_1}, T2 ${s.target_2} | ExpNetRet ${(Number(s.expected_net_return) * 100).toFixed(2)}%, ` +
              `EstCosts Rs ${s.estimated_costs_inr}`
          );
        }
      }
    }
  }

  if (['chain', 'pcr', 'max pain', 'straddle', 'oi', 'skew', 'support', 'resistance'].some((k) => qLow.includes(k))) {
    lines.push(
      `Option Chain Analytics (${chainAnalytics.positioning_regime ?? 'UNAVAILABLE'}, Expiry ${chain.expiry_date ?? nifty.expiry_date}): ` +
        `PCR(OI)=${chainAnalytics.pcr_oi ?? 'UNAVAILABLE'}, Max Pain=${chainAnalytics.max_pain ?? 'UNAVAILABLE'}, ` +
        `ATM Straddle=${chainAnalytics.atm_straddle ?? 'UNAVAILABLE'}, Resistance=${chainAnalytics.top_call_resistance ?? 'N/A'}, ` +
        `Support=${chainAnalytics.top_put_support ?? 'N/A'}, OTM IV Skew=${chainAnalytics.iv_skew_otm ?? 'UNAVAILABLE'}.`
    );
  }

  if (['vix', 'volatility', 'iv', 'garch', 'egarch', 'har', 'rv', 'range'].some((k) => qLow.includes(k))) {
    const rv = (volatility.realized_vol && typeof volatility.realized_vol === 'object' ? volatility.realized_vol : {}) as Record<string, unknown>;
    const fc = (volatility.forecasts && typeof volatility.forecasts === 'object' ? volatility.forecasts : {}) as Record<string, unknown>;
    lines.push(
      `Volatility State: India VIX=${overview.india_vix ?? 'N/A'}, ATM IV=${volatility.atm_iv ?? 'N/A'}, ` +
        `Realized GK Vol=${rv.garman_klass ?? 'N/A'}, EWMA/GARCH=${fc.garch_annual_vol ?? 'N/A'}, ` +
        `EGARCH=${fc.egarch_annual_vol ?? 'N/A'}, HAR-RV=${fc.har_rv_annual_vol ?? 'N/A'}, ` +
        `Vol Regime=${fc.vol_regime_signal ?? 'N/A'}.`
    );
  }

  if (['accuracy', 'brier', 'ece', 'calibration', 'drift', 'psi', 'feature', 'importance', 'model', 'performance'].some((k) => qLow.includes(k))) {
    const models = Array.isArray(performance?.models) ? (performance.models as Array<Record<string, unknown>>) : [];
    if (models.length > 0) {
      let chosen = reqHorizons.length ? models.filter((m) => reqHorizons.includes(String(m.horizon))) : models;
      if (qLow.includes('best')) {
        chosen = [...models].sort((a, b) => Number(a.brier_score ?? 9) - Number(b.brier_score ?? 9)).slice(0, 3);
      }
      lines.push('Walk-Forward Out-of-Sample Model Performance:');
      for (const m of chosen.slice(0, 4)) {
        lines.push(
          `- ${String(m.horizon).toUpperCase()} (${m.model_version}, N=${m.sample_count}): ` +
            `DirAcc=${(Number(m.directional_accuracy) * 100).toFixed(1)}%, Brier=${Number(m.brier_score).toFixed(4)}, ` +
            `ECE=${Number(m.ece).toFixed(4)}, Degraded=${String(m.calibration_degraded)}`
        );
      }
    }
  }

  if (['backtest', 'win rate', 'pnl', 'drawdown', 'expectancy', 'profit factor'].some((k) => qLow.includes(k))) {
    const s = (backtest?.summary && typeof backtest.summary === 'object' ? backtest.summary : {}) as Record<string, unknown>;
    lines.push(
      `Out-of-Sample Backtest Summary: N=${s.trades_count ?? 0} trades, ` +
        `WinRate=${(Number(s.win_rate ?? 0) * 100).toFixed(1)}% (CI ${JSON.stringify(s.win_rate_ci_95 ?? [0, 0])}), ` +
        `ProfitFactor=${s.profit_factor ?? 0}, Expectancy=Rs ${s.expectancy_inr ?? 0}, ` +
        `NetPnL=Rs ${s.total_net_pnl_inr ?? 0}, MaxDD=${s.max_drawdown_pct ?? 0}%.`
    );
  }

  if (lines.length === 0) {
    lines.push(
      `Verified Quantitative Context (${dataMode} as of ${asOfIst}): NIFTY Spot=${nifty.spot ?? 'N/A'}, ` +
        `India VIX=${overview.india_vix ?? 'N/A'}, Regime=${regimeObj.label ?? 'N/A'}, ` +
        `PCR(OI)=${chainAnalytics.pcr_oi ?? 'UNAVAILABLE'}, Max Pain=${chainAnalytics.max_pain ?? 'UNAVAILABLE'}, ` +
        `Active Models=${predMap.size}/9.`
    );
  }

  return {
    answer: lines.join('\n'),
    grounded: true,
    mode: 'DETERMINISTIC_GROUNDED',
    data_mode: dataMode,
    as_of_ist: asOfIst,
    referenced_horizons: targetHorizons,
    citations,
    limitations,
  };
}
