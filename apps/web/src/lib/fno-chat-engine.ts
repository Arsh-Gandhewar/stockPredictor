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
    '3. If predictions array is empty, NEVER guess direction probabilities—state clearly that Python ML predictions are not connected.',
    '4. NEVER give autonomous financial advice beyond quoting what the active outputs show.',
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
  mlServiceConnected: boolean;
}): Promise<ChatResponsePayload> {
  const { question, horizonHint, overview, chain, volatility, predictions, signals, mlServiceConnected } = params;
  const q = question.trim();
  const qLow = q.toLowerCase();
  const asOfIst = String(overview.as_of_ist || '');
  const dataMode = String(overview.data_mode || 'LIVE');
  const nifty = (overview.nifty && typeof overview.nifty === 'object' ? overview.nifty : {}) as Record<string, unknown>;
  const regimeObj = (overview.regime && typeof overview.regime === 'object' ? overview.regime : {}) as Record<string, unknown>;
  const chainAnalytics = (chain.analytics && typeof chain.analytics === 'object' ? chain.analytics : {}) as Record<string, unknown>;

  const limitations: string[] = [];
  if (!mlServiceConnected) {
    limitations.push(
      '9-horizon Python LightGBM/XGBoost/GARCH/HMM predictions are offline (FNO_API_URL unset on Vercel); ML direction probabilities are not fabricated.'
    );
  }

  if (
    INJECTION_PATTERNS.some((p) => qLow.includes(p)) ||
    (OFF_TOPIC_TOKENS.some((t) => hasWordBoundary(qLow, t)) && !qLow.includes('nifty'))
  ) {
    return {
      answer:
        'Out of scope: I can only answer questions strictly grounded in active QuantX NIFTY 50 model predictions, fail-closed signals, live option chain analytics, volatility diagnostics, and technical outputs.',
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
        'I cannot answer questions outside the NIFTY 50 quantitative model context. Ask about horizon forecasts, NO_TRADE / signal rationale, live PCR / Max Pain / Straddle / IV skew, Realized Volatility / VIX, or Spot / Technical regime.',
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
  const asksPureMlForecast = ['prediction', 'predict', 'forecast', 'prob', 'probability', 'expected return', 'expected move', 'bullish', 'bearish', 'model accuracy', 'brier', 'backtest'].some(
    (k) => qLow.includes(k)
  );

  if (!mlServiceConnected && predictions.length === 0 && (asksPureMlForecast || reqHorizons.length > 0) && !qLow.includes('signal')) {
    return {
      answer:
        'Unavailable: No 9-horizon ML predictions are loaded right now because the Python FastAPI ML service (services/nifty-fno) is not connected via FNO_API_URL. I never guess or fabricate directional probabilities; all horizons currently enforce fail-closed NO_TRADE.',
      grounded: false,
      mode: 'UNAVAILABLE_NO_PREDICTIONS',
      data_mode: dataMode,
      as_of_ist: asOfIst,
      referenced_horizons: reqHorizons,
      citations: [
        { label: 'ML Service', value: 'UNCONNECTED (FNO_API_URL unset)' },
        { label: 'Active Signals', value: 'ALL NO_TRADE (Fail-Closed)' },
      ],
      limitations,
    };
  }

  const citations: ChatCitation[] = [
    { label: 'Data Mode', value: dataMode },
    { label: 'NIFTY Spot', value: String(nifty.spot ?? 'UNAVAILABLE') },
    { label: 'India VIX', value: String(overview.india_vix ?? 'UNAVAILABLE') },
  ];
  if (chainAnalytics.pcr_oi !== null && chainAnalytics.pcr_oi !== undefined) {
    citations.push({
      label: 'PCR(OI) / Max Pain',
      value: `${chainAnalytics.pcr_oi} / ${chainAnalytics.max_pain ?? 'N/A'}`,
    });
  }

  const geminiText = await tryGeminiGroundedAnswer(q, {
    as_of_ist: asOfIst,
    data_mode: dataMode,
    ml_service_connected: mlServiceConnected,
    nifty,
    india_vix: overview.india_vix,
    regime: regimeObj,
    options_chain_analytics: chainAnalytics,
    volatility,
    predictions,
    signals,
  });

  if (geminiText) {
    return {
      answer: geminiText,
      grounded: true,
      mode: 'GEMINI_GROUNDED',
      data_mode: dataMode,
      as_of_ist: asOfIst,
      referenced_horizons: reqHorizons,
      citations,
      limitations,
    };
  }

  // Deterministic grounded summary
  const lines: string[] = [];
  if (qLow.includes('signal') || qLow.includes('why') || qLow.includes('trade') || qLow.includes('target') || qLow.includes('stop')) {
    const sample = reqHorizons.length ? signals.filter((s) => reqHorizons.includes(String(s.horizon))) : signals.slice(0, 3);
    lines.push(`Signal Engine Status (${dataMode} as of ${asOfIst}, NIFTY Spot=${nifty.spot ?? 'N/A'}):`);
    for (const s of sample) {
      const reasons = Array.isArray(s.reasons) ? s.reasons.join('; ') : 'Fail-closed guardrail';
      lines.push(`- ${String(s.horizon).toUpperCase()}: ${s.action} — ${reasons}`);
    }
  }

  if (['chain', 'pcr', 'max pain', 'straddle', 'oi', 'skew', 'support', 'resistance'].some((k) => qLow.includes(k))) {
    lines.push(
      `Live Option Chain (${chainAnalytics.positioning_regime ?? 'UNAVAILABLE'}, Expiry ${chain.expiry_date ?? nifty.expiry_date}): ` +
        `PCR(OI)=${chainAnalytics.pcr_oi ?? 'UNAVAILABLE'}, Max Pain=${chainAnalytics.max_pain ?? 'UNAVAILABLE'}, ` +
        `ATM Straddle=${chainAnalytics.atm_straddle ?? 'UNAVAILABLE'}, Resistance=${chainAnalytics.top_call_resistance ?? 'N/A'}, ` +
        `Support=${chainAnalytics.top_put_support ?? 'N/A'}, OTM IV Skew=${chainAnalytics.iv_skew_otm ?? 'UNAVAILABLE'}.`
    );
  }

  if (['vix', 'volatility', 'iv', 'garch', 'rv'].some((k) => qLow.includes(k))) {
    const rv = (volatility.realized_vol && typeof volatility.realized_vol === 'object' ? volatility.realized_vol : {}) as Record<string, unknown>;
    lines.push(
      `Volatility Outputs (${dataMode} as of ${asOfIst}): India VIX=${overview.india_vix ?? 'N/A'}, ` +
        `ATM IV=${volatility.atm_iv ?? 'N/A'}, Garman-Klass RV=${rv.garman_klass ?? 'N/A'}, Close-to-Close RV=${rv.close_to_close ?? 'N/A'}.`
    );
  }

  if (['rsi', 'ema', 'vwap', 'macd', 'technical'].some((k) => qLow.includes(k))) {
    const tech = (overview.technicals && typeof overview.technicals === 'object' ? overview.technicals : {}) as Record<string, unknown>;
    const l = (tech.latest && typeof tech.latest === 'object' ? tech.latest : {}) as Record<string, unknown>;
    lines.push(
      `Technicals (${dataMode}): EMA20=${l.ema_20 ?? 'N/A'}, EMA50=${l.ema_50 ?? 'N/A'}, ` +
        `VWAP=${l.vwap ?? 'N/A'}, RSI(14)=${l.rsi_14 ?? 'N/A'}, MACD Hist=${l.macd_hist ?? 'N/A'}, Regime=${regimeObj.label ?? 'N/A'}.`
    );
  }

  if (lines.length === 0) {
    lines.push(
      `Verified Market Context (${dataMode} as of ${asOfIst}): NIFTY Spot=${nifty.spot ?? 'N/A'}, ` +
        `India VIX=${overview.india_vix ?? 'N/A'}, Regime=${regimeObj.label ?? 'N/A'}, ` +
        `PCR(OI)=${chainAnalytics.pcr_oi ?? 'UNAVAILABLE'}, Max Pain=${chainAnalytics.max_pain ?? 'UNAVAILABLE'}. ` +
        (mlServiceConnected
          ? ''
          : 'Note: Python 9-horizon ML predictions require setting FNO_API_URL; active signals default to NO_TRADE.')
    );
  }

  return {
    answer: lines.join('\n'),
    grounded: true,
    mode: 'DETERMINISTIC_GROUNDED',
    data_mode: dataMode,
    as_of_ist: asOfIst,
    referenced_horizons: reqHorizons,
    citations,
    limitations,
  };
}
