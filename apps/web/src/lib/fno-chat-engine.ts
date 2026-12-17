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
  'flat',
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
  'pattern',
  'candlestick',
  'double top',
  'double bottom',
  'head and shoulders',
  'triangle',
  'wedge',
  'flag',
  'pennant',
  'cup',
  'engulfing',
  'hammer',
  'doji',
  'marubozu',
  'tweezer',
  'morning star',
  'evening star',
  'breakout',
  'why',
  'summary',
  'status',
  'risk',
  'confidence',
  'return',
  'what',
  'explain',
  'best',
  'expect',
  'market',
  'option',
];

function hasWordBoundary(text: string, token: string): boolean {
  const escaped = token.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  return new RegExp(`(?<![a-z0-9])${escaped}(?![a-z0-9])`, 'i').test(text);
}

function fmtSpot(val: unknown): string {
  if (typeof val !== 'number' || !Number.isFinite(val)) return 'unavailable';
  return val >= 1000
    ? val.toLocaleString('en-IN', { maximumFractionDigits: 0 })
    : val.toFixed(2);
}

function fmtShortIst(iso: string): string {
  if (!iso) return 'latest update';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return (
    new Intl.DateTimeFormat('en-IN', {
      timeZone: 'Asia/Kolkata',
      day: '2-digit',
      month: 'short',
      hour: '2-digit',
      minute: '2-digit',
      hour12: true,
    }).format(d) + ' IST'
  );
}

function humanizeReason(raw: string): string {
  const cleaned = raw.replace(/^NO_TRADE:\s*/i, '').trim();
  if (/Suspected lookahead|Acc=/i.test(cleaned)) {
    return 'Most short-term bars stayed flat, pushing raw accuracy above our 60% safety cap.';
  }
  if (/insufficient directional edge/i.test(cleaned)) {
    return 'Flat odds dominate right now, leaving too little upside or downside edge after option costs.';
  }
  if (/Non-positive|after .*charges/i.test(cleaned)) {
    return 'Expected move does not cover STT, exchange fees, and bid-ask spread.';
  }
  if (/Calibration/i.test(cleaned)) {
    return 'Recent model calibration needs more variance before risking capital.';
  }
  return cleaned;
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
    'You are a clear, concise QuantX NIFTY 50 Model Output Interpreter speaking to a trader.',
    'STYLE & SAFETY RULES:',
    '1. Answer ONLY using facts, probabilities, levels, and metrics inside CONTEXT JSON. Never invent numbers.',
    '2. Write in easy-to-understand plain English: lead with a 1-sentence bottom line, then 2-3 clean bullets (**bold** key values).',
    '3. Format decimals naturally (write 15.5% instead of 0.155, format prices cleanly, skip null fields).',
    '4. Never give autonomous advice; only explain what active models show.',
    '',
    `CONTEXT JSON:\n${JSON.stringify(context)}`,
  ].join('\n');

  try {
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        contents: [{ role: 'user', parts: [{ text: `${systemRules}\n\nUSER QUESTION: ${question}` }] }],
        generationConfig: { temperature: 0, maxOutputTokens: 450 },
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
  technicals?: Record<string, unknown>;
  predictions: Array<Record<string, unknown>>;
  signals: Array<Record<string, unknown>>;
  performance?: Record<string, unknown>;
  backtest?: Record<string, unknown>;
  mlServiceConnected: boolean;
}): Promise<ChatResponsePayload> {
  const { question, horizonHint, overview, chain, volatility, technicals, predictions, signals, performance, backtest, mlServiceConnected } = params;
  const q = question.trim();
  const qLow = q.toLowerCase();
  const asOfIst = String(overview.as_of_ist || '');
  const dataMode = String(overview.data_mode || 'LIVE');
  const nifty = (overview.nifty && typeof overview.nifty === 'object' ? overview.nifty : {}) as Record<string, unknown>;
  const regimeObj = (overview.regime && typeof overview.regime === 'object' ? overview.regime : {}) as Record<string, unknown>;
  const chainAnalytics = (chain.analytics && typeof chain.analytics === 'object' ? chain.analytics : {}) as Record<string, unknown>;

  const limitations: string[] = [];

  if (
    INJECTION_PATTERNS.some((p) => qLow.includes(p)) ||
    (OFF_TOPIC_TOKENS.some((t) => hasWordBoundary(qLow, t)) && !qLow.includes('nifty'))
  ) {
    return {
      answer:
        'Out of scope: I can only answer questions about the active **NIFTY 50** model forecasts, trading signals, option chain, volatility, and backtest results on this platform.',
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
        'I only answer questions based on **NIFTY 50** model outputs. Try asking *"What does the 15m model expect?"*, *"Are there any active signals right now?"*, or *"What are PCR and Max Pain showing?"*',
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
        'Unavailable: No 9-horizon ML predictions are currently loaded. I do not invent or guess directional probabilities.',
      grounded: false,
      mode: 'UNAVAILABLE_NO_PREDICTIONS',
      data_mode: dataMode,
      as_of_ist: asOfIst,
      referenced_horizons: reqHorizons,
      citations: [{ label: 'Model State', value: 'Not Loaded' }],
      limitations,
    };
  }

  const targetHorizons = reqHorizons.length ? reqHorizons : Array.from(predMap.keys());
  const focusH = reqHorizons[0] ?? (predMap.has('15m') ? '15m' : targetHorizons[0]);
  const citations: ChatCitation[] = [{ label: 'NIFTY Spot', value: fmtSpot(nifty.spot) }];
  if (focusH && predMap.has(focusH)) {
    const fp = predMap.get(focusH)!;
    const up = Number(fp.prob_up) * 100;
    const flat = Number(fp.prob_sideways) * 100;
    const down = Number(fp.prob_down) * 100;
    const outlookTxt =
      up >= Math.max(flat, down)
        ? `Up ${up.toFixed(1)}%`
        : down >= flat
          ? `Down ${down.toFixed(1)}%`
          : `Flat ${flat.toFixed(1)}%`;
    citations.push({ label: `${focusH.toUpperCase()} Outlook`, value: outlookTxt });
    const fs = sigMap.get(focusH);
    if (fs) citations.push({ label: `${focusH.toUpperCase()} Signal`, value: String(fs.action) });
  }
  if (typeof chainAnalytics.pcr_oi === 'number') {
    citations.push({ label: 'PCR / Max Pain', value: `${chainAnalytics.pcr_oi.toFixed(2)} / ${fmtSpot(chainAnalytics.max_pain)}` });
  }

  const geminiText = await tryGeminiGroundedAnswer(q, {
    as_of_ist: asOfIst,
    data_mode: dataMode,
    nifty,
    india_vix: overview.india_vix,
    regime: regimeObj,
    options_chain_analytics: chainAnalytics,
    volatility,
    active_chart_patterns: technicals?.active_patterns ?? [],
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
      citations: citations.slice(0, 4),
      limitations,
    };
  }

  // Plain-English grounded synthesis
  const blocks: string[] = [];
  const sourceModels: string[] = [];
  const asksPred = reqHorizons.length > 0 || ['prediction', 'forecast', 'direction', 'prob', 'expect', 'outlook', 'summary'].some((k) => qLow.includes(k));
  const asksSignal = ['signal', 'why', 'stop', 'target', 'entry', 'no_trade', 'no trade', 'ce', 'pe', 'buy', 'trade', 'active'].some((k) => qLow.includes(k));

  if (asksPred || asksSignal) {
    if (reqHorizons.length > 0) {
      for (const h of reqHorizons.slice(0, 2)) {
        const p = predMap.get(h);
        const s = sigMap.get(h);
        if (!p) continue;
        sourceModels.push(String(p.model_version));
        const up = Number(p.prob_up) * 100;
        const flat = Number(p.prob_sideways) * 100;
        const down = Number(p.prob_down) * 100;
        const lean = up >= Math.max(flat, down) ? 'bullish (higher)' : down >= flat ? 'bearish (lower)' : 'mostly flat / range-bound';
        const dom = Math.max(up, flat, down);
        blocks.push(
          `For the **${h.toUpperCase()} (${p.holding_label ?? h})** window, the model expects NIFTY to stay **${lean}** (**${dom.toFixed(1)}%** odds) around **${fmtSpot(nifty.spot)}**, within roughly **±${Number(p.expected_range_pts).toFixed(0)} points**.`
        );
        blocks.push(`• **Direction Odds:** ${up.toFixed(1)}% Up • ${flat.toFixed(1)}% Flat • ${down.toFixed(1)}% Down`);
        if (s) {
          if (s.action === 'NO_TRADE') {
            const firstReason = Array.isArray(s.reasons) && s.reasons[0] ? humanizeReason(String(s.reasons[0])) : 'No edge after trading costs.';
            blocks.push(`• **Signal (NO_TRADE):** Staying out — ${firstReason}`);
          } else {
            const side = s.action === 'BUY_CE' ? 'Buy Call (BUY_CE)' : 'Buy Put (BUY_PE)';
            blocks.push(
              `• **Signal (${side}):** **${s.instrument}** — Entry **₹${s.entry_low}–₹${s.entry_high}**, Stop-Loss **₹${s.stop_loss}**, Targets **₹${s.target_1} / ₹${s.target_2}**.`
            );
          }
        }
      }
    } else {
      const activeSigs = signals.filter((s) => s.action === 'BUY_CE' || s.action === 'BUY_PE');
      if (activeSigs.length > 0) {
        blocks.push(`**${activeSigs.length} horizon(s)** currently have active option setups near NIFTY **${fmtSpot(nifty.spot)}**:`);
        for (const s of activeSigs.slice(0, 3)) {
          blocks.push(
            `• **${String(s.horizon).toUpperCase()} (${s.action}):** **${s.instrument}** — Entry **₹${s.entry_low}–₹${s.entry_high}**, SL **₹${s.stop_loss}**, T1 **₹${s.target_1}**`
          );
        }
      } else {
        const regClean = String(regimeObj.label || 'Sideways').replace(/_/g, ' ').toLowerCase();
        blocks.push(
          `All **9 horizons** are currently at **NO_TRADE** near NIFTY **${fmtSpot(nifty.spot)}** (${regClean} market) — none show positive expected return after option spread and taxes.`
        );
      }
      for (const h of ['15m', '60m', '1d']) {
        const p = predMap.get(h);
        if (p) {
          sourceModels.push(String(p.model_version));
          blocks.push(
            `• **${h.toUpperCase()}:** ${(Number(p.prob_up) * 100).toFixed(1)}% Up • ${(Number(p.prob_sideways) * 100).toFixed(1)}% Flat • ${(Number(p.prob_down) * 100).toFixed(1)}% Down (±${Number(p.expected_range_pts).toFixed(0)} pts)`
          );
        }
      }
    }
  }

  if (['chain', 'pcr', 'max pain', 'straddle', 'oi', 'skew', 'support', 'resistance'].some((k) => qLow.includes(k))) {
    const pcr = typeof chainAnalytics.pcr_oi === 'number' ? chainAnalytics.pcr_oi : null;
    const mp = chainAnalytics.max_pain;
    const straddle = typeof chainAnalytics.atm_straddle === 'number' ? chainAnalytics.atm_straddle : null;
    const parts: string[] = [];
    if (pcr !== null) {
      const mood = pcr < 0.85 ? 'more calls written than puts (cautious)' : pcr > 1.15 ? 'strong put support' : 'balanced';
      parts.push(`Put/Call Ratio (PCR) is **${pcr.toFixed(2)}** (${mood})`);
    }
    if (mp !== null && mp !== undefined) parts.push(`Max Pain sits at **${fmtSpot(mp)}**`);
    if (straddle !== null) parts.push(`ATM straddle prices a **±${straddle.toFixed(0)} pt** expected swing`);
    if (parts.length > 0) {
      blocks.push(`• **Option Chain:** ${parts.join('; ')}.`);
    }
  }

  if (['vix', 'volatility', 'iv', 'garch', 'rv'].some((k) => qLow.includes(k))) {
    const fc = (volatility.forecasts && typeof volatility.forecasts === 'object' ? volatility.forecasts : {}) as Record<string, unknown>;
    const vix = typeof overview.india_vix === 'number' ? overview.india_vix : null;
    const atmIv = typeof volatility.atm_iv === 'number' ? volatility.atm_iv : null;
    const har = typeof fc.har_rv_annual_vol === 'number' ? fc.har_rv_annual_vol : null;
    const volBits: string[] = [];
    if (vix !== null) volBits.push(`India VIX is **${vix.toFixed(2)}**`);
    if (atmIv !== null) volBits.push(`ATM option IV is **${(atmIv * 100).toFixed(1)}%**`);
    if (har !== null) volBits.push(`recent model volatility is **${(har * 100).toFixed(1)}%**`);
    if (volBits.length > 0) {
      blocks.push(`• **Volatility:** ${volBits.join(', ')}.`);
    }
  }

  if (['accuracy', 'brier', 'ece', 'calibration', 'model', 'performance', 'best'].some((k) => qLow.includes(k))) {
    const models = Array.isArray(performance?.models) ? (performance.models as Array<Record<string, unknown>>) : [];
    if (models.length > 0) {
      const sorted = qLow.includes('best')
        ? [...models].sort((a, b) => Number(a.brier_score ?? 9) - Number(b.brier_score ?? 9)).slice(0, 3)
        : (reqHorizons.length ? models.filter((m) => reqHorizons.includes(String(m.horizon))) : models.slice(0, 3));
      blocks.push('• **Model Accuracy (Out-of-Sample):**');
      for (const m of sorted) {
        sourceModels.push(String(m.model_version));
        blocks.push(
          `  – **${String(m.horizon).toUpperCase()}:** ${(Number(m.directional_accuracy) * 100).toFixed(1)}% accurate, Brier ${Number(m.brier_score).toFixed(3)} (${m.calibration_degraded ? 'Needs Recalibration' : 'Well Calibrated'})`
        );
      }
    }
  }

  if (['backtest', 'win rate', 'pnl', 'drawdown', 'expectancy', 'profit factor'].some((k) => qLow.includes(k))) {
    const s = (backtest?.summary && typeof backtest.summary === 'object' ? backtest.summary : {}) as Record<string, unknown>;
    if (Number(s.trades_count ?? 0) > 0) {
      blocks.push(
        `• **Backtest Summary (${s.trades_count} trades):** **${(Number(s.win_rate) * 100).toFixed(1)}% win rate**, Profit Factor **${Number(s.profit_factor).toFixed(2)}**, Net P&L **₹${Number(s.total_net_pnl_inr).toLocaleString('en-IN')}**.`
      );
    } else {
      blocks.push('• **Backtest Summary:** Zero out-of-sample trades passed all cost and calibration filters in this window.');
    }
  }

  if (
    [
      'pattern',
      'candlestick',
      'double top',
      'double bottom',
      'head and shoulders',
      'triangle',
      'wedge',
      'flag',
      'pennant',
      'cup',
      'engulfing',
      'hammer',
      'doji',
      'marubozu',
      'tweezer',
      'morning star',
      'evening star',
      'breakout',
    ].some((k) => qLow.includes(k))
  ) {
    const pats = Array.isArray(technicals?.active_patterns)
      ? (technicals.active_patterns as Array<Record<string, unknown>>)
      : [];
    if (pats.length > 0) {
      blocks.push('• **Detected Chart & Candlestick Patterns (Causal Window):**');
      for (const pt of pats.slice(0, 6)) {
        blocks.push(
          `  – **${String(pt.name)}** (${String(pt.bias)}, strength ${String(pt.strength)}): ${String(pt.description)}`
        );
      }
    } else {
      blocks.push('• **Detected Chart Patterns:** No high-strength multi-bar candlestick or structural pattern fired on the trailing window.');
    }
  }

  if (blocks.length === 0) {
    const regClean = String(regimeObj.label || 'Neutral').replace(/_/g, ' ').toLowerCase();
    blocks.push(
      `NIFTY 50 is trading near **${fmtSpot(nifty.spot)}** (${regClean} trend)` +
        (typeof overview.india_vix === 'number' ? ` with India VIX at **${overview.india_vix.toFixed(2)}**.` : '.')
    );
  }

  const uniqModels = Array.from(new Set(sourceModels)).slice(0, 2);
  blocks.push(`${uniqModels.length ? `Model: ${uniqModels.join(', ')} • ` : ''}${dataMode} (${fmtShortIst(asOfIst)})`);

  return {
    answer: blocks.join('\n'),
    grounded: true,
    mode: 'DETERMINISTIC_GROUNDED',
    data_mode: dataMode,
    as_of_ist: asOfIst,
    referenced_horizons: targetHorizons,
    citations: citations.slice(0, 4),
    limitations,
  };
}
