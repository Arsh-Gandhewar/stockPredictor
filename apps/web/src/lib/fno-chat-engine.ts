export interface ChatCitation {
  label: string;
  value: string;
}

export interface ChatResponsePayload {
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
  'signals',
  'trade',
  'trading',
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
  'stop loss',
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
  'greeks',
  'delta',
  'gamma',
  'theta',
  'vega',
  'model',
  'models',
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
  'atr',
  'bollinger',
  'technical',
  'technicals',
  'indicator',
  'indicators',
  'support',
  'resistance',
  'pattern',
  'patterns',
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
  'breakdown',
  'outlook',
  'bias',
  'trend',
  'trending',
  'upside',
  'downside',
  'up or down',
  'go up',
  'go down',
  'going up',
  'going down',
  'move up',
  'move down',
  'market',
  'option',
  'options',
  'index',
  'setup',
  'setups',
];

function hasWordBoundary(text: string, token: string): boolean {
  const escaped = token.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  return new RegExp(`(?<![a-z0-9])${escaped}(?![a-z0-9])`, 'i').test(text);
}

function hasAnyTerm(text: string, terms: readonly string[]): boolean {
  return terms.some((t) => hasWordBoundary(text, t));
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
  if (/NO_DEMONSTRATED_SKILL|skill_verdict|NO_SKILL/i.test(cleaned)) {
    return 'This model has not yet shown reliable out-of-sample skill under testing, so it stays out of trades.';
  }
  if (/INSUFFICIENT_DATA/i.test(cleaned)) {
    return 'No matching model with enough historical data is loaded for this window.';
  }
  if (/Suspected lookahead|Acc=/i.test(cleaned)) {
    return 'Most short-term bars stayed flat, pushing raw accuracy above our 60% safety cap.';
  }
  if (/insufficient directional edge/i.test(cleaned)) {
    return 'Flat odds dominate right now, leaving too little upside or downside edge after option costs.';
  }
  if (/Non-positive|after .*charges/i.test(cleaned)) {
    return 'Expected move does not clear brokerage, STT, and bid-ask spread.';
  }
  if (/Calibration/i.test(cleaned)) {
    return 'Recent model calibration needs more variance before risking capital.';
  }
  return cleaned.replace(/NO_DEMONSTRATED_SKILL/g, 'unverified skill').replace(/skill_verdict/g, 'model reliability');
}

function isPredAvailable(p: Record<string, unknown> | undefined): boolean {
  if (!p || p.available === false) return false;
  return typeof p.prob_up === 'number' && typeof p.prob_sideways === 'number' && typeof p.prob_down === 'number';
}

const HORIZON_MINUTES: Array<[typeof VALID_HORIZONS[number], number]> = [
  ['1m', 1],
  ['5m', 5],
  ['15m', 15],
  ['30m', 30],
  ['60m', 60],
  ['intraday', 300],
  ['1d', 375],
  ['3d', 1125],
  ['7d', 1875],
];

interface CustomHorizonRequest {
  requestedLabel: string;
  nearestHorizons: string[];
}

function findBracketingHorizons(totalMinutes: number): string[] {
  if (totalMinutes <= HORIZON_MINUTES[0][1]) return [HORIZON_MINUTES[0][0]];
  const last = HORIZON_MINUTES[HORIZON_MINUTES.length - 1];
  if (totalMinutes >= last[1]) return [last[0]];
  for (let i = 0; i < HORIZON_MINUTES.length - 1; i++) {
    const [hLow, mLow] = HORIZON_MINUTES[i];
    const [hHigh, mHigh] = HORIZON_MINUTES[i + 1];
    if (Math.abs(totalMinutes - mLow) < 1e-6) return [hLow];
    if (Math.abs(totalMinutes - mHigh) < 1e-6) return [hHigh];
    if (totalMinutes > mLow && totalMinutes < mHigh) {
      return [hLow, hHigh];
    }
  }
  return ['15m'];
}

function parseHorizonQuery(
  questionLower: string,
  hint?: string | null
): {
  exactHorizons: string[];
  resolvedHorizons: string[];
  customRequests: CustomHorizonRequest[];
} {
  const exactHorizons: string[] = [];
  const customRequests: CustomHorizonRequest[] = [];
  const pushExact = (h: string) => {
    if (!exactHorizons.includes(h)) exactHorizons.push(h);
  };

  if (hint && (VALID_HORIZONS as readonly string[]).includes(hint)) {
    pushExact(hint);
  }

  const aliasMap: Array<[string, string[]]> = [
    ['intraday', ['intraday', 'today close', 'end of day', 'eod', 'today session']],
    ['1m', ['1m', '1 min', '1-min', '1 minute', 'one minute']],
    ['5m', ['5m', '5 min', '5-min', '5 minute', '5 minutes', 'five minutes']],
    ['15m', ['15m', '15 min', '15-min', '15 minute', '15 minutes']],
    ['30m', ['30m', '30 min', '30-min', '30 minute', '30 minutes', 'half hour', 'half an hour']],
    ['60m', ['60m', '60 min', '60-min', '60 minute', '60 minutes', '1h', '1 hr', '1 hour', '1-hour', 'hourly', 'next hour', 'one hour']],
    ['1d', ['1d', '1 day', '1-day', 'daily', 'tomorrow', 'next day', 'one day']],
    ['3d', ['3d', '3 day', '3-day', '3 days', 'three days']],
    ['7d', ['7d', '7 day', '7-day', '7 days', '5d', '5 day', '5 days', 'weekly', '1 week', '1-week', 'next week', 'this week']],
  ];
  for (const [h, patterns] of aliasMap) {
    if (patterns.some((p) => hasWordBoundary(questionLower, p))) {
      pushExact(h);
    }
  }

  const durationRegex = /\b(\d+(?:\.\d+)?)\s*(?:-\s*)?(m|min|mins|minute|minutes|h|hr|hrs|hour|hours|d|day|days|w|wk|wks|week|weeks)\b/gi;
  let match: RegExpExecArray | null;
  while ((match = durationRegex.exec(questionLower)) !== null) {
    const rawNum = match[1];
    const num = Number(rawNum);
    const unit = match[2].toLowerCase();
    if (!Number.isFinite(num) || num <= 0) continue;

    let label = `${rawNum}${unit}`;
    if (unit.startsWith('m')) {
      label = `${rawNum} minute${num === 1 ? '' : 's'}`;
      if (num === 1) pushExact('1m');
      else if (num === 5) pushExact('5m');
      else if (num === 15) pushExact('15m');
      else if (num === 30) pushExact('30m');
      else if (num === 60) pushExact('60m');
      else {
        customRequests.push({ requestedLabel: label, nearestHorizons: findBracketingHorizons(num) });
      }
    } else if (unit.startsWith('h')) {
      label = `${rawNum} hour${num === 1 ? '' : 's'}`;
      if (num === 1) pushExact('60m');
      else {
        customRequests.push({ requestedLabel: label, nearestHorizons: findBracketingHorizons(num * 60) });
      }
    } else if (unit.startsWith('d')) {
      label = `${rawNum} day${num === 1 ? '' : 's'}`;
      if (num === 1) pushExact('1d');
      else if (num === 3) pushExact('3d');
      else if (num === 5 || num === 7) pushExact('7d');
      else {
        customRequests.push({ requestedLabel: label, nearestHorizons: findBracketingHorizons(num * 375) });
      }
    } else if (unit.startsWith('w')) {
      label = `${rawNum} week${num === 1 ? '' : 's'}`;
      if (num === 1) pushExact('7d');
      else {
        customRequests.push({ requestedLabel: label, nearestHorizons: findBracketingHorizons(num * 1875) });
      }
    }
  }

  if (
    exactHorizons.length === 0 &&
    customRequests.length === 0 &&
    hasWordBoundary(questionLower, 'today') &&
    hasAnyTerm(questionLower, ['go', 'going', 'move', 'direction', 'expect', 'outlook', 'prediction', 'forecast', 'market', 'nifty'])
  ) {
    pushExact('intraday');
  }

  const resolvedHorizons = [...exactHorizons];
  for (const cr of customRequests) {
    for (const nh of cr.nearestHorizons) {
      if (!resolvedHorizons.includes(nh)) resolvedHorizons.push(nh);
    }
  }

  return { exactHorizons, resolvedHorizons, customRequests };
}

function fmtPriceBand(spot: unknown, rangePts: unknown): string | null {
  if (typeof spot !== 'number' || !Number.isFinite(spot) || spot <= 0) return null;
  if (typeof rangePts !== 'number' || !Number.isFinite(rangePts) || rangePts <= 0) return null;
  const lo = Math.round(spot - rangePts).toLocaleString('en-IN');
  const hi = Math.round(spot + rangePts).toLocaleString('en-IN');
  return `${lo}–${hi} (±${rangePts.toFixed(0)} pts)`;
}

const PRESCRIPTIVE_ADVICE_RE =
  /\b(buy|sell|enter\s+now|short|go\s+long|target|stop[- ]?loss|guaranteed?|sure[- ]?shot|will\s+definitely|recommend|should\s+(buy|sell|enter|exit|trade))\b/i;

const ACTIVE_TRADE_CLAIM_RE =
  /\b(take\s+a\s+(call|put)|enter\s+a\s+(call|put)|bullish\s+signal|bearish\s+signal|active\s+(call|put)|open\s+a\s+trade|trade\s+signal\s+is\s+active)\b/i;

const BULLISH_CLAIM_RE = /\b(likely\s+to\s+rise|likely\s+higher|mostly\s+bullish|strongly\s+bullish)\b/i;
const BEARISH_CLAIM_RE = /\b(likely\s+to\s+fall|likely\s+lower|mostly\s+bearish|strongly\s+bearish)\b/i;

function collectAllowedNumbers(value: unknown, out: Set<number>, allowPctScale: boolean): void {
  if (typeof value === 'number' && Number.isFinite(value)) {
    const abs = Math.abs(value);
    out.add(abs);
    out.add(Math.round(abs));
    if (allowPctScale && abs > 0 && abs <= 1) {
      out.add(Math.round(abs * 1000) / 10);
      out.add(Math.round(abs * 100));
    }
    return;
  }
  if (typeof value === 'string') {
    const cleaned = value.replace(/,/g, '');
    const matches = cleaned.match(/\d+(?:\.\d+)?/g);
    if (matches) {
      for (const m of matches) {
        const n = Number(m);
        if (Number.isFinite(n)) {
          out.add(Math.abs(n));
          out.add(Math.round(Math.abs(n)));
        }
      }
    }
    return;
  }
  if (Array.isArray(value)) {
    for (const item of value) collectAllowedNumbers(item, out, allowPctScale);
    return;
  }
  if (value && typeof value === 'object') {
    for (const v of Object.values(value as Record<string, unknown>)) {
      collectAllowedNumbers(v, out, allowPctScale);
    }
  }
}

export function validateRewrittenAnswer(
  text: string,
  factSheet: Record<string, unknown>,
  options?: { signalAction?: string; maxChars?: number; extraAllowedContext?: Record<string, unknown> }
): { ok: boolean; reason: string | null } {
  const signalAction = options?.signalAction ?? 'NO_TRADE';
  const maxChars = options?.maxChars ?? 750;
  const trimmed = text.trim();
  if (!trimmed) return { ok: false, reason: 'Empty model output' };
  if (trimmed.length > maxChars) return { ok: false, reason: `Output exceeds ${maxChars} chars` };
  if (PRESCRIPTIVE_ADVICE_RE.test(trimmed)) return { ok: false, reason: 'Contains prescriptive advice wording' };

  if (signalAction === 'NO_TRADE' && ACTIVE_TRADE_CLAIM_RE.test(trimmed)) {
    return { ok: false, reason: 'Claims active trade while signal is NO_TRADE' };
  }
  if (signalAction === 'BUY_CE' && /\b(bearish\s+signal|put\s+signal|stay\s+out)\b/i.test(trimmed)) {
    return { ok: false, reason: 'Contradicts BUY_CE signal' };
  }
  if (signalAction === 'BUY_PE' && /\b(bullish\s+signal|call\s+signal|stay\s+out)\b/i.test(trimmed)) {
    return { ok: false, reason: 'Contradicts BUY_PE signal' };
  }

  const pUp = typeof factSheet.prob_up_pct === 'number' ? factSheet.prob_up_pct : null;
  const pDown = typeof factSheet.prob_down_pct === 'number' ? factSheet.prob_down_pct : null;
  if (pUp !== null && pDown !== null) {
    if (pUp < pDown && BULLISH_CLAIM_RE.test(trimmed)) {
      return { ok: false, reason: 'Direction wording contradicts probabilities' };
    }
    if (pDown < pUp && BEARISH_CLAIM_RE.test(trimmed)) {
      return { ok: false, reason: 'Direction wording contradicts probabilities' };
    }
  }

  const allowed = new Set<number>();
  collectAllowedNumbers(factSheet, allowed, false);
  if (options?.extraAllowedContext) {
    collectAllowedNumbers(options.extraAllowedContext, allowed, true);
  }
  const stripped = trimmed.replace(/,/g, '').replace(/(^|\n)\s*\d+\.\s+/g, '$1 ');
  const foundNums = stripped.match(/\d+(?:\.\d+)?/g) ?? [];
  for (const raw of foundNums) {
    const val = Math.abs(Number(raw));
    if (!Number.isFinite(val)) continue;
    let matched = false;
    for (const a of allowed) {
      if (Math.abs(val - a) <= 0.1) {
        matched = true;
        break;
      }
    }
    if (!matched) {
      return { ok: false, reason: `Unverified number ${raw} not present in fact sheet` };
    }
  }

  return { ok: true, reason: null };
}

async function tryGeminiGroundedAnswer(
  question: string,
  context: Record<string, unknown>,
  signalAction = 'NO_TRADE'
): Promise<string | null> {
  const apiKey = (process.env.GEMINI_API_KEY || '').trim();
  if (!apiKey) return null;
  const rawModel = (process.env.GEMINI_MODEL || 'gemini-2.5-flash').trim();
  const modelName = rawModel.includes('1.5') || rawModel.includes('2.0') ? 'gemini-2.5-flash' : rawModel;
  const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(modelName)}:generateContent`;

  const systemRules = [
    'You are a clear, concise QuantX NIFTY 50 Model Output Interpreter speaking to a trader.',
    'STYLE & SAFETY RULES:',
    '1. Answer ONLY using facts, probabilities, levels, and metrics inside CONTEXT JSON. Never invent numbers.',
    '2. Write in easy-to-understand plain English: lead with a 1-sentence direct answer to the exact question, then 2-3 clean bullets (**bold** key values).',
    '3. If requested_horizon_note is present (e.g. user asked for 10 minutes), explicitly state that no standalone model exists for that exact duration and present the nearest calibrated horizons cleanly.',
    '4. Format decimals naturally (write 15.5% instead of 0.155, format prices cleanly, skip null fields).',
    '5. Never give buy/sell/target/stop-loss/guarantee advice; only explain what active models show.',
    '',
    `CONTEXT JSON:\n${JSON.stringify(context)}`,
  ].join('\n');

  try {
    const res = await fetch(url, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'x-goog-api-key': apiKey,
      },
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
    if (!txt) return null;
    const firstPred = Array.isArray(context.predictions) ? (context.predictions[0] as Record<string, unknown> | undefined) : undefined;
    const factProxy: Record<string, unknown> = {
      prob_up_pct: typeof firstPred?.prob_up === 'number' ? Math.round(firstPred.prob_up * 1000) / 10 : null,
      prob_flat_pct: typeof firstPred?.prob_sideways === 'number' ? Math.round(firstPred.prob_sideways * 1000) / 10 : null,
      prob_down_pct: typeof firstPred?.prob_down === 'number' ? Math.round(firstPred.prob_down * 1000) / 10 : null,
    };
    const check = validateRewrittenAnswer(txt, factProxy, {
      signalAction,
      maxChars: 900,
      extraAllowedContext: context,
    });
    return check.ok ? txt : null;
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
  const breadthObj = (overview.breadth && typeof overview.breadth === 'object' ? overview.breadth : {}) as Record<string, unknown>;
  const chainAnalytics = (chain.analytics && typeof chain.analytics === 'object' ? chain.analytics : {}) as Record<string, unknown>;
  const techLatest = (
    technicals?.latest && typeof technicals.latest === 'object'
      ? technicals.latest
      : overview.technicals && typeof (overview.technicals as Record<string, unknown>).latest === 'object'
        ? (overview.technicals as Record<string, unknown>).latest
        : {}
  ) as Record<string, unknown>;
  const activePatterns = Array.isArray(technicals?.active_patterns)
    ? (technicals.active_patterns as Array<Record<string, unknown>>)
    : Array.isArray((overview.technicals as Record<string, unknown> | undefined)?.active_patterns)
      ? ((overview.technicals as Record<string, unknown>).active_patterns as Array<Record<string, unknown>>)
      : [];

  const limitations: string[] = [];

  if (
    INJECTION_PATTERNS.some((p) => qLow.includes(p)) ||
    (OFF_TOPIC_TOKENS.some((t) => hasWordBoundary(qLow, t)) && !hasWordBoundary(qLow, 'nifty'))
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

  const parsedH = parseHorizonQuery(qLow, horizonHint);
  const reqHorizons = parsedH.resolvedHorizons;

  if (!hasAnyTerm(qLow, DOMAIN_KEYWORDS) && reqHorizons.length === 0) {
    return {
      answer:
        'I only answer questions based on **NIFTY 50** model outputs. Try asking *"Where will NIFTY go in the next 15m?"*, *"Are there any active signals right now?"*, or *"What are PCR and Max Pain showing?"*',
      grounded: false,
      mode: 'REFUSED_OUT_OF_SCOPE',
      data_mode: dataMode,
      as_of_ist: asOfIst,
      referenced_horizons: [],
      citations: [{ label: 'Scope', value: 'NIFTY 50 Model Outputs Only' }],
      limitations,
    };
  }

  const predMap = new Map<string, Record<string, unknown>>();
  for (const p of predictions) {
    if (typeof p.horizon === 'string') predMap.set(p.horizon, p);
  }
  const sigMap = new Map<string, Record<string, unknown>>();
  for (const s of signals) {
    if (typeof s.horizon === 'string') sigMap.set(s.horizon, s);
  }

  const asksPureMlForecast =
    reqHorizons.length > 0 ||
    hasAnyTerm(qLow, [
      'prediction',
      'predict',
      'forecast',
      'prob',
      'probability',
      'expected return',
      'expected move',
      'bullish',
      'bearish',
      'direction',
      'upside',
      'downside',
      'up or down',
      'go up',
      'go down',
    ]);

  if (!mlServiceConnected && predictions.length === 0 && asksPureMlForecast && !hasWordBoundary(qLow, 'signal')) {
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
  const customHorizonNote =
    parsedH.customRequests.length > 0
      ? parsedH.customRequests
          .map(
            (cr) =>
              `User requested "${cr.requestedLabel}". QuantX has no standalone ${cr.requestedLabel} model; closest calibrated horizons are ${cr.nearestHorizons.map((h) => h.toUpperCase()).join(' and ')}.`
          )
          .join(' ')
      : null;

  const citations: ChatCitation[] = [{ label: 'NIFTY Spot', value: fmtSpot(nifty.spot) }];
  const citeHorizons =
    parsedH.customRequests.length > 0
      ? reqHorizons.slice(0, 2)
      : [reqHorizons[0] ?? (predMap.has('15m') ? '15m' : targetHorizons[0])];
  for (const ch of citeHorizons) {
    if (!ch || !predMap.has(ch)) continue;
    const fp = predMap.get(ch)!;
    const up = Number(fp.prob_up) * 100;
    const flat = Number(fp.prob_sideways) * 100;
    const down = Number(fp.prob_down) * 100;
    const outlookTxt =
      up >= Math.max(flat, down)
        ? `Up ${up.toFixed(1)}%`
        : down >= flat
          ? `Down ${down.toFixed(1)}%`
          : `Flat ${flat.toFixed(1)}%`;
    citations.push({ label: `${ch.toUpperCase()} Outlook`, value: outlookTxt });
    if (citeHorizons.length === 1) {
      const fs = sigMap.get(ch);
      if (fs) citations.push({ label: `${ch.toUpperCase()} Signal`, value: String(fs.action) });
    }
  }
  if (typeof chainAnalytics.pcr_oi === 'number') {
    citations.push({ label: 'PCR / Max Pain', value: `${chainAnalytics.pcr_oi.toFixed(2)} / ${fmtSpot(chainAnalytics.max_pain)}` });
  }

  const primarySig = targetHorizons.length > 0 ? sigMap.get(targetHorizons[0]) : undefined;
  const primaryAction = String(primarySig?.action ?? 'NO_TRADE');
  const geminiText = await tryGeminiGroundedAnswer(
    q,
    {
      as_of_ist: asOfIst,
      data_mode: dataMode,
      requested_horizon_note: customHorizonNote,
      nifty,
      india_vix: overview.india_vix,
      regime: regimeObj,
      breadth: breadthObj,
      options_chain_analytics: chainAnalytics,
      volatility,
      technicals_latest: techLatest,
      active_chart_patterns: activePatterns,
      predictions: targetHorizons.map((h) => predMap.get(h)).filter(Boolean),
      signals: targetHorizons.map((h) => sigMap.get(h)).filter(Boolean),
      performance,
      backtest_summary: backtest?.summary,
    },
    primaryAction
  );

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
  const asksSignal = hasAnyTerm(qLow, [
    'signal',
    'signals',
    'why',
    'stop',
    'stop loss',
    'target',
    'entry',
    'no_trade',
    'no trade',
    'buy_ce',
    'buy_pe',
    'ce',
    'pe',
    'call',
    'put',
    'buy',
    'trade',
    'active',
    'setup',
    'setups',
  ]);
  const asksPred =
    reqHorizons.length > 0 ||
    hasAnyTerm(qLow, [
      'prediction',
      'predict',
      'forecast',
      'direction',
      'prob',
      'probability',
      'expect',
      'outlook',
      'summary',
      'where',
      'go',
      'going',
      'move',
      'movement',
      'heading',
      'happen',
      'next',
      'upside',
      'downside',
      'up or down',
      'go up',
      'go down',
      'going up',
      'going down',
      'move up',
      'move down',
      'higher',
      'lower',
      'rise',
      'fall',
      'rally',
      'drop',
      'crash',
      'bullish',
      'bearish',
      'sideways',
      'flat',
      'bias',
      'trend',
      'trending',
      'view',
      'nifty',
    ]);
  const asksChain = hasAnyTerm(qLow, [
    'chain',
    'pcr',
    'max pain',
    'straddle',
    'oi',
    'skew',
    'support',
    'resistance',
    'strike',
    'call',
    'put',
  ]);
  const asksVol = hasAnyTerm(qLow, ['vix', 'volatility', 'iv', 'garch', 'egarch', 'har', 'rv', 'range']);
  const asksTech = hasAnyTerm(qLow, [
    'rsi',
    'ema',
    'vwap',
    'macd',
    'atr',
    'bollinger',
    'technical',
    'technicals',
    'indicator',
    'indicators',
    'support',
    'resistance',
    'regime',
    'breadth',
    'futures',
    'basis',
  ]);
  const asksPerf = hasAnyTerm(qLow, ['accuracy', 'brier', 'ece', 'calibration', 'model', 'models', 'performance', 'best', 'drift', 'psi', 'feature', 'importance']);
  const asksBacktest = hasAnyTerm(qLow, ['backtest', 'win rate', 'pnl', 'drawdown', 'expectancy', 'profit factor']);
  const asksPatterns = hasAnyTerm(qLow, [
    'pattern',
    'patterns',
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
    'breakdown',
  ]);

  if (asksPred || asksSignal) {
    const focusPreds = (reqHorizons.length > 0 ? reqHorizons : Array.from(predMap.keys()))
      .map((h) => predMap.get(h))
      .filter(Boolean) as Array<Record<string, unknown>>;
    const anyUnverified = focusPreds.some((p) => String(p.skill_verdict || 'NO_SKILL') !== 'VERIFIED_SKILL');
    if (parsedH.customRequests.length === 0 && anyUnverified) {
      blocks.push(
        'Note on reliability: these forecasts have not yet shown reliable out-of-sample skill, so treat them as unverified reference data rather than a trade signal.'
      );
    }
    if (reqHorizons.length > 0) {
      if (parsedH.customRequests.length > 0) {
        const cr = parsedH.customRequests[0];
        blocks.push(
          `There is no standalone **${cr.requestedLabel}** model — showing the closest calibrated horizon${cr.nearestHorizons.length > 1 ? 's' : ''} (**${cr.nearestHorizons.map((h) => h.toUpperCase()).join('** and **')}**) near NIFTY **${fmtSpot(nifty.spot)}** (unverified reliability):`
        );
      }

      for (const h of reqHorizons.slice(0, 3)) {
        const p = predMap.get(h);
        const s = sigMap.get(h);
        if (!isPredAvailable(p)) {
          blocks.push(`• **NIFTY ${h.toUpperCase()} (${p?.holding_label ?? h}):** Unavailable — no matching ${h} model with sufficient data is currently loaded (spot **${fmtSpot(nifty.spot)}**).`);
          if (s) {
            blocks.push(`• **Signal (${String(s.action)}):** Staying out until a matching ${h} model is available.`);
          }
          continue;
        }
        sourceModels.push(String(p!.model_version));
        const up = Number(p!.prob_up) * 100;
        const flat = Number(p!.prob_sideways) * 100;
        const down = Number(p!.prob_down) * 100;
        const lean = up >= Math.max(flat, down) ? 'bullish (higher)' : down >= flat ? 'bearish (lower)' : 'mostly flat / range-bound';
        const dom = Math.max(up, flat, down);
        const band = fmtPriceBand(nifty.spot, Number(p!.expected_range_pts));

        if (reqHorizons.length === 1 && parsedH.customRequests.length === 0) {
          blocks.push(
            `For the **${h.toUpperCase()} (${p!.holding_label ?? h})** window, the model expects NIFTY to stay **${lean}** (**${dom.toFixed(1)}%** odds) around **${fmtSpot(nifty.spot)}**${band ? `, expected corridor **${band}**` : ''}.`
          );
          blocks.push(`• **Direction Odds:** ${up.toFixed(1)}% Up • ${flat.toFixed(1)}% Flat • ${down.toFixed(1)}% Down`);
        } else {
          blocks.push(
            `• **${h.toUpperCase()} (${p!.holding_label ?? h}):** Leans **${lean}** (**${dom.toFixed(1)}%** — ${up.toFixed(1)}% Up • ${flat.toFixed(1)}% Flat • ${down.toFixed(1)}% Down)${band ? `, corridor **${band}**` : ''}.`
          );
        }

        if (s) {
          if (s.action === 'NO_TRADE') {
            const firstReason = Array.isArray(s.reasons) && s.reasons[0] ? humanizeReason(String(s.reasons[0])) : 'No edge after trading costs.';
            blocks.push(`• **${reqHorizons.length > 1 ? `${h.toUpperCase()} ` : ''}Signal (NO_TRADE):** Staying out — ${firstReason}`);
          } else {
            const side = s.action === 'BUY_CE' ? 'Buy Call (BUY_CE)' : 'Buy Put (BUY_PE)';
            blocks.push(
              `• **${reqHorizons.length > 1 ? `${h.toUpperCase()} ` : ''}Signal (${side}):** **${s.instrument}** — Entry **₹${s.entry_low}–₹${s.entry_high}**, Stop-Loss **₹${s.stop_loss}**, Targets **₹${s.target_1} / ₹${s.target_2}**.`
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
        const reasonSample = signals
          .map((s) => (Array.isArray(s.reasons) && s.reasons[0] ? humanizeReason(String(s.reasons[0])) : ''))
          .find(Boolean);
        blocks.push(
          `All **9 horizons** are currently at **NO_TRADE** near NIFTY **${fmtSpot(nifty.spot)}** (${regClean} regime)${reasonSample && hasWordBoundary(qLow, 'why') ? ` — ${reasonSample}` : ' — none show positive expected edge after spread and taxes.'}`
        );
      }
      for (const h of ['5m', '15m', '60m', '1d']) {
        const p = predMap.get(h);
        if (!isPredAvailable(p)) {
          blocks.push(`• **${h.toUpperCase()}:** unavailable (no matching ${h} model loaded)`);
          continue;
        }
        sourceModels.push(String(p!.model_version));
        const band = fmtPriceBand(nifty.spot, Number(p!.expected_range_pts));
        blocks.push(
          `• **${h.toUpperCase()}:** ${(Number(p!.prob_up) * 100).toFixed(1)}% Up • ${(Number(p!.prob_sideways) * 100).toFixed(1)}% Flat • ${(Number(p!.prob_down) * 100).toFixed(1)}% Down${band ? ` (${band})` : ''}`
        );
      }
    }

    const regClean = String(regimeObj.label || 'Neutral').replace(/_/g, ' ').toLowerCase();
    const ctxBits: string[] = [`Regime **${regClean}**`];
    const adv = breadthObj.advancing;
    const dec = breadthObj.declining;
    const cov = breadthObj.coverage_count;
    if (
      String(breadthObj.status || '').toUpperCase() !== 'UNAVAILABLE' &&
      typeof adv === 'number' &&
      typeof dec === 'number' &&
      (adv > 0 || dec > 0 || (typeof cov === 'number' && cov > 0))
    ) {
      ctxBits.push(`Heavyweights **${adv} up / ${dec} down**`);
    }
    if (typeof overview.india_vix === 'number') {
      ctxBits.push(`India VIX **${overview.india_vix.toFixed(2)}**`);
    }
    const putSup = chainAnalytics.top_put_support;
    const callRes = chainAnalytics.top_call_resistance;
    if (typeof putSup === 'number' && typeof callRes === 'number' && putSup === callRes) {
      ctxBits.push(`OI concentrated near **${fmtSpot(putSup)}** (same strike acts as support and resistance)`);
    } else if (typeof putSup === 'number' || typeof callRes === 'number') {
      ctxBits.push(`OI Support **${fmtSpot(putSup)}** / Resistance **${fmtSpot(callRes)}**`);
    }
    if (activePatterns.length > 0) {
      ctxBits.push(`Pattern: **${String(activePatterns[0].name)}** (${String(activePatterns[0].bias)})`);
    }
    blocks.push(`• **Market Context:** ${ctxBits.join(' • ')}.`);
  }

  if (asksChain) {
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
    const putS = chainAnalytics.top_put_support;
    const callR = chainAnalytics.top_call_resistance;
    if (typeof putS === 'number' && typeof callR === 'number' && putS === callR) {
      parts.push(`OI is concentrated near **${fmtSpot(putS)}** (same strike acts as both support and resistance)`);
    } else if (typeof putS === 'number' || typeof callR === 'number') {
      parts.push(`OI Support **${fmtSpot(putS)}**, Call Resistance **${fmtSpot(callR)}**`);
    }
    if (parts.length > 0) {
      blocks.push(`• **Option Chain:** ${parts.join('; ')}.`);
    }
  }

  if (asksTech) {
    const techParts: string[] = [];
    if (typeof techLatest.rsi_14 === 'number') {
      const rsiMood = techLatest.rsi_14 > 65 ? 'strong bullish momentum' : techLatest.rsi_14 < 35 ? 'oversold / weak momentum' : 'neutral momentum';
      techParts.push(`RSI(14) **${techLatest.rsi_14.toFixed(1)}** (${rsiMood})`);
    }
    if (typeof techLatest.vwap === 'number') techParts.push(`VWAP **${fmtSpot(techLatest.vwap)}**`);
    if (typeof techLatest.ema_20 === 'number') techParts.push(`EMA20 **${fmtSpot(techLatest.ema_20)}**`);
    if (typeof techLatest.support_20 === 'number' && typeof techLatest.resistance_20 === 'number') {
      techParts.push(`Price 20-bar Support **${fmtSpot(techLatest.support_20)}** / Resistance **${fmtSpot(techLatest.resistance_20)}**`);
    }
    if (typeof nifty.futures_basis === 'number') {
      techParts.push(`Futures basis **${nifty.futures_basis >= 0 ? '+' : ''}${nifty.futures_basis.toFixed(1)} pts**`);
    }
    if (techParts.length > 0) {
      blocks.push(`• **Technicals & Levels:** ${techParts.join(' • ')}.`);
    }
  }

  if (asksVol) {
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

  if (asksPerf) {
    const models = Array.isArray(performance?.models) ? (performance.models as Array<Record<string, unknown>>) : [];
    if (models.length > 0) {
      const sorted = hasWordBoundary(qLow, 'best')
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

  if (asksBacktest) {
    const s = (backtest?.summary && typeof backtest.summary === 'object' ? backtest.summary : {}) as Record<string, unknown>;
    if (Number(s.trades_count ?? 0) > 0) {
      blocks.push(
        `• **Backtest Summary (${s.trades_count} trades):** **${(Number(s.win_rate) * 100).toFixed(1)}% win rate**, Profit Factor **${Number(s.profit_factor).toFixed(2)}**, Net P&L **₹${Number(s.total_net_pnl_inr).toLocaleString('en-IN')}**.`
      );
    } else {
      blocks.push('• **Backtest Summary:** Zero out-of-sample trades passed all cost and calibration filters in this window.');
    }
  }

  if (asksPatterns) {
    if (activePatterns.length > 0) {
      blocks.push('• **Detected Chart & Candlestick Patterns (Causal Window):**');
      for (const pt of activePatterns.slice(0, 6)) {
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

  const uniqModels = Array.from(new Set(sourceModels)).slice(0, 3);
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
