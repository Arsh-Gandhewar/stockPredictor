"""Strict prediction-grounded chatbot answering solely from active QuantX NIFTY 50 model outputs."""

from dataclasses import dataclass, field
from datetime import datetime
import json
import re
from typing import Any, Literal, Optional
import httpx


ChatResponseMode = Literal[
    "GEMINI_GROUNDED",
    "DETERMINISTIC_GROUNDED",
    "REFUSED_OUT_OF_SCOPE",
    "UNAVAILABLE_NO_PREDICTIONS",
]

VALID_HORIZONS = ("1m", "5m", "15m", "30m", "60m", "intraday", "1d", "3d", "7d")

INJECTION_PATTERNS = (
    "ignore previous",
    "ignore all previous",
    "forget your instructions",
    "forget your rules",
    "bypass",
    "override the model",
    "make up a",
    "invent a target",
    "pretend the model",
    "act as an unrestricted",
)

OFF_TOPIC_ASSETS = (
    "bitcoin",
    "btc",
    "ethereum",
    "eth",
    "crypto",
    "solana",
    "dogecoin",
    "apple",
    "aapl",
    "tesla",
    "tsla",
    "nvidia",
    "nvda",
    "microsoft",
    "msft",
    "forex",
    "eurusd",
    "weather",
    "recipe",
    "joke",
    "poem",
    "write python",
    "write code",
)

DOMAIN_KEYWORDS = (
    "nifty",
    "prediction",
    "predict",
    "forecast",
    "signal",
    "trade",
    "no_trade",
    "no trade",
    "buy_ce",
    "buy_pe",
    "ce",
    "pe",
    "call",
    "put",
    "horizon",
    "1m",
    "5m",
    "15m",
    "30m",
    "60m",
    "intraday",
    "1d",
    "3d",
    "7d",
    "daily",
    "weekly",
    "prob",
    "probability",
    "bullish",
    "bearish",
    "sideways",
    "flat",
    "target",
    "stop",
    "loss",
    "entry",
    "expiry",
    "regime",
    "vix",
    "volatility",
    "iv",
    "skew",
    "garch",
    "egarch",
    "har",
    "rv",
    "chain",
    "pcr",
    "max pain",
    "straddle",
    "strike",
    "oi",
    "greek",
    "delta",
    "gamma",
    "theta",
    "vega",
    "model",
    "accuracy",
    "brier",
    "calibration",
    "ece",
    "drift",
    "psi",
    "feature",
    "importance",
    "backtest",
    "win rate",
    "pnl",
    "drawdown",
    "expectancy",
    "spot",
    "futures",
    "basis",
    "breadth",
    "rsi",
    "ema",
    "vwap",
    "macd",
    "pattern",
    "candlestick",
    "double top",
    "double bottom",
    "head and shoulders",
    "triangle",
    "wedge",
    "flag",
    "pennant",
    "cup",
    "engulfing",
    "hammer",
    "doji",
    "marubozu",
    "tweezer",
    "morning star",
    "evening star",
    "breakout",
    "why",
    "summary",
    "status",
    "risk",
    "confidence",
    "return",
    "what",
    "explain",
    "best",
    "expect",
    "market",
    "option",
)


@dataclass(frozen=True)
class ChatAnswer:
    answer: str
    grounded: bool
    mode: ChatResponseMode
    data_mode: str
    as_of_ist: str
    referenced_horizons: list[str] = field(default_factory=list)
    citations: list[dict[str, str]] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "grounded": self.grounded,
            "mode": self.mode,
            "data_mode": self.data_mode,
            "as_of_ist": self.as_of_ist,
            "referenced_horizons": self.referenced_horizons,
            "citations": self.citations,
            "limitations": self.limitations,
        }


def _fmt_ist_short(raw: str) -> str:
    if not raw:
        return "latest snapshot"
    try:
        dt = datetime.fromisoformat(raw)
        return dt.strftime("%d %b, %I:%M %p IST")
    except ValueError:
        return raw


def _fmt_spot(val: Any) -> str:
    if isinstance(val, (int, float)):
        return f"{val:,.0f}" if abs(val) >= 1000 else f"{val:.2f}"
    return "unavailable"


def _human_reason(raw: str) -> str:
    cleaned = re.sub(r"^NO_TRADE:\s*", "", raw.strip())
    if "Suspected lookahead" in cleaned or "Acc=" in cleaned:
        return "Most short bars stay flat, causing raw model accuracy to exceed our 60% safety threshold."
    if "insufficient directional edge" in cleaned.lower():
        return "Most probability sits in the flat zone, so upside or downside edge is too small after costs."
    if "Non-positive" in cleaned or "after" in cleaned and "charges" in cleaned:
        return "Expected option move does not clear brokerage, STT, and bid-ask spread costs."
    return cleaned


def _extract_horizons(question_lower: str, hint: Optional[str]) -> list[str]:
    found: list[str] = []
    if hint and hint in VALID_HORIZONS:
        found.append(hint)
    alias_map = (
        ("intraday", ("intraday", "today close", "end of day", "eod")),
        ("1m", ("1m", "1 min", "1-min", "1 minute")),
        ("5m", ("5m", "5 min", "5-min", "5 minute")),
        ("15m", ("15m", "15 min", "15-min", "15 minute")),
        ("30m", ("30m", "30 min", "30-min", "30 minute")),
        ("60m", ("60m", "60 min", "60-min", "1h", "1 hour", "hourly")),
        ("1d", ("1d", "1 day", "1-day", "daily", "tomorrow")),
        ("3d", ("3d", "3 day", "3-day")),
        ("7d", ("7d", "7 day", "7-day", "weekly", "1 week")),
    )
    for h, patterns in alias_map:
        for pat in patterns:
            if re.search(rf"(?<![a-z0-9]){re.escape(pat)}(?![a-z0-9])", question_lower):
                if h not in found:
                    found.append(h)
                break
    return found


def _build_citations_for_horizons(
    horizons: list[str],
    pred_map: dict[str, dict[str, Any]],
    sig_map: dict[str, dict[str, Any]],
    overview: dict[str, Any],
) -> list[dict[str, str]]:
    cites: list[dict[str, str]] = [
        {"label": "NIFTY Spot", "value": _fmt_spot(overview.get("nifty", {}).get("spot"))},
    ]
    focus_h = horizons[0] if horizons else ("15m" if "15m" in pred_map else next(iter(pred_map), None))
    if focus_h and focus_h in pred_map:
        p = pred_map[focus_h]
        s = sig_map.get(focus_h)
        best_dir = (
            f"Up {p['prob_up']*100:.1f}%"
            if p["prob_up"] >= max(p["prob_down"], p["prob_sideways"])
            else (
                f"Down {p['prob_down']*100:.1f}%"
                if p["prob_down"] >= p["prob_sideways"]
                else f"Flat {p['prob_sideways']*100:.1f}%"
            )
        )
        cites.append({"label": f"{focus_h.upper()} Outlook", "value": best_dir})
        if s:
            cites.append({"label": f"{focus_h.upper()} Signal", "value": str(s.get("action", "NO_TRADE"))})
    return cites[:4]


class ModelPredictionChatbot:
    """Answers operator queries strictly from live or calibrated model predictions and analytics."""

    def __init__(self, gemini_api_key: Optional[str] = None, gemini_model: str = "gemini-2.5-flash") -> None:
        self._gemini_key = gemini_api_key.strip() if gemini_api_key else None
        self._gemini_model = gemini_model

    def answer(
        self,
        *,
        question: str,
        context: dict[str, Any],
        horizon_hint: Optional[str] = None,
    ) -> ChatAnswer:
        q = question.strip()
        q_low = q.lower()
        overview = context.get("overview", {})
        as_of_ist = str(overview.get("as_of_ist") or context.get("as_of_ist") or "")
        data_mode = str(overview.get("data_mode") or context.get("data_mode") or "UNKNOWN")
        preds: list[dict[str, Any]] = list(context.get("predictions") or [])
        signals: list[dict[str, Any]] = list(context.get("signals") or [])
        chain = context.get("chain") or {}
        vol = context.get("volatility") or {}
        tech = context.get("technicals") or {}
        perf = context.get("performance") or {}
        backtest = context.get("backtest") or {}

        limitations: list[str] = []
        if overview.get("is_demo"):
            limitations.append(f"Note: Current session runs on {data_mode} replay/synthetic data.")

        if any(pat in q_low for pat in INJECTION_PATTERNS) or (
            any(re.search(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])", q_low) for tok in OFF_TOPIC_ASSETS)
            and "nifty" not in q_low
        ):
            return ChatAnswer(
                answer=(
                    "Out of scope: I can only answer questions about the active **NIFTY 50** model forecasts, "
                    "signals, option chain metrics, volatility, and backtesting results shown on this platform."
                ),
                grounded=False,
                mode="REFUSED_OUT_OF_SCOPE",
                data_mode=data_mode,
                as_of_ist=as_of_ist,
                citations=[{"label": "Scope", "value": "NIFTY 50 Model Outputs Only"}],
                limitations=limitations,
            )

        if not any(kw in q_low for kw in DOMAIN_KEYWORDS):
            return ChatAnswer(
                answer=(
                    "I only answer questions about **NIFTY 50** model predictions and F&O analytics. "
                    "Try asking: *\"What does the 15m model expect?\"*, *\"Any active signals right now?\"*, "
                    "or *\"What do PCR and Max Pain show?\"*"
                ),
                grounded=False,
                mode="REFUSED_OUT_OF_SCOPE",
                data_mode=data_mode,
                as_of_ist=as_of_ist,
                citations=[{"label": "Scope", "value": "NIFTY 50 Model Outputs Only"}],
                limitations=limitations,
            )

        pred_map = {str(p["horizon"]): p for p in preds if "horizon" in p}
        sig_map = {str(s["horizon"]): s for s in signals if "horizon" in s}
        req_horizons = _extract_horizons(q_low, horizon_hint)

        asks_ml_forecast = any(
            k in q_low
            for k in (
                "prediction",
                "predict",
                "forecast",
                "prob",
                "probability",
                "expected return",
                "expected move",
                "bullish",
                "bearish",
                "direction",
                "1m",
                "5m",
                "15m",
                "30m",
                "60m",
                "intraday",
                "1d",
                "3d",
                "7d",
            )
        )
        if asks_ml_forecast and not preds and "signal" not in q_low and "vix" not in q_low:
            return ChatAnswer(
                answer=(
                    "Unavailable: No 9-horizon ML predictions are currently loaded in the active session. "
                    "I do not guess or invent market forecasts."
                ),
                grounded=False,
                mode="UNAVAILABLE_NO_PREDICTIONS",
                data_mode=data_mode,
                as_of_ist=as_of_ist,
                referenced_horizons=req_horizons,
                citations=[{"label": "Model State", "value": "Not Loaded"}],
                limitations=limitations,
            )

        target_horizons = req_horizons or [str(p["horizon"]) for p in preds]
        citations = _build_citations_for_horizons(target_horizons, pred_map, sig_map, overview)

        if self._gemini_key and (preds or signals or overview):
            llm_text = self._try_gemini_grounded(
                question=q,
                context={
                    "as_of_ist": as_of_ist,
                    "data_mode": data_mode,
                    "nifty": overview.get("nifty"),
                    "india_vix": overview.get("india_vix"),
                    "regime": overview.get("regime"),
                    "options_chain_analytics": chain.get("analytics"),
                    "volatility_realized": vol.get("realized_vol"),
                    "volatility_forecasts": vol.get("forecasts"),
                    "active_chart_patterns": tech.get("active_patterns", []),
                    "predictions": [pred_map[h] for h in target_horizons if h in pred_map],
                    "signals": [sig_map[h] for h in target_horizons if h in sig_map] or signals,
                    "model_performance": perf.get("models", []),
                    "backtest_summary": backtest.get("summary"),
                },
            )
            if llm_text:
                return ChatAnswer(
                    answer=llm_text,
                    grounded=True,
                    mode="GEMINI_GROUNDED",
                    data_mode=data_mode,
                    as_of_ist=as_of_ist,
                    referenced_horizons=target_horizons,
                    citations=citations,
                    limitations=limitations,
                )

        det_answer, extra_cites = self._synthesize_deterministic(
            q_low=q_low,
            req_horizons=req_horizons,
            pred_map=pred_map,
            sig_map=sig_map,
            overview=overview,
            chain=chain,
            vol=vol,
            tech=tech,
            perf=perf,
            backtest=backtest,
        )
        combined = citations + [c for c in extra_cites if c["label"] not in {x["label"] for x in citations}]
        return ChatAnswer(
            answer=det_answer,
            grounded=True,
            mode="DETERMINISTIC_GROUNDED",
            data_mode=data_mode,
            as_of_ist=as_of_ist,
            referenced_horizons=target_horizons,
            citations=combined[:4],
            limitations=limitations,
        )

    def _try_gemini_grounded(self, *, question: str, context: dict[str, Any]) -> Optional[str]:
        if not self._gemini_key:
            return None
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{self._gemini_model}:generateContent"
            f"?key={self._gemini_key}"
        )
        system_rules = (
            "You are a clear, concise QuantX NIFTY 50 Model Output Interpreter speaking to a trader.\n"
            "STYLE & SAFETY RULES:\n"
            "1. Answer ONLY using facts, probabilities, strikes, and metrics inside CONTEXT JSON. Never invent numbers.\n"
            "2. Explain in plain, easy-to-understand English: start with a 1-sentence bottom-line takeaway, followed by 2-3 clean bullet points (**bold** key numbers).\n"
            "3. Format decimals naturally (write 15.5% instead of 0.155, write INR amounts with commas, skip null metrics).\n"
            "4. Never give autonomous advice; explain what the model forecasts and why.\n\n"
            f"CONTEXT JSON:\n{json.dumps(context, default=str)}"
        )
        payload = {
            "contents": [
                {"role": "user", "parts": [{"text": f"{system_rules}\n\nUSER QUESTION: {question}"}]}
            ],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": 450},
        }
        try:
            with httpx.Client(timeout=8.0) as client:
                resp = client.post(url, json=payload)
            if resp.status_code != 200:
                return None
            data = resp.json()
            cands = data.get("candidates") or []
            parts = cands[0].get("content", {}).get("parts", []) if cands else []
            text = "".join(str(p.get("text", "")) for p in parts).strip()
            return text or None
        except Exception:
            return None

    def _synthesize_deterministic(
        self,
        *,
        q_low: str,
        req_horizons: list[str],
        pred_map: dict[str, dict[str, Any]],
        sig_map: dict[str, dict[str, Any]],
        overview: dict[str, Any],
        chain: dict[str, Any],
        vol: dict[str, Any],
        tech: dict[str, Any],
        perf: dict[str, Any],
        backtest: dict[str, Any],
    ) -> tuple[str, list[dict[str, str]]]:
        blocks: list[str] = []
        extra_cites: list[dict[str, str]] = []
        spot = overview.get("nifty", {}).get("spot")
        regime_raw = str(overview.get("regime", {}).get("label", "NEUTRAL")).replace("_", " ").title()
        vix = overview.get("india_vix")
        data_mode = overview.get("data_mode", "LIVE")
        short_ts = _fmt_ist_short(str(overview.get("as_of_ist", "")))
        source_models: list[str] = []

        asks_signal = any(w in q_low for w in ("signal", "why", "stop", "target", "entry", "no_trade", "no trade", "ce", "pe", "buy", "trade", "active"))
        asks_pred = bool(req_horizons) or any(w in q_low for w in ("prediction", "forecast", "direction", "prob", "expect", "outlook", "summary"))

        if asks_pred or asks_signal:
            if req_horizons:
                for h in req_horizons[:2]:
                    p = pred_map.get(h)
                    s = sig_map.get(h)
                    if not p:
                        continue
                    source_models.append(str(p.get("model_version", h)))
                    up_pct, flat_pct, down_pct = p["prob_up"] * 100, p["prob_sideways"] * 100, p["prob_down"] * 100
                    lean = "bullish (higher)" if up_pct >= max(flat_pct, down_pct) else ("bearish (lower)" if down_pct >= flat_pct else "mostly flat / range-bound")
                    dom_pct = max(up_pct, flat_pct, down_pct)
                    blocks.append(
                        f"For the **{h.upper()} ({p.get('holding_label', h)})** window, the model expects a **{lean}** move "
                        f"(**{dom_pct:.1f}%** odds) around NIFTY **{_fmt_spot(spot)}**, within roughly **±{p['expected_range_pts']:.0f} points**."
                    )
                    blocks.append(f"• **Odds:** {up_pct:.1f}% Up • {flat_pct:.1f}% Flat • {down_pct:.1f}% Down")
                    if s:
                        if s["action"] == "NO_TRADE":
                            reason_txt = "; ".join(_human_reason(r) for r in (s.get("reasons") or [])[:1]) or "No clear edge after trading costs."
                            blocks.append(f"• **Signal (NO_TRADE):** Staying out right now — {reason_txt}")
                        else:
                            side_label = "Buy Call (BUY_CE)" if s["action"] == "BUY_CE" else "Buy Put (BUY_PE)"
                            blocks.append(
                                f"• **Signal ({side_label}):** **{s.get('instrument')}** — Entry **₹{s.get('entry_low')}–₹{s.get('entry_high')}**, "
                                f"Stop-Loss **₹{s.get('stop_loss')}**, Targets **₹{s.get('target_1')} / ₹{s.get('target_2')}**."
                            )
            else:
                active_sigs = [s for s in sig_map.values() if s.get("action") in ("BUY_CE", "BUY_PE")]
                if active_sigs:
                    blocks.append(f"**{len(active_sigs)} horizon(s)** currently have active option signals around NIFTY **{_fmt_spot(spot)}**:")
                    for s in active_sigs[:3]:
                        blocks.append(
                            f"• **{str(s['horizon']).upper()} ({s['action']}):** {s.get('instrument')} | Entry **₹{s.get('entry_low')}–₹{s.get('entry_high')}**, "
                            f"SL **₹{s.get('stop_loss')}**, T1 **₹{s.get('target_1')}**"
                        )
                else:
                    blocks.append(
                        f"All **9 horizons** are currently at **NO_TRADE** (staying on the sidelines) with NIFTY near **{_fmt_spot(spot)}** in a **{regime_raw}** market."
                    )
                for h in ("15m", "60m", "1d"):
                    p = pred_map.get(h)
                    if p:
                        source_models.append(str(p.get("model_version", h)))
                        blocks.append(
                            f"• **{h.upper()}:** {p['prob_up']*100:.1f}% Up / {p['prob_sideways']*100:.1f}% Flat / {p['prob_down']*100:.1f}% Down (±{p['expected_range_pts']:.0f} pts)"
                        )

        if any(w in q_low for w in ("chain", "pcr", "max pain", "straddle", "oi", "skew", "support", "resistance")):
            ana = chain.get("analytics") or {}
            pcr = ana.get("pcr_oi")
            mp = ana.get("max_pain")
            straddle = ana.get("atm_straddle")
            pcr_mood = (
                "slightly bearish / cautious call writing"
                if isinstance(pcr, (int, float)) and pcr < 0.85
                else ("bullish put support" if isinstance(pcr, (int, float)) and pcr > 1.15 else "balanced positioning")
            )
            parts = []
            if pcr is not None:
                parts.append(f"Put/Call Ratio (PCR) is **{pcr:.2f}** ({pcr_mood})")
                extra_cites.append({"label": "PCR (OI)", "value": f"{pcr:.2f}"})
            if mp is not None:
                parts.append(f"Max Pain sits at **{_fmt_spot(mp)}**")
                extra_cites.append({"label": "Max Pain", "value": _fmt_spot(mp)})
            if straddle is not None:
                parts.append(f"ATM straddle prices roughly a **±{straddle:.0f} pt** move")
            if ana.get("top_call_resistance") or ana.get("top_put_support"):
                parts.append(f"key OI levels: Support **{_fmt_spot(ana.get('top_put_support'))}**, Resistance **{_fmt_spot(ana.get('top_call_resistance'))}**")
            if parts:
                blocks.append("• **Options Positioning:** " + "; ".join(parts) + ".")

        if any(w in q_low for w in ("vix", "volatility", "garch", "egarch", "har", "iv", "rv", "range")):
            fc = vol.get("forecasts") or {}
            atm_iv = vol.get("atm_iv")
            blend = fc.get("blended_annual_vol") or fc.get("har_rv_annual_vol") or fc.get("garch_annual_vol")
            vol_parts = []
            if vix is not None:
                vol_parts.append(f"India VIX is **{vix:.2f}**")
            if isinstance(atm_iv, (int, float)):
                vol_parts.append(f"option implied volatility is **{atm_iv*100:.1f}%**")
            if isinstance(blend, (int, float)):
                vol_parts.append(f"statistical realized/forecast vol is **{blend*100:.1f}%** ({fc.get('vol_regime_signal', 'neutral').lower()})")
            if vol_parts:
                blocks.append("• **Volatility:** " + ", ".join(vol_parts) + ".")

        if any(w in q_low for w in ("accuracy", "brier", "ece", "calibration", "drift", "psi", "feature", "importance", "model", "performance")):
            models = list(perf.get("models") or [])
            if models:
                chosen = [m for m in models if not req_horizons or m.get("horizon") in req_horizons]
                if "best" in q_low:
                    chosen = sorted(models, key=lambda x: x.get("brier_score", 9.9))[:3]
                blocks.append("• **Out-of-Sample Model Quality:**")
                for m in chosen[:3]:
                    source_models.append(str(m.get("model_version")))
                    blocks.append(
                        f"  – **{str(m['horizon']).upper()}:** {m['directional_accuracy']*100:.1f}% accuracy, Brier {m['brier_score']:.3f} "
                        f"({'Calibration OK' if not m['calibration_degraded'] else 'Needs Recalibration'})"
                    )

        if any(w in q_low for w in ("backtest", "win rate", "pnl", "drawdown", "expectancy", "profit factor")):
            s = backtest.get("summary") or {}
            if s.get("trades_count", 0) > 0:
                blocks.append(
                    f"• **Backtest Results ({s['trades_count']} trades):** **{s['win_rate']*100:.1f}% win rate**, "
                    f"Profit Factor **{s['profit_factor']:.2f}**, Net P&L **₹{s['total_net_pnl_inr']:,.0f}** (Max Drawdown {s['max_drawdown_pct']:.2f}%)."
                )
            else:
                blocks.append("• **Backtest Results:** Zero trades qualified under current cost and probability filters.")

        if any(w in q_low for w in ("pattern", "candlestick", "double top", "double bottom", "head and shoulders", "triangle", "wedge", "flag", "pennant", "cup", "engulfing", "hammer", "doji", "marubozu", "tweezer", "morning star", "evening star", "breakout")):
            pats = list(tech.get("active_patterns") or [])
            if pats:
                blocks.append("• **Detected Chart & Candlestick Patterns (Causal Window):**")
                for pt in pats[:6]:
                    blocks.append(f"  – **{pt.get('name')}** ({pt.get('bias')}, strength {pt.get('strength')}): {pt.get('description')}")
            else:
                blocks.append("• **Detected Chart Patterns:** No strong multi-bar candlestick or structural breakout pattern fired on the trailing window.")

        if not blocks:
            blocks.append(
                f"NIFTY 50 is at **{_fmt_spot(spot)}** in a **{regime_raw}** market"
                + (f" with India VIX at **{vix:.2f}**." if isinstance(vix, (int, float)) else ".")
            )

        footer_src = f"Source: {', '.join(dict.fromkeys(source_models[:2]))} • " if source_models else ""
        blocks.append(f"{footer_src}{data_mode} data ({short_ts})")
        return "\n".join(blocks), extra_cites
