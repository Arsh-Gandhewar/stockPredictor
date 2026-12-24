"""Strict prediction-grounded chatbot answering solely from active QuantX NIFTY 50 model outputs."""

from dataclasses import dataclass, field
from datetime import datetime
import json
import re
from typing import Any, Literal, Optional
import httpx


from nifty_fno.chat.local_llm import (
    OllamaLocalRewriter,
    _plain_reliability_line,
    _plain_signal_status,
    build_fact_sheet,
    validate_rewritten_answer,
)


ChatResponseMode = Literal[
    "LOCAL_LLM",
    "GEMINI_GROUNDED",
    "DETERMINISTIC_GROUNDED",
    "REFUSED_OUT_OF_SCOPE",
    "UNAVAILABLE_NO_PREDICTIONS",
]

VALID_HORIZONS = ("1m", "5m", "15m", "30m", "60m", "intraday", "1d", "3d", "7d")

HORIZON_MINUTES: tuple[tuple[str, int], ...] = (
    ("1m", 1),
    ("5m", 5),
    ("15m", 15),
    ("30m", 30),
    ("60m", 60),
    ("intraday", 300),
    ("1d", 375),
    ("3d", 1125),
    ("7d", 1875),
)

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
    "signals",
    "trade",
    "trading",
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
    "stop loss",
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
    "greeks",
    "delta",
    "gamma",
    "theta",
    "vega",
    "model",
    "models",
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
    "atr",
    "bollinger",
    "technical",
    "technicals",
    "indicator",
    "indicators",
    "support",
    "resistance",
    "pattern",
    "patterns",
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
    "breakdown",
    "outlook",
    "bias",
    "trend",
    "trending",
    "upside",
    "downside",
    "up or down",
    "go up",
    "go down",
    "going up",
    "going down",
    "move up",
    "move down",
    "market",
    "option",
    "options",
    "index",
    "setup",
    "setups",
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
    original_answer: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "original_answer": self.original_answer,
            "grounded": self.grounded,
            "mode": self.mode,
            "data_mode": self.data_mode,
            "as_of_ist": self.as_of_ist,
            "referenced_horizons": self.referenced_horizons,
            "citations": self.citations,
            "limitations": self.limitations,
        }


def _has_word(text: str, token: str) -> bool:
    return re.search(rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])", text, re.IGNORECASE) is not None


def _has_any_term(text: str, terms: tuple[str, ...]) -> bool:
    return any(_has_word(text, t) for t in terms)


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


def _fmt_price_band(spot: Any, range_pts: Any) -> Optional[str]:
    if not isinstance(spot, (int, float)) or spot <= 0:
        return None
    if not isinstance(range_pts, (int, float)) or range_pts <= 0:
        return None
    lo = round(spot - range_pts)
    hi = round(spot + range_pts)
    return f"{lo:,}–{hi:,} (±{range_pts:.0f} pts)"


def _human_reason(raw: str) -> str:
    cleaned = re.sub(r"^NO_TRADE:\s*", "", raw.strip())
    if "NO_DEMONSTRATED_SKILL" in cleaned or "skill_verdict" in cleaned or "NO_SKILL" in cleaned:
        return "This model has not yet shown reliable out-of-sample skill under testing, so it stays out of trades."
    if "INSUFFICIENT_DATA" in cleaned:
        return "No matching model with enough historical data is loaded for this window."
    if "Suspected lookahead" in cleaned or "Acc=" in cleaned:
        return "Most short bars stay flat, causing raw model accuracy to exceed our 60% safety threshold."
    if "insufficient directional edge" in cleaned.lower():
        return "Most probability sits in the flat zone, so upside or downside edge is too small after costs."
    if "Non-positive" in cleaned or ("after" in cleaned and "charges" in cleaned):
        return "Expected option move does not clear brokerage, STT, and bid-ask spread costs."
    if "VERIFIED_SKILL" in cleaned:
        return cleaned.replace("VERIFIED_SKILL", "verified out-of-sample skill")
    return cleaned.replace("NO_DEMONSTRATED_SKILL", "unverified skill").replace("skill_verdict", "model reliability")


def _pred_is_available(p: Optional[dict[str, Any]]) -> bool:
    if not p or p.get("available") is False:
        return False
    return all(isinstance(p.get(k), (int, float)) for k in ("prob_up", "prob_sideways", "prob_down"))


def _reliability_lead_sentence(target_preds: list[dict[str, Any]], *, has_custom: bool = False) -> Optional[str]:
    """Phase 28: First sentence states reliability in plain English whenever skill is not verified."""
    if has_custom:
        return None
    if not target_preds:
        return None
    if any(str(p.get("skill_verdict", "NO_SKILL")) != "VERIFIED_SKILL" for p in target_preds):
        return "Note on reliability: these forecasts have not yet shown reliable out-of-sample skill, so treat them as unverified reference data rather than a trade signal."
    return None


def _find_bracketing_horizons(total_minutes: float) -> list[str]:
    if total_minutes <= HORIZON_MINUTES[0][1]:
        return [HORIZON_MINUTES[0][0]]
    if total_minutes >= HORIZON_MINUTES[-1][1]:
        return [HORIZON_MINUTES[-1][0]]
    for i in range(len(HORIZON_MINUTES) - 1):
        h_low, m_low = HORIZON_MINUTES[i]
        h_high, m_high = HORIZON_MINUTES[i + 1]
        if abs(total_minutes - m_low) < 1e-6:
            return [h_low]
        if abs(total_minutes - m_high) < 1e-6:
            return [h_high]
        if m_low < total_minutes < m_high:
            return [h_low, h_high]
    return ["15m"]


def _parse_horizon_query(question_lower: str, hint: Optional[str]) -> tuple[list[str], list[str], list[dict[str, Any]]]:
    exact: list[str] = []
    custom: list[dict[str, Any]] = []

    def push_exact(h: str) -> None:
        if h not in exact:
            exact.append(h)

    if hint and hint in VALID_HORIZONS:
        push_exact(hint)

    alias_map = (
        ("intraday", ("intraday", "today close", "end of day", "eod", "today session")),
        ("1m", ("1m", "1 min", "1-min", "1 minute", "one minute")),
        ("5m", ("5m", "5 min", "5-min", "5 minute", "5 minutes", "five minutes")),
        ("15m", ("15m", "15 min", "15-min", "15 minute", "15 minutes")),
        ("30m", ("30m", "30 min", "30-min", "30 minute", "30 minutes", "half hour", "half an hour")),
        ("60m", ("60m", "60 min", "60-min", "60 minute", "60 minutes", "1h", "1 hr", "1 hour", "1-hour", "hourly", "next hour", "one hour")),
        ("1d", ("1d", "1 day", "1-day", "daily", "tomorrow", "next day", "one day")),
        ("3d", ("3d", "3 day", "3-day", "3 days", "three days")),
        ("7d", ("7d", "7 day", "7-day", "7 days", "5d", "5 day", "5 days", "weekly", "1 week", "1-week", "next week", "this week")),
    )
    for h, patterns in alias_map:
        if any(_has_word(question_lower, pat) for pat in patterns):
            push_exact(h)

    dur_re = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:-\s*)?(m|min|mins|minute|minutes|h|hr|hrs|hour|hours|d|day|days|w|wk|wks|week|weeks)\b", re.IGNORECASE)
    for m in dur_re.finditer(question_lower):
        raw_num, unit = m.group(1), m.group(2).lower()
        val = float(raw_num)
        if val <= 0:
            continue
        if unit.startswith("m"):
            label = f"{raw_num} minute{'' if val == 1 else 's'}"
            if val == 1:
                push_exact("1m")
            elif val == 5:
                push_exact("5m")
            elif val == 15:
                push_exact("15m")
            elif val == 30:
                push_exact("30m")
            elif val == 60:
                push_exact("60m")
            else:
                custom.append({"requested_label": label, "nearest": _find_bracketing_horizons(val)})
        elif unit.startswith("h"):
            label = f"{raw_num} hour{'' if val == 1 else 's'}"
            if val == 1:
                push_exact("60m")
            else:
                custom.append({"requested_label": label, "nearest": _find_bracketing_horizons(val * 60)})
        elif unit.startswith("d"):
            label = f"{raw_num} day{'' if val == 1 else 's'}"
            if val == 1:
                push_exact("1d")
            elif val == 3:
                push_exact("3d")
            elif val in (5, 7):
                push_exact("7d")
            else:
                custom.append({"requested_label": label, "nearest": _find_bracketing_horizons(val * 375)})
        elif unit.startswith("w"):
            label = f"{raw_num} week{'' if val == 1 else 's'}"
            if val == 1:
                push_exact("7d")
            else:
                custom.append({"requested_label": label, "nearest": _find_bracketing_horizons(val * 1875)})

    if not exact and not custom and _has_word(question_lower, "today") and _has_any_term(
        question_lower, ("go", "going", "move", "direction", "expect", "outlook", "prediction", "forecast", "market", "nifty")
    ):
        push_exact("intraday")

    resolved = list(exact)
    for cr in custom:
        for nh in cr["nearest"]:
            if nh not in resolved:
                resolved.append(nh)
    return exact, resolved, custom


def _build_citations_for_horizons(
    horizons: list[str],
    pred_map: dict[str, dict[str, Any]],
    sig_map: dict[str, dict[str, Any]],
    overview: dict[str, Any],
    is_custom_multi: bool = False,
) -> list[dict[str, str]]:
    cites: list[dict[str, str]] = [
        {"label": "NIFTY Spot", "value": _fmt_spot(overview.get("nifty", {}).get("spot"))},
    ]
    cite_hs = horizons[:2] if is_custom_multi and horizons else [horizons[0] if horizons else ("15m" if "15m" in pred_map else next(iter(pred_map), None))]
    for focus_h in cite_hs:
        if focus_h and focus_h in pred_map:
            p = pred_map[focus_h]
            s = sig_map.get(focus_h)
            if not _pred_is_available(p):
                cites.append({"label": f"{focus_h.upper()} Outlook", "value": "Unavailable"})
            else:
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
            if len(cite_hs) == 1 and s:
                cites.append({"label": f"{focus_h.upper()} Signal", "value": str(s.get("action", "NO_TRADE"))})
    return cites[:4]


class ModelPredictionChatbot:
    """Answers operator queries strictly from live or calibrated model predictions and analytics."""

    def __init__(
        self,
        gemini_api_key: Optional[str] = None,
        gemini_model: str = "gemini-2.5-flash",
        *,
        local_llm_enabled: bool = False,
        local_llm_url: str = "http://127.0.0.1:11434",
        local_llm_model: str = "qwen3.5:4b",
        local_llm_timeout_sec: float = 10.0,
        local_llm_keep_alive: str = "10m",
        local_rewriter: Optional[OllamaLocalRewriter] = None,
    ) -> None:
        self._gemini_key = gemini_api_key.strip() if gemini_api_key else None
        self._gemini_model = gemini_model
        self._local_llm_enabled = local_llm_enabled
        if local_rewriter is not None:
            self._local_rewriter: Optional[OllamaLocalRewriter] = local_rewriter
        elif local_llm_enabled:
            self._local_rewriter = OllamaLocalRewriter(
                base_url=local_llm_url,
                model=local_llm_model,
                timeout_sec=local_llm_timeout_sec,
                keep_alive=local_llm_keep_alive,
            )
        else:
            self._local_rewriter = None

    def answer(
        self,
        *,
        question: str,
        context: dict[str, Any],
        horizon_hint: Optional[str] = None,
        use_local_llm: bool = False,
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
            any(_has_word(q_low, tok) for tok in OFF_TOPIC_ASSETS) and not _has_word(q_low, "nifty")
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

        exact_h, req_horizons, custom_requests = _parse_horizon_query(q_low, horizon_hint)
        if not _has_any_term(q_low, DOMAIN_KEYWORDS) and not req_horizons:
            return ChatAnswer(
                answer=(
                    "I only answer questions about **NIFTY 50** model predictions and F&O analytics. "
                    "Try asking: *\"Where will NIFTY go in the next 15m?\"*, *\"Any active signals right now?\"*, "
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

        asks_ml_forecast = bool(req_horizons) or _has_any_term(
            q_low,
            (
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
                "upside",
                "downside",
                "up or down",
                "go up",
                "go down",
            ),
        )
        if asks_ml_forecast and not preds and not _has_word(q_low, "signal") and not _has_word(q_low, "vix"):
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
        custom_note = (
            " ".join(
                f"User requested '{cr['requested_label']}'. QuantX has no standalone {cr['requested_label']} model; "
                f"closest calibrated horizons are {' and '.join(h.upper() for h in cr['nearest'])}."
                for cr in custom_requests
            )
            if custom_requests
            else None
        )
        citations = _build_citations_for_horizons(
            target_horizons,
            pred_map,
            sig_map,
            overview,
            is_custom_multi=bool(custom_requests),
        )

        det_answer, extra_cites = self._synthesize_deterministic(
            q_low=q_low,
            req_horizons=req_horizons,
            custom_requests=custom_requests,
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

        primary_h = target_horizons[0] if target_horizons else ("15m" if "15m" in pred_map else (next(iter(pred_map), "15m")))
        primary_pred = pred_map.get(primary_h)
        primary_sig = sig_map.get(primary_h)
        fact_sheet = build_fact_sheet(
            question=q,
            horizon=primary_h,
            prediction=primary_pred,
            signal=primary_sig,
            overview=overview,
        )

        if use_local_llm and self._local_llm_enabled and self._local_rewriter is not None and not custom_requests:
            reliability_line = _plain_reliability_line(primary_pred)
            signal_status_line = f"Signal status: {_plain_signal_status(primary_sig)}."
            rewritten = self._local_rewriter.rewrite(
                fact_sheet,
                reliability_line=reliability_line,
                signal_status_line=signal_status_line,
                signal_action=str((primary_sig or {}).get("action", "NO_TRADE")),
            )
            if rewritten is not None:
                return ChatAnswer(
                    answer=rewritten.text,
                    original_answer=det_answer,
                    grounded=True,
                    mode="LOCAL_LLM",
                    data_mode=data_mode,
                    as_of_ist=as_of_ist,
                    referenced_horizons=target_horizons,
                    citations=combined[:4],
                    limitations=limitations,
                )

        if self._gemini_key and (preds or signals or overview):
            gem_ctx = {
                "as_of_ist": as_of_ist,
                "data_mode": data_mode,
                "requested_horizon_note": custom_note,
                "nifty": overview.get("nifty"),
                "india_vix": overview.get("india_vix"),
                "regime": overview.get("regime"),
                "breadth": overview.get("breadth"),
                "options_chain_analytics": chain.get("analytics"),
                "volatility_realized": vol.get("realized_vol"),
                "volatility_forecasts": vol.get("forecasts"),
                "technicals_latest": tech.get("latest"),
                "active_chart_patterns": tech.get("active_patterns", []),
                "predictions": [pred_map[h] for h in target_horizons if h in pred_map],
                "signals": [sig_map[h] for h in target_horizons if h in sig_map] or signals,
                "model_performance": perf.get("models", []),
                "backtest_summary": backtest.get("summary"),
            }
            llm_text = self._try_gemini_grounded(
                question=q,
                context=gem_ctx,
                fact_sheet=fact_sheet,
                signal_action=str((primary_sig or {}).get("action", "NO_TRADE")),
            )
            if llm_text:
                return ChatAnswer(
                    answer=llm_text,
                    original_answer=det_answer,
                    grounded=True,
                    mode="GEMINI_GROUNDED",
                    data_mode=data_mode,
                    as_of_ist=as_of_ist,
                    referenced_horizons=target_horizons,
                    citations=citations,
                    limitations=limitations,
                )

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

    def _try_gemini_grounded(
        self,
        *,
        question: str,
        context: dict[str, Any],
        fact_sheet: dict[str, Any],
        signal_action: str = "NO_TRADE",
    ) -> Optional[str]:
        if not self._gemini_key:
            return None
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self._gemini_model}:generateContent"
        system_rules = (
            "You are a clear, concise QuantX NIFTY 50 Model Output Interpreter speaking to a trader.\n"
            "STYLE & SAFETY RULES:\n"
            "1. Answer ONLY using facts, probabilities, strikes, and metrics inside CONTEXT JSON. Never invent numbers.\n"
            "2. Explain in plain, easy-to-understand English: start with a 1-sentence direct answer to the question, followed by 2-3 clean bullet points (**bold** key numbers).\n"
            "3. If requested_horizon_note is present (e.g. user asked for 10 minutes), state clearly that no standalone model exists for that exact duration and compare the nearest calibrated horizons.\n"
            "4. Format decimals naturally (write 15.5% instead of 0.155, write INR amounts with commas, skip null metrics).\n"
            "5. Never give buy/sell/target/stop-loss/guarantee advice; explain only what the model shows.\n\n"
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
                resp = client.post(
                    url,
                    headers={"x-goog-api-key": self._gemini_key},
                    json=payload,
                )
            if resp.status_code != 200:
                return None
            data = resp.json()
            cands = data.get("candidates") or []
            parts = cands[0].get("content", {}).get("parts", []) if cands else []
            text = "".join(str(p.get("text", "")) for p in parts).strip()
            if not text:
                return None
            ok, _ = validate_rewritten_answer(
                text,
                fact_sheet,
                signal_action=signal_action,
                max_chars=900,
                extra_allowed_context=context,
            )
            return text if ok else None
        except Exception:
            return None

    def _synthesize_deterministic(
        self,
        *,
        q_low: str,
        req_horizons: list[str],
        custom_requests: list[dict[str, Any]],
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
        nifty_obj = overview.get("nifty") or {}
        spot = nifty_obj.get("spot")
        regime_raw = str((overview.get("regime") or {}).get("label", "NEUTRAL")).replace("_", " ").lower()
        breadth_obj = overview.get("breadth") or {}
        vix = overview.get("india_vix")
        data_mode = overview.get("data_mode", "LIVE")
        short_ts = _fmt_ist_short(str(overview.get("as_of_ist", "")))
        source_models: list[str] = []
        ana = chain.get("analytics") or {}
        tech_latest = tech.get("latest") or {}
        pats = list(tech.get("active_patterns") or [])

        asks_signal = _has_any_term(
            q_low,
            ("signal", "signals", "why", "stop", "stop loss", "target", "entry", "no_trade", "no trade", "buy_ce", "buy_pe", "ce", "pe", "call", "put", "buy", "trade", "active", "setup", "setups"),
        )
        asks_pred = bool(req_horizons) or _has_any_term(
            q_low,
            ("prediction", "predict", "forecast", "direction", "prob", "probability", "expect", "outlook", "summary", "where", "go", "going", "move", "movement", "heading", "happen", "next", "upside", "downside", "up or down", "go up", "go down", "going up", "going down", "move up", "move down", "higher", "lower", "rise", "fall", "rally", "drop", "crash", "bullish", "bearish", "sideways", "flat", "bias", "trend", "trending", "view", "nifty"),
        )
        asks_chain = _has_any_term(q_low, ("chain", "pcr", "max pain", "straddle", "oi", "skew", "support", "resistance", "strike", "call", "put"))
        asks_vol = _has_any_term(q_low, ("vix", "volatility", "garch", "egarch", "har", "iv", "rv", "range"))
        asks_tech = _has_any_term(q_low, ("rsi", "ema", "vwap", "macd", "atr", "bollinger", "technical", "technicals", "indicator", "indicators", "support", "resistance", "regime", "breadth", "futures", "basis"))
        asks_perf = _has_any_term(q_low, ("accuracy", "brier", "ece", "calibration", "drift", "psi", "feature", "importance", "model", "models", "performance", "best"))
        asks_backtest = _has_any_term(q_low, ("backtest", "win rate", "pnl", "drawdown", "expectancy", "profit factor"))
        asks_patterns = _has_any_term(q_low, ("pattern", "patterns", "candlestick", "double top", "double bottom", "head and shoulders", "triangle", "wedge", "flag", "pennant", "cup", "engulfing", "hammer", "doji", "marubozu", "tweezer", "morning star", "evening star", "breakout", "breakdown"))

        if asks_pred or asks_signal:
            focused_preds = [pred_map[h] for h in (req_horizons or list(pred_map.keys())) if h in pred_map]
            rel_line = _reliability_lead_sentence(focused_preds, has_custom=bool(custom_requests))
            if rel_line:
                blocks.append(rel_line)
            if req_horizons:
                if custom_requests:
                    cr = custom_requests[0]
                    near_str = "** and **".join(h.upper() for h in cr["nearest"])
                    blocks.append(
                        f"There is no standalone **{cr['requested_label']}** model — showing the closest calibrated horizon"
                        f"{'s' if len(cr['nearest']) > 1 else ''} (**{near_str}**) near NIFTY **{_fmt_spot(spot)}** (unverified reliability):"
                    )
                for h in req_horizons[:3]:
                    p = pred_map.get(h)
                    s = sig_map.get(h)
                    if not _pred_is_available(p):
                        blocks.append(
                            f"• **NIFTY {h.upper()} ({(p or {}).get('holding_label', h)}):** Unavailable — no matching {h} model with sufficient data is currently loaded (spot **{_fmt_spot(spot)}**)."
                        )
                        if s:
                            blocks.append(f"• **Signal ({s.get('action', 'NO_TRADE')}):** Staying out until a matching {h} model is available.")
                        continue
                    assert p is not None
                    source_models.append(str(p.get("model_version", h)))
                    up_pct, flat_pct, down_pct = p["prob_up"] * 100, p["prob_sideways"] * 100, p["prob_down"] * 100
                    lean = "bullish (higher)" if up_pct >= max(flat_pct, down_pct) else ("bearish (lower)" if down_pct >= flat_pct else "mostly flat / range-bound")
                    dom_pct = max(up_pct, flat_pct, down_pct)
                    band = _fmt_price_band(spot, p.get("expected_range_pts"))
                    if len(req_horizons) == 1 and not custom_requests:
                        blocks.append(
                            f"For the **{h.upper()} ({p.get('holding_label', h)})** window, the model expects a **{lean}** move "
                            f"(**{dom_pct:.1f}%** odds) around NIFTY **{_fmt_spot(spot)}**{f', expected corridor **{band}**' if band else ''}."
                        )
                        blocks.append(f"• **Odds:** {up_pct:.1f}% Up • {flat_pct:.1f}% Flat • {down_pct:.1f}% Down")
                    else:
                        blocks.append(
                            f"• **{h.upper()} ({p.get('holding_label', h)}):** Leans **{lean}** (**{dom_pct:.1f}%** — {up_pct:.1f}% Up • {flat_pct:.1f}% Flat • {down_pct:.1f}% Down)"
                            f"{f', corridor **{band}**' if band else ''}."
                        )
                    if s:
                        prefix = f"{h.upper()} " if len(req_horizons) > 1 else ""
                        if s["action"] == "NO_TRADE":
                            reason_txt = "; ".join(_human_reason(r) for r in (s.get("reasons") or [])[:1]) or "No clear edge after trading costs."
                            blocks.append(f"• **{prefix}Signal (NO_TRADE):** Staying out right now — {reason_txt}")
                        else:
                            side_label = "Buy Call (BUY_CE)" if s["action"] == "BUY_CE" else "Buy Put (BUY_PE)"
                            blocks.append(
                                f"• **{prefix}Signal ({side_label}):** **{s.get('instrument')}** — Entry **₹{s.get('entry_low')}–₹{s.get('entry_high')}**, "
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
                    reason_sample = next(
                        (_human_reason(str(s["reasons"][0])) for s in sig_map.values() if s.get("reasons")),
                        None,
                    )
                    why_suffix = f" — {reason_sample}" if reason_sample and _has_word(q_low, "why") else " — none show positive expected edge after option costs."
                    blocks.append(
                        f"All **9 horizons** are currently at **NO_TRADE** around NIFTY **{_fmt_spot(spot)}** ({regime_raw} regime){why_suffix}"
                    )
                for h in ("5m", "15m", "60m", "1d"):
                    p = pred_map.get(h)
                    if not _pred_is_available(p):
                        blocks.append(f"• **{h.upper()}:** unavailable (no matching {h} model loaded)")
                        continue
                    assert p is not None
                    source_models.append(str(p.get("model_version", h)))
                    band = _fmt_price_band(spot, p.get("expected_range_pts"))
                    blocks.append(
                        f"• **{h.upper()}:** {p['prob_up']*100:.1f}% Up • {p['prob_sideways']*100:.1f}% Flat • {p['prob_down']*100:.1f}% Down"
                        f"{f' ({band})' if band else ''}"
                    )

            ctx_bits = [f"Regime **{regime_raw}**"]
            adv = breadth_obj.get("advancing")
            dec = breadth_obj.get("declining")
            cov = breadth_obj.get("coverage_count")
            if (
                str(breadth_obj.get("status", "")).upper() != "UNAVAILABLE"
                and isinstance(adv, int)
                and isinstance(dec, int)
                and (adv > 0 or dec > 0 or (isinstance(cov, int) and cov > 0))
            ):
                ctx_bits.append(f"Heavyweights **{adv} up / {dec} down**")
            if isinstance(vix, (int, float)):
                ctx_bits.append(f"India VIX **{vix:.2f}**")
            put_sup = ana.get("top_put_support")
            call_res = ana.get("top_call_resistance")
            if put_sup and call_res and put_sup == call_res:
                ctx_bits.append(f"OI concentrated near **{_fmt_spot(put_sup)}** (same strike acts as support and resistance)")
            elif put_sup or call_res:
                ctx_bits.append(f"OI Support **{_fmt_spot(put_sup)}** / Resistance **{_fmt_spot(call_res)}**")
            if pats:
                ctx_bits.append(f"Pattern: **{pats[0].get('name')}** ({pats[0].get('bias')})")
            blocks.append("• **Market Context:** " + " • ".join(ctx_bits) + ".")

        if asks_chain:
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
            put_s = ana.get("top_put_support")
            call_r = ana.get("top_call_resistance")
            if put_s and call_r and put_s == call_r:
                parts.append(f"OI is concentrated near **{_fmt_spot(put_s)}** (same strike acts as both support and resistance)")
            elif call_r or put_s:
                parts.append(f"OI Support **{_fmt_spot(put_s)}**, Call Resistance **{_fmt_spot(call_r)}**")
            if parts:
                blocks.append("• **Options Positioning:** " + "; ".join(parts) + ".")

        if asks_tech:
            tech_parts = []
            rsi = tech_latest.get("rsi_14")
            if isinstance(rsi, (int, float)):
                rsi_mood = "strong bullish momentum" if rsi > 65 else ("oversold / weak momentum" if rsi < 35 else "neutral momentum")
                tech_parts.append(f"RSI(14) **{rsi:.1f}** ({rsi_mood})")
            if isinstance(tech_latest.get("vwap"), (int, float)):
                tech_parts.append(f"VWAP **{_fmt_spot(tech_latest['vwap'])}**")
            if isinstance(tech_latest.get("ema_20"), (int, float)):
                tech_parts.append(f"EMA20 **{_fmt_spot(tech_latest['ema_20'])}**")
            if isinstance(tech_latest.get("support_20"), (int, float)) and isinstance(tech_latest.get("resistance_20"), (int, float)):
                tech_parts.append(f"Price 20-bar Support **{_fmt_spot(tech_latest['support_20'])}** / Resistance **{_fmt_spot(tech_latest['resistance_20'])}**")
            fb = nifty_obj.get("futures_basis")
            if isinstance(fb, (int, float)):
                tech_parts.append(f"Futures basis **{'+' if fb >= 0 else ''}{fb:.1f} pts**")
            if tech_parts:
                blocks.append("• **Technicals & Levels:** " + " • ".join(tech_parts) + ".")

        if asks_vol:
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

        if asks_perf:
            models = list(perf.get("models") or [])
            if models:
                chosen = [m for m in models if not req_horizons or m.get("horizon") in req_horizons]
                if _has_word(q_low, "best"):
                    chosen = sorted(models, key=lambda x: x.get("brier_score", 9.9))[:3]
                blocks.append("• **Out-of-Sample Model Quality:**")
                for m in chosen[:3]:
                    source_models.append(str(m.get("model_version")))
                    blocks.append(
                        f"  – **{str(m['horizon']).upper()}:** {m['directional_accuracy']*100:.1f}% accuracy, Brier {m['brier_score']:.3f} "
                        f"({'Calibration OK' if not m['calibration_degraded'] else 'Needs Recalibration'})"
                    )

        if asks_backtest:
            s = backtest.get("summary") or {}
            if s.get("trades_count", 0) > 0:
                blocks.append(
                    f"• **Backtest Results ({s['trades_count']} trades):** **{s['win_rate']*100:.1f}% win rate**, "
                    f"Profit Factor **{s['profit_factor']:.2f}**, Net P&L **₹{s['total_net_pnl_inr']:,.0f}** (Max Drawdown {s['max_drawdown_pct']:.2f}%)."
                )
            else:
                blocks.append("• **Backtest Results:** Zero trades qualified under current cost and probability filters.")

        if asks_patterns:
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

        footer_src = f"Source: {', '.join(dict.fromkeys(source_models[:3]))} • " if source_models else ""
        blocks.append(f"{footer_src}{data_mode} data ({short_ts})")
        return "\n".join(blocks), extra_cites
