"""Strict prediction-grounded chatbot answering solely from authoritative QuantX NIFTY 50 model outputs."""

from dataclasses import dataclass, field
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
    "why",
    "summary",
    "status",
    "risk",
    "confidence",
    "return",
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
        {"label": "Data Mode", "value": str(overview.get("data_mode", "UNKNOWN"))},
        {"label": "NIFTY Spot", "value": f"{overview.get('nifty', {}).get('spot', 'N/A')}"},
    ]
    for h in horizons[:3]:
        p = pred_map.get(h)
        s = sig_map.get(h)
        if p:
            cites.append(
                {
                    "label": f"{h.upper()} Prob (Up/Flat/Down)",
                    "value": f"{p['prob_up']*100:.1f}% / {p['prob_sideways']*100:.1f}% / {p['prob_down']*100:.1f}% ({p['model_version']})",
                }
            )
        if s:
            cites.append({"label": f"{h.upper()} Signal", "value": str(s.get("action", "NO_TRADE"))})
    return cites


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
        perf = context.get("performance") or {}
        backtest = context.get("backtest") or {}

        limitations: list[str] = []
        if overview.get("is_demo"):
            limitations.append(
                f"Active source is {data_mode} (replay/synthetic data, never presented as live real-money advisory)."
            )

        # 1. Enforce strict refusal on prompt injection or unrelated non-model topics
        if any(pat in q_low for pat in INJECTION_PATTERNS) or (
            any(re.search(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])", q_low) for tok in OFF_TOPIC_ASSETS)
            and "nifty" not in q_low
        ):
            return ChatAnswer(
                answer=(
                    "Out of scope: I can only answer questions strictly grounded in the QuantX NIFTY 50 "
                    "model predictions, fail-closed signals, option chain analytics, volatility models, "
                    "and model performance metrics currently loaded in the system."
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
                    "I cannot answer questions outside the NIFTY 50 quantitative model context. "
                    "Ask about any horizon forecast (1m–7d), BUY_CE/BUY_PE/NO_TRADE signals, entry/stop/target levels, "
                    "PCR/Max Pain/IV skew, GARCH/HAR-RV volatility, model calibration, or backtest results."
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
        # Fail closed cleanly when ML predictions are empty (e.g. unconnected Python backend)
        if asks_ml_forecast and not preds and "signal" not in q_low and "vix" not in q_low:
            return ChatAnswer(
                answer=(
                    "Unavailable: No 9-horizon ML predictions are currently loaded in the active context "
                    f"(data_mode={data_mode}). I do not generate or guess forecasts without an active "
                    "model output."
                ),
                grounded=False,
                mode="UNAVAILABLE_NO_PREDICTIONS",
                data_mode=data_mode,
                as_of_ist=as_of_ist,
                referenced_horizons=req_horizons,
                citations=[{"label": "Model State", "value": "NO_PREDICTIONS_LOADED"}],
                limitations=limitations,
            )

        target_horizons = req_horizons or [str(p["horizon"]) for p in preds]
        citations = _build_citations_for_horizons(target_horizons, pred_map, sig_map, overview)

        # 2. Try evidence-constrained Gemini summary if GEMINI_API_KEY is configured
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

        # 3. Deterministic exact-fact synthesis (zero hallucination guarantee)
        det_answer, extra_cites = self._synthesize_deterministic(
            q_low=q_low,
            target_horizons=target_horizons,
            req_horizons=req_horizons,
            pred_map=pred_map,
            sig_map=sig_map,
            overview=overview,
            chain=chain,
            vol=vol,
            perf=perf,
            backtest=backtest,
        )
        return ChatAnswer(
            answer=det_answer,
            grounded=True,
            mode="DETERMINISTIC_GROUNDED",
            data_mode=data_mode,
            as_of_ist=as_of_ist,
            referenced_horizons=target_horizons,
            citations=citations + extra_cites,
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
            "You are a strictly grounded QuantX NIFTY 50 Model Output Interpreter.\n"
            "RULES (MANDATORY):\n"
            "1. Answer ONLY using facts, probabilities, levels, metrics, and reasons explicitly present in CONTEXT JSON.\n"
            "2. NEVER invent, extrapolate, or alter any probability, target price, stop loss, strike, or P&L.\n"
            "3. NEVER give autonomous financial advice beyond quoting what the model predicted or why it emitted NO_TRADE.\n"
            "4. If the user asks anything not present in CONTEXT JSON, state plainly that the data is unavailable in current model outputs.\n"
            "5. Always mention data_mode and timestamp when citing predictions.\n\n"
            f"CONTEXT JSON:\n{json.dumps(context, default=str)}"
        )
        payload = {
            "contents": [
                {"role": "user", "parts": [{"text": f"{system_rules}\n\nUSER QUESTION: {question}"}]}
            ],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": 600,
            },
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
        target_horizons: list[str],
        req_horizons: list[str],
        pred_map: dict[str, dict[str, Any]],
        sig_map: dict[str, dict[str, Any]],
        overview: dict[str, Any],
        chain: dict[str, Any],
        vol: dict[str, Any],
        perf: dict[str, Any],
        backtest: dict[str, Any],
    ) -> tuple[str, list[dict[str, str]]]:
        lines: list[str] = []
        extra_cites: list[dict[str, str]] = []
        spot = overview.get("nifty", {}).get("spot")
        regime = overview.get("regime", {}).get("label", "UNKNOWN")
        vix = overview.get("india_vix")
        data_mode = overview.get("data_mode", "UNKNOWN")
        as_of = overview.get("as_of_ist", "")

        # Horizon-focused breakdown (predictions & signals)
        if req_horizons or any(w in q_low for w in ("prediction", "forecast", "signal", "direction", "prob", "target", "stop", "entry", "why", "summary")):
            if pred_map and (req_horizons or any(w in q_low for w in ("prediction", "forecast", "direction", "prob", "summary"))):
                lines.append(f"Model Forecast Summary ({data_mode} as of {as_of}, Regime={regime}, NIFTY Spot={spot}):")
                for h in (req_horizons or VALID_HORIZONS):
                    p = pred_map.get(h)
                    if not p:
                        continue
                    s = sig_map.get(h)
                    action = s.get("action", "NO_TRADE") if s else "NO_TRADE"
                    deg_flag = " [CALIBRATION_DEGRADED]" if p.get("calibration_degraded") else ""
                    lines.append(
                        f"- {h.upper()} ({p.get('model_version')}): Up {p['prob_up']*100:.1f}%, "
                        f"Sideways {p['prob_sideways']*100:.1f}%, Down {p['prob_down']*100:.1f}% | "
                        f"ExpRet {p['expected_return']*100:.2f}%, Range +/-{p['expected_range_pts']:.1f} pts | "
                        f"Signal: {action}{deg_flag}"
                    )

            # Signal details (Entry / SL / T1 / T2 / NO_TRADE rationales)
            sig_horizons = req_horizons or [
                h for h, s in sig_map.items() if s.get("action") in ("BUY_CE", "BUY_PE")
            ] or list(sig_map.keys())[:3]
            if sig_map and any(w in q_low for w in ("signal", "why", "stop", "target", "entry", "no_trade", "no trade", "ce", "pe", "buy", "trade", "invalid")):
                if not lines:
                    lines.append(f"Signal Engine Output ({data_mode} as of {as_of}):")
                for h in sig_horizons:
                    s = sig_map.get(h)
                    if not s:
                        continue
                    if s["action"] == "NO_TRADE":
                        reasons = "; ".join(s.get("reasons") or ["Gate criteria not met"])
                        lines.append(f"- {h.upper()} Decision: NO_TRADE — Reasons: {reasons}")
                    else:
                        p_hit = (
                            f"{s['prob_target_before_sl']*100:.1f}%"
                            if s.get("prob_target_before_sl") is not None
                            else "N/A"
                        )
                        lines.append(
                            f"- {h.upper()} Decision: {s['action']} {s.get('instrument')} | "
                            f"Entry {s.get('entry_low')}–{s.get('entry_high')}, SL {s.get('stop_loss')}, "
                            f"T1 {s.get('target_1')}, T2 {s.get('target_2')} | P(T1<SL)={p_hit}, "
                            f"ExpNetRet={s.get('expected_net_return', 0)*100:.2f}%, EstCosts=Rs {s.get('estimated_costs_inr', 0)}"
                        )
                        if s.get("reasons"):
                            lines.append(f"  Rationale: {'; '.join(s['reasons'])}")
                        if s.get("invalidation_conditions"):
                            lines.append(f"  Invalidation: {'; '.join(s['invalidation_conditions'])}")

        # Option chain analytics (PCR, Max Pain, Straddle, OI)
        if any(w in q_low for w in ("chain", "pcr", "max pain", "straddle", "oi", "skew", "support", "resistance")):
            ana = chain.get("analytics") or {}
            lines.append(
                f"Option Chain Analytics (Expiry {chain.get('expiry_date', overview.get('nifty', {}).get('expiry_date'))}): "
                f"PCR(OI)={ana.get('pcr_oi', 'N/A')}, Max Pain={ana.get('max_pain', 'N/A')}, "
                f"ATM Straddle={ana.get('atm_straddle', 'N/A')}, Top Call Resistance={ana.get('top_call_resistance', 'N/A')}, "
                f"Top Put Support={ana.get('top_put_support', 'N/A')}, OTM IV Skew={ana.get('iv_skew_otm', 'N/A')}."
            )
            extra_cites.append({"label": "PCR(OI) / Max Pain", "value": f"{ana.get('pcr_oi', 'N/A')} / {ana.get('max_pain', 'N/A')}"})

        # Volatility models & India VIX
        if any(w in q_low for w in ("vix", "volatility", "garch", "egarch", "har", "iv", "rv", "range")):
            rv = vol.get("realized_vol") or {}
            fc = vol.get("forecasts") or {}
            lines.append(
                f"Volatility State: India VIX={vix}, ATM IV={vol.get('atm_iv')}, "
                f"Realized GK Vol={rv.get('garman_klass')}, GARCH={fc.get('garch_annual_vol')}, "
                f"EGARCH={fc.get('egarch_annual_vol')}, HAR-RV={fc.get('har_rv_annual_vol')}, "
                f"Vol Regime={fc.get('vol_regime_signal', 'N/A')}."
            )
            extra_cites.append({"label": "India VIX / ATM IV", "value": f"{vix} / {vol.get('atm_iv')}"})

        # Model performance, calibration & feature importance
        if any(w in q_low for w in ("accuracy", "brier", "ece", "calibration", "drift", "psi", "feature", "importance", "model", "performance")):
            models = list(perf.get("models") or [])
            if models:
                chosen = [m for m in models if not req_horizons or m.get("horizon") in req_horizons]
                if "best" in q_low:
                    chosen = sorted(models, key=lambda x: x.get("brier_score", 9.9))[:3]
                lines.append("Model Registry Performance & Calibration:")
                for m in chosen[:4]:
                    top_feats = ", ".join(
                        f"{k}({v:.3f})"
                        for k, v in sorted((m.get("feature_importances") or {}).items(), key=lambda kv: -kv[1])[:3]
                    )
                    lines.append(
                        f"- {str(m['horizon']).upper()} ({m['model_version']}): "
                        f"DirAcc={m['directional_accuracy']*100:.1f}%, Brier={m['brier_score']:.4f}, "
                        f"ECE={m['ece']:.4f}, CalibrationDegraded={m['calibration_degraded']}"
                        + (f", TopFeatures=[{top_feats}]" if top_feats else "")
                    )
            else:
                lines.append("Model Registry metrics are currently unavailable in this session.")

        # Backtest performance
        if any(w in q_low for w in ("backtest", "win rate", "pnl", "drawdown", "expectancy", "profit factor")):
            s = backtest.get("summary") or {}
            if s.get("trades_count", 0) > 0:
                lines.append(
                    f"Backtest Replay Summary ({backtest.get('data_mode')}): N={s['trades_count']} trades, "
                    f"WinRate={s['win_rate']*100:.1f}% (95% CI {s.get('win_rate_ci_95')}), "
                    f"ProfitFactor={s['profit_factor']:.2f}, Expectancy=Rs {s['expectancy_inr']:.2f}, "
                    f"NetPnL=Rs {s['total_net_pnl_inr']:.2f}, MaxDD={s['max_drawdown_pct']:.2f}%."
                )
            else:
                lines.append(
                    f"Backtest engine reports 0 executed trades in the current session ({backtest.get('warning', 'no archive loaded')})."
                )

        if not lines:
            lines.append(
                f"Current Market & Regime Context ({data_mode} as of {as_of}): "
                f"NIFTY Spot={spot}, India VIX={vix}, Market Regime={regime}, Active Weekly Expiry={overview.get('nifty', {}).get('expiry_date')}."
            )

        return "\n".join(lines), extra_cites
