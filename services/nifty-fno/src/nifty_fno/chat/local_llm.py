"""Offline local LLM rewriter (Ollama) with compact fact sheet and shared grounding validator.

Per AGENTS.md:
The app offers an offline local LLM (Ollama) that only rewrites verified facts into plain English;
deterministic text is always the fallback.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
import re
from typing import Any, Optional

import httpx


LOCAL_REWRITE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "bullets": {
            "type": "array",
            "items": {"type": "string"},
            "maxItems": 3,
        },
    },
    "required": ["summary", "bullets"],
    "additionalProperties": False,
}

_PRESCRIPTIVE_ADVICE_RE = re.compile(
    r"\b(buy|sell|enter\s+now|short|go\s+long|target|stop[- ]?loss|guaranteed?|sure[- ]?shot|"
    r"will\s+definitely|recommend|should\s+(buy|sell|enter|exit|trade))\b",
    re.IGNORECASE,
)

_ACTIVE_TRADE_CLAIM_RE = re.compile(
    r"\b(take\s+a\s+(call|put)|enter\s+a\s+(call|put)|bullish\s+signal|bearish\s+signal|"
    r"active\s+(call|put)|open\s+a\s+trade|trade\s+signal\s+is\s+active)\b",
    re.IGNORECASE,
)

_BULLISH_CLAIM_RE = re.compile(
    r"\b(likely\s+to\s+rise|likely\s+higher|mostly\s+bullish|strongly\s+bullish)\b",
    re.IGNORECASE,
)
_BEARISH_CLAIM_RE = re.compile(
    r"\b(likely\s+to\s+fall|likely\s+lower|mostly\s+bearish|strongly\s+bearish)\b",
    re.IGNORECASE,
)


def _translate_reason_plain(raw: str) -> str:
    cleaned = re.sub(r"^NO_TRADE:\s*", "", raw.strip())
    if "NO_DEMONSTRATED_SKILL" in cleaned or "skill_verdict" in cleaned or "NO_SKILL" in cleaned:
        return "Model has not yet proven reliable on new data."
    if "INSUFFICIENT_DATA" in cleaned:
        return "Not enough matching historical data is loaded for this window."
    if "insufficient directional edge" in cleaned.lower():
        return "Expected move is too small after trading costs."
    if "non-positive" in cleaned.lower() or ("after" in cleaned.lower() and "charges" in cleaned.lower()):
        return "Expected move does not cover brokerage, tax, and spread costs."
    if "Suspected lookahead" in cleaned or "Acc=" in cleaned:
        return "Raw accuracy triggered the safety review threshold."
    return (
        cleaned.replace("NO_DEMONSTRATED_SKILL", "unverified reliability")
        .replace("skill_verdict", "reliability status")
        .replace("NO_SKILL", "unverified reliability")
        .replace("VERIFIED_SKILL", "verified reliability")
    )


def _fmt_ist_compact(raw: str) -> str:
    if not raw:
        return "latest snapshot"
    try:
        dt = datetime.fromisoformat(raw)
        return dt.strftime("%d %b, %I:%M %p IST")
    except ValueError:
        return raw


def _plain_signal_status(signal: Optional[dict[str, Any]]) -> str:
    action = str((signal or {}).get("action", "NO_TRADE")).upper()
    if action == "BUY_CE":
        return "Active call option setup (paper-only)"
    if action == "BUY_PE":
        return "Active put option setup (paper-only)"
    return "No trade"


def _plain_reliability_line(prediction: Optional[dict[str, Any]]) -> str:
    if not prediction or prediction.get("available") is False:
        return "Note on reliability: no matching model is currently loaded for this window."
    verdict = str(prediction.get("skill_verdict", "NO_SKILL"))
    if verdict == "VERIFIED_SKILL":
        return "Note on reliability: this window passed out-of-sample validation checks."
    return (
        "Note on reliability: these forecasts have not yet shown reliable out-of-sample skill, "
        "so treat them as unverified reference data rather than a trade signal."
    )


def build_fact_sheet(
    *,
    question: str,
    horizon: str,
    prediction: Optional[dict[str, Any]],
    signal: Optional[dict[str, Any]],
    overview: dict[str, Any],
) -> dict[str, Any]:
    """Build a compact 12-field jargon-free fact sheet for LLM rewriting (never raw context dump)."""
    spot_raw = (overview.get("nifty") or {}).get("spot")
    spot_val = round(float(spot_raw), 0) if isinstance(spot_raw, (int, float)) else None

    available = bool(
        prediction
        and prediction.get("available") is not False
        and all(isinstance(prediction.get(k), (int, float)) for k in ("prob_up", "prob_sideways", "prob_down"))
    )
    prob_up = round(float(prediction["prob_up"]) * 100.0, 1) if available and prediction else None
    prob_flat = round(float(prediction["prob_sideways"]) * 100.0, 1) if available and prediction else None
    prob_down = round(float(prediction["prob_down"]) * 100.0, 1) if available and prediction else None

    range_pts = prediction.get("expected_range_pts") if (available and prediction) else None
    expected_range: Optional[str] = None
    if isinstance(spot_val, (int, float)) and isinstance(range_pts, (int, float)) and range_pts > 0:
        lo = round(spot_val - float(range_pts))
        hi = round(spot_val + float(range_pts))
        expected_range = f"{lo:,}–{hi:,} (±{float(range_pts):.0f} pts)"

    raw_reasons = list((signal or {}).get("reasons") or [])
    plain_reasons = [_translate_reason_plain(str(r)) for r in raw_reasons[:2]]
    if not plain_reasons and not available:
        plain_reasons = ["No matching model with enough historical data is loaded."]

    data_mode_raw = str(overview.get("data_mode") or "UNKNOWN").upper()
    if overview.get("is_demo") or data_mode_raw == "DEMO":
        data_mode = "demo"
    elif data_mode_raw == "REPLAY":
        data_mode = "replay"
    elif data_mode_raw == "LIVE":
        data_mode = "live"
    else:
        data_mode = "unknown"

    return {
        "question": question.strip()[:240],
        "horizon": horizon,
        "reliability": (
            "verified"
            if (prediction and str(prediction.get("skill_verdict")) == "VERIFIED_SKILL")
            else "unverified"
        ),
        "spot": spot_val,
        "prob_up_pct": prob_up,
        "prob_flat_pct": prob_flat,
        "prob_down_pct": prob_down,
        "expected_range": expected_range,
        "signal_status": _plain_signal_status(signal),
        "reasons": plain_reasons[:2],
        "data_time": _fmt_ist_compact(str(overview.get("as_of_ist") or "")),
        "data_mode": data_mode,
    }


def _collect_allowed_numbers(value: Any, out: set[float], *, allow_pct_scale: bool) -> None:
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        abs_v = abs(float(value))
        out.add(abs_v)
        out.add(float(round(abs_v)))
        if allow_pct_scale and 0.0 < abs_v <= 1.0:
            out.add(round(abs_v * 100.0, 1))
            out.add(float(round(abs_v * 100.0)))
        return
    if isinstance(value, str):
        cleaned = value.replace(",", "")
        for m in re.findall(r"\d+(?:\.\d+)?", cleaned):
            try:
                num = abs(float(m))
                out.add(num)
                out.add(float(round(num)))
            except ValueError:
                continue
        return
    if isinstance(value, list):
        for item in value:
            _collect_allowed_numbers(item, out, allow_pct_scale=allow_pct_scale)
        return
    if isinstance(value, dict):
        for v in value.values():
            _collect_allowed_numbers(v, out, allow_pct_scale=allow_pct_scale)


def validate_rewritten_answer(
    text: str,
    fact_sheet: dict[str, Any],
    *,
    signal_action: str = "NO_TRADE",
    max_chars: int = 750,
    extra_allowed_context: Optional[dict[str, Any]] = None,
) -> tuple[bool, Optional[str]]:
    """Shared strict validator applied to both Ollama local rewrites and Gemini responses."""
    cleaned = text.strip()
    if not cleaned:
        return False, "Empty output"
    if len(cleaned) > max_chars:
        return False, f"Output exceeds length cap ({len(cleaned)} > {max_chars})"
    if _PRESCRIPTIVE_ADVICE_RE.search(cleaned):
        return False, "Contains prescriptive advice wording (buy/sell/target/stop-loss/guarantee)"

    act = signal_action.upper()
    if act == "NO_TRADE" and _ACTIVE_TRADE_CLAIM_RE.search(cleaned):
        return False, "Claims active trade while signal is NO_TRADE"
    if act == "BUY_CE" and re.search(r"\b(bearish\s+signal|put\s+signal|stay\s+out)\b", cleaned, re.IGNORECASE):
        return False, "Direction wording contradicts BUY_CE signal"
    if act == "BUY_PE" and re.search(r"\b(bullish\s+signal|call\s+signal|stay\s+out)\b", cleaned, re.IGNORECASE):
        return False, "Direction wording contradicts BUY_PE signal"

    p_up = fact_sheet.get("prob_up_pct")
    p_down = fact_sheet.get("prob_down_pct")
    if isinstance(p_up, (int, float)) and isinstance(p_down, (int, float)):
        if p_up < p_down and _BULLISH_CLAIM_RE.search(cleaned):
            return False, "Bullish wording contradicts lower upside probability"
        if p_down < p_up and _BEARISH_CLAIM_RE.search(cleaned):
            return False, "Bearish wording contradicts lower downside probability"

    allowed: set[float] = set()
    _collect_allowed_numbers(fact_sheet, allowed, allow_pct_scale=False)
    if extra_allowed_context:
        _collect_allowed_numbers(extra_allowed_context, allowed, allow_pct_scale=True)

    stripped = re.sub(r"(?m)^\s*\d+\.\s+", " ", cleaned.replace(",", ""))
    for raw in re.findall(r"\d+(?:\.\d+)?", stripped):
        val = abs(float(raw))
        if not any(abs(val - a) <= 0.1 for a in allowed):
            return False, f"Unverified number '{raw}' is not present in the fact sheet"

    return True, None


def format_rewritten_output(
    *,
    summary: str,
    bullets: list[str],
    reliability_line: str,
    signal_status_line: str,
    data_time: str,
    data_mode: str,
) -> str:
    """Assemble final text where reliability and signal status are strictly written by code."""
    lines: list[str] = [reliability_line.strip(), summary.strip()]
    for b in bullets[:3]:
        b_clean = b.strip().lstrip("-•* ").strip()
        if b_clean:
            lines.append(f"• {b_clean}")
    lines.append(signal_status_line.strip())
    lines.append(f"{data_mode.upper()} data ({data_time})")
    return "\n".join(lines)


@dataclass(frozen=True)
class LocalRewriteResult:
    text: str
    model: str
    validation_ok: bool


class OllamaLocalRewriter:
    """Rewrites a compact plain-English fact sheet via local Ollama /api/chat."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "qwen3.5:4b",
        timeout_sec: float = 10.0,
        keep_alive: str = "10m",
        num_ctx: int = 4096,
        num_predict: int = 200,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_sec = timeout_sec
        self.keep_alive = keep_alive
        self.num_ctx = num_ctx
        self.num_predict = num_predict

    def rewrite_raw_checked(
        self,
        fact_sheet: dict[str, Any],
        *,
        signal_action: str = "NO_TRADE",
    ) -> dict[str, Any]:
        """Call Ollama once and return parsed JSON + validation status for runtime or benchmarking."""
        system_prompt = (
            "Rewrite ONLY the verified numbers from the JSON fact sheet into plain English. "
            "Return JSON with `summary` (1 short sentence) and `bullets` (up to 3 short facts). "
            "Do NOT invent any numbers. Do NOT give buy, sell, target, stop-loss, or guarantee advice. "
            "Do NOT write a reliability disclaimer or signal status header (the app writes those)."
        )
        payload = {
            "model": self.model,
            "stream": False,
            "think": False,
            "keep_alive": self.keep_alive,
            "format": LOCAL_REWRITE_JSON_SCHEMA,
            "options": {
                "temperature": 0,
                "num_ctx": self.num_ctx,
                "num_predict": self.num_predict,
            },
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(fact_sheet, ensure_ascii=False)},
            ],
        }
        try:
            with httpx.Client(timeout=self.timeout_sec) as client:
                resp = client.post(f"{self.base_url}/api/chat", json=payload)
            if resp.status_code != 200:
                return {"status": "ERROR", "reason": f"HTTP {resp.status_code}", "model_text": ""}
            data = resp.json()
            raw_content = str((data.get("message") or {}).get("content") or "").strip()
            parsed = json.loads(raw_content)
        except Exception as exc:
            return {"status": "ERROR", "reason": str(exc), "model_text": ""}

        if not isinstance(parsed, dict):
            return {"status": "INVALID", "reason": "Response JSON is not an object", "model_text": ""}
        summary = parsed.get("summary")
        bullets = parsed.get("bullets")
        if not isinstance(summary, str) or not summary.strip():
            return {"status": "INVALID", "reason": "Missing summary string", "model_text": ""}
        if not isinstance(bullets, list) or len(bullets) > 3 or not all(isinstance(b, str) for b in bullets):
            return {"status": "INVALID", "reason": "bullets must be <= 3 strings", "model_text": ""}

        combined_model_text = "\n".join([summary.strip(), *[b.strip() for b in bullets if b.strip()]])
        ok, err = validate_rewritten_answer(
            combined_model_text,
            fact_sheet,
            signal_action=signal_action,
            max_chars=750,
        )
        if not ok:
            return {"status": "INVALID", "reason": err, "model_text": combined_model_text}
        return {
            "status": "OK",
            "reason": None,
            "summary": summary.strip(),
            "bullets": [b.strip() for b in bullets if b.strip()],
            "model_text": combined_model_text,
        }

    def rewrite(
        self,
        fact_sheet: dict[str, Any],
        *,
        reliability_line: str,
        signal_status_line: str,
        signal_action: str = "NO_TRADE",
    ) -> Optional[LocalRewriteResult]:
        res = self.rewrite_raw_checked(fact_sheet, signal_action=signal_action)
        if res["status"] != "OK":
            return None
        formatted = format_rewritten_output(
            summary=res["summary"],
            bullets=res["bullets"],
            reliability_line=reliability_line,
            signal_status_line=signal_status_line,
            data_time=str(fact_sheet.get("data_time") or "latest snapshot"),
            data_mode=str(fact_sheet.get("data_mode") or "unknown"),
        )
        return LocalRewriteResult(text=formatted, model=self.model, validation_ok=True)
