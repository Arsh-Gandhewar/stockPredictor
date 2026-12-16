"""Model F: Financial News Sentiment & Event Tagging Engine (FinBERT / verified fallback, never predicts price)."""

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal, Optional

from nifty_fno.models.time_contracts import ensure_ist


@dataclass(frozen=True)
class NewsAnalysisOutput:
    news_id: str
    headline: str
    event_time: datetime
    known_at: datetime
    sentiment_label: Literal["bullish", "bearish", "neutral"]
    sentiment_score: float
    importance: Literal["HIGH", "MEDIUM", "LOW"]
    relevance: float
    event_category: Literal["RBI", "FED", "INFLATION", "GLOBAL", "GEOPOLITICS", "EARNINGS", "GENERAL"]
    nlp_model: str


_BULLISH_TERMS = ("rally", "surge", "rate cut", "dovish", "beat", "expansion", "inflow", "upgrade", "cooling inflation")
_BEARISH_TERMS = ("crash", "slump", "rate hike", "hawkish", "miss", "outflow", "war", "escalation", "downgrade", "inflation spike")


class FinancialNewsAnalyzer:
    """Tags financial news strictly by sentiment/category/importance; never predicts price or direction calls."""

    def __init__(self, model_name: str = "ProsusAI/finbert", enable_finbert: bool = False) -> None:
        self.model_name = model_name
        self._pipeline: Any = None
        self.active_model_label = "financial_lexicon_v1"
        if enable_finbert:
            try:
                from transformers import pipeline  # type: ignore

                self._pipeline = pipeline("sentiment-analysis", model=model_name, local_files_only=True)
                self.active_model_label = model_name
            except Exception:
                self._pipeline = None
                self.active_model_label = "financial_lexicon_v1_finbert_weights_unavailable"

    @staticmethod
    def _classify_category(text: str) -> tuple[str, str]:
        lower = text.lower()
        if "rbi" in lower or "mpc" in lower or "repo" in lower:
            return "RBI", "HIGH"
        if "fed" in lower or "fomc" in lower or "powell" in lower:
            return "FED", "HIGH"
        if "cpi" in lower or "inflation" in lower or "gdp" in lower:
            return "INFLATION", "HIGH"
        if "sanction" in lower or "war" in lower or "tariff" in lower or "oil" in lower:
            return "GEOPOLITICS", "HIGH"
        if "earnings" in lower or "results" in lower or "profit" in lower:
            return "EARNINGS", "MEDIUM"
        if "us " in lower or "nasdaq" in lower or "s&p" in lower or "asia" in lower:
            return "GLOBAL", "MEDIUM"
        return "GENERAL", "LOW"

    def analyze_headline(
        self,
        *,
        news_id: str,
        headline: str,
        event_time: datetime,
        known_at: datetime,
        forward_only_cutoff: Optional[datetime] = None,
    ) -> NewsAnalysisOutput:
        ev = ensure_ist(event_time)
        kn = ensure_ist(known_at)
        if kn < ev:
            raise ValueError("News known_at cannot precede event_time")
        if forward_only_cutoff is not None and kn < ensure_ist(forward_only_cutoff):
            raise ValueError("Historical pre-cutoff headlines blocked from forward news evaluation")

        cat, imp = self._classify_category(headline)
        lower = headline.lower()

        if self._pipeline is not None:
            res = self._pipeline(headline[:512])[0]
            raw_label = str(res["label"]).lower()
            score = float(res["score"])
            if "pos" in raw_label:
                sent_label: Literal["bullish", "bearish", "neutral"] = "bullish"
                sent_score = score
            elif "neg" in raw_label:
                sent_label = "bearish"
                sent_score = -score
            else:
                sent_label = "neutral"
                sent_score = 0.0
        else:
            pos_hits = sum(1 for t in _BULLISH_TERMS if t in lower)
            neg_hits = sum(1 for t in _BEARISH_TERMS if t in lower)
            diff = pos_hits - neg_hits
            if diff > 0:
                sent_label = "bullish"
                sent_score = min(0.95, 0.35 * diff)
            elif diff < 0:
                sent_label = "bearish"
                sent_score = max(-0.95, 0.35 * diff)
            else:
                sent_label = "neutral"
                sent_score = 0.0

        relevance = 0.9 if any(k in lower for k in ("nifty", "rbi", "india", "fii", "rupee", "fed")) else 0.55
        return NewsAnalysisOutput(
            news_id=news_id,
            headline=headline,
            event_time=ev,
            known_at=kn,
            sentiment_label=sent_label,
            sentiment_score=round(sent_score, 4),
            importance=imp,  # type: ignore[arg-type]
            relevance=relevance,
            event_category=cat,  # type: ignore[arg-type]
            nlp_model=self.active_model_label,
        )
