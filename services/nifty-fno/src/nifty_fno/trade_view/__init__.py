"""Local-only paper-trade view package (zero order execution)."""

from nifty_fno.trade_view.card import (
    UNPROVEN_LABEL,
    build_paper_trade_card,
    format_deterministic_card_text,
    reword_paper_trade_card,
)

__all__ = [
    "UNPROVEN_LABEL",
    "build_paper_trade_card",
    "format_deterministic_card_text",
    "reword_paper_trade_card",
]
