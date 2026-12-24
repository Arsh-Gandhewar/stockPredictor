"""Phase 32: Paper-trade view card builder with immutable UNPROVEN label and strict fresh-chain gate.

Never places orders. Never fabricates strikes, premiums, breakevens, or hit rates.
The local LLM may only reword verified prose; all numbers and labels come strictly from code.
"""

from __future__ import annotations

from datetime import datetime, timedelta
import hashlib
import math
from typing import Any, Literal, Optional

from nifty_fno.chat.local_llm import OllamaLocalRewriter, validate_rewritten_answer
from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.models.market_records import OptionChainMinuteRecord
from nifty_fno.models.time_contracts import IST, ensure_ist
from nifty_fno.signals.costs_calculator import compute_fno_charges

UNPROVEN_LABEL = "UNPROVEN - paper trade"
VERIFIED_LABEL = "VERIFIED - walk-forward & live OOS eligible (paper only)"

HORIZON_DURATION_MINUTES: dict[str, int] = {
    "15m": 15,
    "30m": 30,
    "60m": 60,
    "1d": 375,
}


def compute_exit_time_ist(as_of_ist: datetime, horizon: str) -> datetime:
    ref = ensure_ist(as_of_ist)
    if horizon == "1d":
        nxt = ref.date() + timedelta(days=1)
        while nxt.weekday() >= 5:
            nxt += timedelta(days=1)
        return datetime(nxt.year, nxt.month, nxt.day, 15, 30, tzinfo=IST)
    mins = HORIZON_DURATION_MINUTES.get(horizon, 15)
    raw = ref + timedelta(minutes=mins)
    close_dt = datetime(ref.year, ref.month, ref.day, 15, 30, tzinfo=IST)
    return min(raw, close_dt) if ref <= close_dt else raw


def _pick_fresh_atm_contract(
    *,
    chain: Optional[list[OptionChainMinuteRecord]],
    option_type: Literal["CE", "PE"],
    spot: float,
    as_of_ist: datetime,
    max_quote_age_sec: float,
) -> tuple[Optional[OptionChainMinuteRecord], str]:
    if not chain:
        return None, "NO_LIVE_CHAIN"
    ref = ensure_ist(as_of_ist)
    fresh_candidates: list[OptionChainMinuteRecord] = []
    saw_stale = False
    saw_invalid = False
    for row in chain:
        if row.option_type != option_type:
            continue
        known = ensure_ist(row.known_at)
        if known > ref:
            saw_invalid = True
            continue
        age_sec = (ref - known).total_seconds()
        if age_sec > max_quote_age_sec:
            saw_stale = True
            continue
        if (
            row.bid is None
            or row.ask is None
            or float(row.bid) <= 0.0
            or float(row.ask) < float(row.bid)
            or row.ltp is None
            or float(row.ltp) <= 0.0
            or row.lot_size is None
            or int(row.lot_size) <= 0
        ):
            saw_invalid = True
            continue
        fresh_candidates.append(row)
    if not fresh_candidates:
        if saw_stale:
            return None, "STALE_CHAIN"
        if saw_invalid:
            return None, "INVALID_CHAIN_QUOTES"
        return None, "NO_MATCHING_STRIKE"
    best = min(fresh_candidates, key=lambda r: (abs(float(r.strike) - spot), float(r.expiry_date.toordinal())))
    return best, "FRESH_LIVE_CHAIN"


def _resolve_reliability_label(walk_forward_verdict: str, live_oos_status: str) -> str:
    """Only walk-forward VERIFIED_SKILL AND live OOS ELIGIBLE may lift UNPROVEN_LABEL."""
    if walk_forward_verdict == "VERIFIED_SKILL" and live_oos_status == "ELIGIBLE":
        return VERIFIED_LABEL
    return UNPROVEN_LABEL


def build_paper_trade_card(
    *,
    horizon: str,
    as_of_ist: datetime,
    spot: float,
    prob_up: Optional[float],
    prob_sideways: Optional[float],
    prob_down: Optional[float],
    touch_up_prob: Optional[float],
    touch_down_prob: Optional[float],
    barrier_pts: Optional[float],
    chain: Optional[list[OptionChainMinuteRecord]],
    rules: DatedRuleResolver,
    walk_forward_verdict: str,
    live_oos_status: str,
    measured_hit_rate: Optional[float],
    sample_size: int,
    min_prob_gap: float = 0.05,
    max_quote_age_sec: float = 300.0,
    lots: int = 1,
    slippage_bps_per_side: float = 100.0,
    slippage_label: str = "ASSUMED",
    data_provenance: str = "LIVE",
    reliability_label_override: Optional[str] = None,
) -> dict[str, Any]:
    """Build a strictly code-owned paper-trade view card (no order execution)."""
    _ = reliability_label_override  # Deliberately ignored: callers cannot remove UNPROVEN_LABEL.
    ref_ist = ensure_ist(as_of_ist)
    reliability_label = _resolve_reliability_label(walk_forward_verdict, live_oos_status)

    lean: Literal["CE", "PE", "NONE"] = "NONE"
    if (
        isinstance(prob_up, (int, float))
        and isinstance(prob_down, (int, float))
        and math.isfinite(prob_up)
        and math.isfinite(prob_down)
    ):
        gap = float(prob_up) - float(prob_down)
        if gap >= float(min_prob_gap):
            lean = "CE"
        elif gap <= -float(min_prob_gap):
            lean = "PE"

    valid_barrier = isinstance(barrier_pts, (int, float)) and math.isfinite(barrier_pts) and float(barrier_pts) > 0
    upside_level = round(float(spot) + float(barrier_pts), 2) if valid_barrier and spot > 0 else None
    downside_level = round(float(spot) - float(barrier_pts), 2) if valid_barrier and spot > 0 else None

    strike: Optional[float] = None
    expiry_date_str: Optional[str] = None
    lot_size: Optional[int] = None
    premium: Optional[float] = None
    breakeven: Optional[float] = None
    max_loss_inr: Optional[float] = None
    estimated_round_trip_cost_inr: Optional[float] = None
    contract_symbol: Optional[str] = None
    chain_status = "NO_DIRECTION_LEAN" if lean == "NONE" else "NO_LIVE_CHAIN"

    if lean in ("CE", "PE"):
        contract, chain_status = _pick_fresh_atm_contract(
            chain=chain,
            option_type=lean,
            spot=float(spot),
            as_of_ist=ref_ist,
            max_quote_age_sec=max_quote_age_sec,
        )
        if contract is not None:
            strike = float(contract.strike)
            expiry_date_str = contract.expiry_date.isoformat()
            lot_size = int(contract.lot_size)
            premium = round(float(contract.ask), 2)  # Conservative ask entry
            contract_symbol = f"NIFTY-{contract.expiry_date.strftime('%d%b%y').upper()}-{int(strike)}-{lean}"
            chg = compute_fno_charges(
                as_of_date=ref_ist.date(),
                rules=rules,
                instrument_kind="OPTIDX",
                lots=lots,
                entry_price=premium,
                exit_price=premium,
                slippage_bps_per_side=slippage_bps_per_side,
                lot_size_override=lot_size,
            )
            qty = lot_size * lots
            cost_per_unit = chg.total_charges_and_slippage_inr / max(1, qty)
            estimated_round_trip_cost_inr = round(float(chg.total_charges_and_slippage_inr), 2)
            breakeven = round(
                strike + premium + cost_per_unit if lean == "CE" else strike - premium - cost_per_unit,
                2,
            )
            max_loss_inr = round(premium * qty + chg.total_charges_and_slippage_inr, 2)

    exit_level = upside_level if lean == "CE" else (downside_level if lean == "PE" else None)
    exit_time_ist = compute_exit_time_ist(ref_ist, horizon).isoformat()

    id_seed = f"{horizon}|{ref_ist.isoformat()}|{round(float(spot), 2)}|{lean}|{strike}"
    view_id = "TV-" + hashlib.sha256(id_seed.encode("utf-8")).hexdigest()[:16]

    return {
        "view_id": view_id,
        "schema_version": "trade-view-v1",
        "horizon": horizon,
        "as_of_ist": ref_ist.isoformat(),
        "spot": round(float(spot), 2),
        "reliability_label": reliability_label,
        "walk_forward_verdict": walk_forward_verdict,
        "live_oos_status": live_oos_status,
        "lean": lean,
        "min_prob_gap": float(min_prob_gap),
        "prob_up": round(float(prob_up), 4) if isinstance(prob_up, (int, float)) else None,
        "prob_sideways": round(float(prob_sideways), 4) if isinstance(prob_sideways, (int, float)) else None,
        "prob_down": round(float(prob_down), 4) if isinstance(prob_down, (int, float)) else None,
        "upside_level": upside_level,
        "touch_up_prob": round(float(touch_up_prob), 4) if isinstance(touch_up_prob, (int, float)) else None,
        "downside_level": downside_level,
        "touch_down_prob": round(float(touch_down_prob), 4) if isinstance(touch_down_prob, (int, float)) else None,
        "barrier_pts": round(float(barrier_pts), 2) if valid_barrier else None,
        "chain_status": chain_status,
        "contract_symbol": contract_symbol,
        "expiry_date": expiry_date_str,
        "strike": strike,
        "lot_size": lot_size,
        "lots": lots if strike is not None else None,
        "premium": premium,
        "breakeven": breakeven,
        "estimated_round_trip_cost_inr": estimated_round_trip_cost_inr,
        "max_loss_inr": max_loss_inr,
        "exit_level": exit_level,
        "exit_time_ist": exit_time_ist,
        "slippage_label": slippage_label,
        "measured_hit_rate": round(float(measured_hit_rate), 4) if isinstance(measured_hit_rate, (int, float)) else None,
        "sample_size": int(sample_size),
        "data_provenance": data_provenance,
        "order_execution": "DISABLED_PAPER_ONLY",
    }


def format_deterministic_card_text(card: dict[str, Any]) -> str:
    """Deterministic code-owned plain-English card summary."""
    lbl = str(card.get("reliability_label") or UNPROVEN_LABEL)
    lines = [
        lbl,
        f"Horizon {str(card['horizon']).upper()} | Spot {card['spot']:.2f} | Lean: {card['lean']}",
    ]
    if card.get("upside_level") is not None and card.get("downside_level") is not None:
        up_p = f"{card['touch_up_prob']*100:.1f}%" if card.get("touch_up_prob") is not None else "n/a"
        dn_p = f"{card['touch_down_prob']*100:.1f}%" if card.get("touch_down_prob") is not None else "n/a"
        lines.append(
            f"• Upside level {card['upside_level']:.2f} (touch {up_p}) | "
            f"Downside level {card['downside_level']:.2f} (touch {dn_p})"
        )
    if card.get("strike") is not None and card.get("premium") is not None:
        lines.append(
            f"• Strike {int(card['strike'])} {card['lean']} | Ask premium {card['premium']:.2f} | "
            f"Breakeven {card['breakeven']:.2f} (incl. costs) | Max loss INR {card['max_loss_inr']:,.2f}"
        )
    else:
        lines.append(f"• Strike/premium unavailable ({card.get('chain_status')}).")
    hr = (
        f"{card['measured_hit_rate']*100:.1f}% (n={card['sample_size']})"
        if card.get("measured_hit_rate") is not None
        else f"n/a (n={card.get('sample_size', 0)})"
    )
    lines.append(f"Measured hit rate: {hr} | Slippage: {card.get('slippage_label', 'ASSUMED')} | Paper view only.")
    return "\n".join(lines)


def reword_paper_trade_card(
    card: dict[str, Any],
    *,
    rewriter: Optional[OllamaLocalRewriter],
) -> dict[str, Any]:
    """Optional local LLM rewording of card prose; code always owns all numbers and reliability label."""
    det_text = format_deterministic_card_text(card)
    lbl = str(card.get("reliability_label") or UNPROVEN_LABEL)
    if rewriter is None:
        return {"mode": "DETERMINISTIC_CARD", "text": det_text, "original_text": det_text, "reliability_label": lbl}

    fact_sheet = {
        "horizon": card.get("horizon"),
        "spot": card.get("spot"),
        "lean": card.get("lean"),
        "prob_up_pct": round(card["prob_up"] * 100.0, 1) if card.get("prob_up") is not None else None,
        "prob_flat_pct": round(card["prob_sideways"] * 100.0, 1) if card.get("prob_sideways") is not None else None,
        "prob_down_pct": round(card["prob_down"] * 100.0, 1) if card.get("prob_down") is not None else None,
        "upside_level": card.get("upside_level"),
        "downside_level": card.get("downside_level"),
        "strike": card.get("strike"),
        "premium": card.get("premium"),
        "breakeven": card.get("breakeven"),
        "max_loss_inr": card.get("max_loss_inr"),
        "sample_size": card.get("sample_size", 0),
    }
    raw = rewriter.rewrite_raw_checked(fact_sheet, signal_action="NO_TRADE")
    if raw.get("status") != "OK":
        return {"mode": "DETERMINISTIC_CARD", "text": det_text, "original_text": det_text, "reliability_label": lbl}

    ok, _ = validate_rewritten_answer(raw["model_text"], fact_sheet, signal_action="NO_TRADE", max_chars=750)
    if not ok:
        return {"mode": "DETERMINISTIC_CARD", "text": det_text, "original_text": det_text, "reliability_label": lbl}

    lines = [lbl, raw["summary"]]
    for b in raw.get("bullets", [])[:3]:
        lines.append(f"• {b}")
    lines.append(f"Measured hit rate sample size: n={card.get('sample_size', 0)} | Paper view only (no orders).")
    return {
        "mode": "LOCAL_LLM_CARD",
        "text": "\n".join(lines),
        "original_text": det_text,
        "reliability_label": lbl,
    }
