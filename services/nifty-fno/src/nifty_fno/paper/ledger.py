"""Paper trading ledger, position sizing, daily loss limits, gap stress checks & kill switch."""

from dataclasses import dataclass, field
from datetime import date, datetime
import math
from typing import Literal, Optional
import uuid

from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.models.time_contracts import ensure_ist
from nifty_fno.signals.costs_calculator import compute_fno_charges


@dataclass(frozen=True)
class RiskPolicy:
    initial_capital_inr: float = 500000.0
    max_risk_per_trade_pct: float = 0.015
    max_capital_per_trade_pct: float = 0.20
    max_daily_loss_pct: float = 0.03
    max_3pct_gap_loss_pct: float = 0.04
    max_5pct_gap_loss_pct: float = 0.06


@dataclass
class PaperPosition:
    trade_id: str
    signal_id: Optional[str]
    opened_at: datetime
    instrument: str
    instrument_kind: Literal["OPTIDX", "FUTIDX"]
    lots: int
    lot_size: int
    entry_price: float
    stop_loss: float
    target_1: float
    delta: float
    underlying_price: float
    closed_at: Optional[datetime] = None
    exit_price: Optional[float] = None
    charges_inr: float = 0.0
    slippage_inr: float = 0.0
    net_pnl_inr: Optional[float] = None
    status: Literal["OPEN", "CLOSED"] = "OPEN"
    is_demo: bool = False


class RiskLimitBlockedError(RuntimeError):
    """Raised when paper trade violates daily loss limit, gap stress, sizing, or kill switch."""


class PaperTradingLedger:
    """Simulated-only paper ledger; zero real broker order placement ever exists."""

    def __init__(self, rules: DatedRuleResolver, policy: RiskPolicy | None = None) -> None:
        self.rules = rules
        self.policy = policy or RiskPolicy()
        self.capital_inr = self.policy.initial_capital_inr
        self.positions: list[PaperPosition] = []
        self.daily_realized_pnl: dict[date, float] = {}
        self.kill_switch_active: bool = False
        self.kill_switch_reason: Optional[str] = None

    def activate_kill_switch(self, reason: str) -> None:
        self.kill_switch_active = True
        self.kill_switch_reason = reason

    def deactivate_kill_switch(self) -> None:
        self.kill_switch_active = False
        self.kill_switch_reason = None

    def compute_position_lots(
        self,
        *,
        as_of_date: date,
        entry_price: float,
        stop_loss: float,
        delta: float = 0.5,
        underlying_price: float = 24000.0,
        instrument_kind: Literal["OPTIDX", "FUTIDX"] = "OPTIDX",
    ) -> int:
        lot_size = self.rules.get_lot_size_rule(as_of_date).lot_size
        risk_per_unit = max(1.0, abs(entry_price - stop_loss))
        risk_budget = self.capital_inr * self.policy.max_risk_per_trade_pct
        cap_budget = self.capital_inr * self.policy.max_capital_per_trade_pct

        lots_by_risk = int(math.floor(risk_budget / (risk_per_unit * lot_size)))
        max_lots = lots_by_risk
        if instrument_kind == "OPTIDX":
            lots_by_cap = int(math.floor(cap_budget / max(entry_price * lot_size, 1.0)))
            max_lots = min(max_lots, lots_by_cap)

        for gap_pct, max_pct in (
            (0.03, self.policy.max_3pct_gap_loss_pct),
            (0.05, self.policy.max_5pct_gap_loss_pct),
        ):
            u_move = underlying_price * gap_pct
            unit_loss = min(entry_price, abs(delta) * u_move) if instrument_kind == "OPTIDX" else u_move
            lots_by_gap = int(math.floor((self.capital_inr * max_pct) / max(unit_loss * lot_size, 1.0)))
            max_lots = min(max_lots, lots_by_gap)

        return max(0, max_lots)

    def check_gap_stress(
        self,
        *,
        as_of_date: date,
        lots: int,
        entry_price: float,
        delta: float,
        underlying_price: float,
        instrument_kind: Literal["OPTIDX", "FUTIDX"] = "OPTIDX",
    ) -> dict[str, float]:
        """Compute adverse 3% and 5% underlying gap stress losses and verify portfolio bounds."""
        lot_size = self.rules.get_lot_size_rule(as_of_date).lot_size
        qty = lots * lot_size
        results: dict[str, float] = {}
        for gap_pct, max_pct in (
            (0.03, self.policy.max_3pct_gap_loss_pct),
            (0.05, self.policy.max_5pct_gap_loss_pct),
        ):
            u_move = underlying_price * gap_pct
            if instrument_kind == "OPTIDX":
                unit_loss = min(entry_price, abs(delta) * u_move)
            else:
                unit_loss = u_move
            loss_inr = unit_loss * qty
            results[f"gap_{int(gap_pct*100)}pct_loss_inr"] = round(loss_inr, 2)
            if loss_inr > self.capital_inr * max_pct:
                raise RiskLimitBlockedError(
                    f"BLOCKED: {int(gap_pct*100)}% gap stress loss INR {loss_inr:.2f} exceeds "
                    f"budget INR {self.capital_inr * max_pct:.2f}"
                )
        return results

    def open_paper_trade(
        self,
        *,
        opened_at: datetime,
        instrument: str,
        instrument_kind: Literal["OPTIDX", "FUTIDX"],
        entry_price: float,
        stop_loss: float,
        target_1: float,
        delta: float,
        underlying_price: float,
        lots: Optional[int] = None,
        signal_id: Optional[str] = None,
        is_demo: bool = False,
    ) -> PaperPosition:
        if self.kill_switch_active:
            raise RiskLimitBlockedError(f"BLOCKED: Kill switch active ({self.kill_switch_reason})")

        ts = ensure_ist(opened_at)
        t_date = ts.date()
        realized_today = self.daily_realized_pnl.get(t_date, 0.0)
        if realized_today <= -(self.capital_inr * self.policy.max_daily_loss_pct):
            raise RiskLimitBlockedError(
                f"BLOCKED: Daily loss limit reached (realized today INR {realized_today:.2f})"
            )

        lot_size = self.rules.get_lot_size_rule(t_date).lot_size
        chosen_lots = (
            lots
            if lots is not None
            else self.compute_position_lots(
                as_of_date=t_date,
                entry_price=entry_price,
                stop_loss=stop_loss,
                delta=delta,
                underlying_price=underlying_price,
                instrument_kind=instrument_kind,
            )
        )
        if chosen_lots <= 0:
            raise RiskLimitBlockedError("BLOCKED: Position size is 0 lots under capital/risk limits")

        self.check_gap_stress(
            as_of_date=t_date,
            lots=chosen_lots,
            entry_price=entry_price,
            delta=delta,
            underlying_price=underlying_price,
            instrument_kind=instrument_kind,
        )

        pos = PaperPosition(
            trade_id=f"paper-{uuid.uuid4().hex[:12]}",
            signal_id=signal_id,
            opened_at=ts,
            instrument=instrument,
            instrument_kind=instrument_kind,
            lots=chosen_lots,
            lot_size=lot_size,
            entry_price=entry_price,
            stop_loss=stop_loss,
            target_1=target_1,
            delta=delta,
            underlying_price=underlying_price,
            is_demo=is_demo,
        )
        self.positions.append(pos)
        return pos

    def close_paper_trade(
        self,
        trade_id: str,
        *,
        closed_at: datetime,
        exit_price: float,
    ) -> PaperPosition:
        pos = next((p for p in self.positions if p.trade_id == trade_id and p.status == "OPEN"), None)
        if pos is None:
            raise ValueError(f"Open paper trade '{trade_id}' not found")
        ts = ensure_ist(closed_at)
        chg = compute_fno_charges(
            as_of_date=ts.date(),
            rules=self.rules,
            instrument_kind=pos.instrument_kind,
            lots=pos.lots,
            entry_price=pos.entry_price,
            exit_price=exit_price,
            lot_size_override=pos.lot_size,
        )
        gross = (exit_price - pos.entry_price) * pos.lots * pos.lot_size
        net = gross - chg.total_charges_and_slippage_inr
        pos.closed_at = ts
        pos.exit_price = exit_price
        pos.charges_inr = chg.total_charges_only_inr
        pos.slippage_inr = chg.slippage_inr
        pos.net_pnl_inr = round(net, 2)
        pos.status = "CLOSED"
        self.capital_inr = round(self.capital_inr + net, 2)
        self.daily_realized_pnl[ts.date()] = self.daily_realized_pnl.get(ts.date(), 0.0) + net
        return pos
