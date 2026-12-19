"""Paper trading ledger with risk-based sizing, portfolio/correlated caps, expiry guardrails, circuit breakers & kill switch."""

from dataclasses import dataclass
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
    max_portfolio_exposure_pct: float = 0.50
    max_correlated_exposure_pct: float = 0.35
    max_spread_pct: float = 0.035
    max_quote_age_sec: float = 300.0
    expiry_day_max_lots: int = 2
    max_drift_psi: float = 0.25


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
    direction_tag: Optional[Literal["BULLISH", "BEARISH"]] = None


class RiskLimitBlockedError(RuntimeError):
    """Raised when paper trade violates any risk cap, expiry rule, circuit breaker, or kill switch."""


class PaperTradingLedger:
    """Simulated-only paper ledger; zero real broker order placement ever exists. Expected return never overrides risk."""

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

    def _open_exposure_inr(self, *, direction_tag: Optional[str] = None) -> float:
        total = 0.0
        for p in self.positions:
            if p.status != "OPEN":
                continue
            if direction_tag is not None and p.direction_tag != direction_tag:
                continue
            total += p.entry_price * p.lots * p.lot_size
        return total

    def compute_position_lots(
        self,
        *,
        as_of_date: date,
        entry_price: float,
        stop_loss: float,
        delta: float = 0.5,
        underlying_price: float = 24000.0,
        instrument_kind: Literal["OPTIDX", "FUTIDX"] = "OPTIDX",
        is_expiry_day: bool = False,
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

        if is_expiry_day:
            max_lots = min(max_lots, self.policy.expiry_day_max_lots)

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
        direction_tag: Optional[Literal["BULLISH", "BEARISH"]] = None,
        is_expiry_day: bool = False,
        bid: Optional[float] = None,
        ask: Optional[float] = None,
        quote_timestamp: Optional[datetime] = None,
        calibration_degraded: bool = False,
        feature_drift_psi: Optional[float] = None,
        expected_return_hint: Optional[float] = None,  # Explicitly ignored by risk controls
    ) -> PaperPosition:
        _ = expected_return_hint  # Expected return may NEVER override risk controls.

        if self.kill_switch_active:
            raise RiskLimitBlockedError(f"BLOCKED: Kill switch active ({self.kill_switch_reason})")
        if calibration_degraded:
            raise RiskLimitBlockedError("BLOCKED: Calibration circuit breaker active (degraded model).")
        if feature_drift_psi is not None and feature_drift_psi > self.policy.max_drift_psi:
            raise RiskLimitBlockedError(
                f"BLOCKED: Feature drift PSI {feature_drift_psi:.3f} exceeds max {self.policy.max_drift_psi:.3f}."
            )

        ts = ensure_ist(opened_at)
        t_date = ts.date()

        if quote_timestamp is not None:
            age_sec = (ts - ensure_ist(quote_timestamp)).total_seconds()
            if age_sec > self.policy.max_quote_age_sec:
                raise RiskLimitBlockedError(
                    f"BLOCKED: Stale quote circuit breaker ({age_sec:.1f}s > {self.policy.max_quote_age_sec:.1f}s)."
                )
        if bid is not None and ask is not None and ask > 0:
            if ask < bid:
                raise RiskLimitBlockedError("BLOCKED: Inverted bid/ask quote.")
            spread_pct = (ask - bid) / ask
            if spread_pct > self.policy.max_spread_pct:
                raise RiskLimitBlockedError(
                    f"BLOCKED: Spread expansion protection ({spread_pct:.2%} > {self.policy.max_spread_pct:.2%})."
                )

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
                is_expiry_day=is_expiry_day,
            )
        )
        if chosen_lots <= 0:
            raise RiskLimitBlockedError("BLOCKED: Position size is 0 lots under capital/risk limits")
        if is_expiry_day and chosen_lots > self.policy.expiry_day_max_lots:
            raise RiskLimitBlockedError(
                f"BLOCKED: Expiry-day lot guardrail ({chosen_lots} lots > max {self.policy.expiry_day_max_lots})."
            )

        new_exposure = entry_price * chosen_lots * lot_size
        total_exposure = self._open_exposure_inr() + new_exposure
        if total_exposure > self.capital_inr * self.policy.max_portfolio_exposure_pct:
            raise RiskLimitBlockedError(
                f"BLOCKED: Portfolio exposure INR {total_exposure:.2f} exceeds "
                f"cap INR {self.capital_inr * self.policy.max_portfolio_exposure_pct:.2f}."
            )

        inferred_dir: Optional[Literal["BULLISH", "BEARISH"]] = direction_tag
        if inferred_dir is None:
            if instrument.endswith("-CE"):
                inferred_dir = "BULLISH"
            elif instrument.endswith("-PE"):
                inferred_dir = "BEARISH"
        if inferred_dir is not None:
            corr_exposure = self._open_exposure_inr(direction_tag=inferred_dir) + new_exposure
            if corr_exposure > self.capital_inr * self.policy.max_correlated_exposure_pct:
                raise RiskLimitBlockedError(
                    f"BLOCKED: Correlated {inferred_dir} exposure INR {corr_exposure:.2f} exceeds "
                    f"cap INR {self.capital_inr * self.policy.max_correlated_exposure_pct:.2f}."
                )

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
            direction_tag=inferred_dir,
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
