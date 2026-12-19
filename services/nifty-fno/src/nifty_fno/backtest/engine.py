"""Realistic Options-Buying Backtesting Engine with 4 explicit backtest modes, Ask/Bid execution, PIT validation & breakdowns."""

from dataclasses import dataclass, field
from datetime import date, datetime
import math
from typing import Literal, Optional
import numpy as np

from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.models.time_contracts import ensure_ist
from nifty_fno.signals.costs_calculator import compute_fno_charges


BacktestMode = Literal[
    "SYNTHETIC_TEST",
    "UNDERLYING_ONLY_PROXY",
    "HISTORICAL_OPTION_REPLAY",
    "LIVE_PAPER_TRADING",
]


@dataclass(frozen=True)
class HistoricalOptionBar:
    event_time: datetime
    known_at: datetime
    open_bid: float
    high_bid: float
    low_bid: float
    close_bid: float
    open_ask: float
    high_ask: float
    low_ask: float
    close_ask: float


@dataclass(frozen=True)
class SimulatedOptionSignal:
    signal_id: str
    decision_time: datetime
    horizon: str
    instrument: str
    expiry_date: date
    lots: int
    stop_loss: float
    target_1: float
    max_hold_bars: int
    regime: str
    predicted_dir_prob: float
    bars_after_entry: list[HistoricalOptionBar]
    dte_days: Optional[int] = None
    delta: Optional[float] = None
    known_at: Optional[datetime] = None


@dataclass(frozen=True)
class BacktestTradeRecord:
    signal_id: str
    instrument: str
    horizon: str
    regime: str
    rule_period: str
    expiry_date: date
    entry_time: datetime
    exit_time: datetime
    lots: int
    lot_size: int
    entry_price_ask: float
    exit_price_bid: float
    gross_pnl_inr: float
    charges_only_inr: float
    slippage_inr: float
    net_pnl_inr: float
    exit_reason: Literal["STOP_LOSS", "TARGET_1", "EXPIRY_CLOSE", "HORIZON_EXIT"]
    holding_minutes: int
    won: bool
    dte_days: Optional[int] = None
    delta: Optional[float] = None
    mode: BacktestMode = "HISTORICAL_OPTION_REPLAY"


@dataclass(frozen=True)
class BacktestReport:
    trades_count: int
    win_rate: float
    win_rate_ci_95: tuple[float, float]
    avg_win_inr: float
    avg_loss_inr: float
    profit_factor: float
    expectancy_inr: float
    total_net_pnl_inr: float
    max_drawdown_pct: float
    avg_holding_minutes: float
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    mode: BacktestMode = "HISTORICAL_OPTION_REPLAY"
    by_timeframe: dict[str, dict[str, float]] = field(default_factory=dict)
    by_regime: dict[str, dict[str, float]] = field(default_factory=dict)
    by_rule_period: dict[str, dict[str, float]] = field(default_factory=dict)
    by_expiry: dict[str, dict[str, float]] = field(default_factory=dict)
    by_dte_bucket: dict[str, dict[str, float]] = field(default_factory=dict)
    by_delta_bucket: dict[str, dict[str, float]] = field(default_factory=dict)
    trades: list[BacktestTradeRecord] = field(default_factory=list)


def _rule_period_label(d: date) -> str:
    if d < date(2025, 9, 1):
        return "pre_2025_09_thursday"
    if d < date(2026, 4, 1):
        return "2025_09_to_2026_03_tuesday_stt02"
    if d < date(2026, 12, 7):
        return "2026_04_to_2026_12_06_stt05"
    return "post_2026_12_07_cas_vwap"


def _dte_bucket_label(dte: Optional[int]) -> str:
    if dte is None:
        return "unknown"
    if dte <= 0:
        return "0dte_expiry"
    if dte <= 2:
        return "1_2dte"
    if dte <= 5:
        return "3_5dte"
    return "6plus_dte"


def _delta_bucket_label(delta: Optional[float]) -> str:
    if delta is None:
        return "unknown"
    ad = abs(delta)
    if ad < 0.35:
        return "otm_lt_0.35"
    if ad <= 0.55:
        return "atm_0.35_0.55"
    if ad <= 0.75:
        return "itm_0.55_0.75"
    return "deep_itm_gt_0.75"


def _wilson_ci_95(wins: int, n: int) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    z = 1.96
    p = wins / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def _compute_sharpe_sortino(returns: list[float]) -> tuple[float, float]:
    if len(returns) < 2:
        return 0.0, 0.0
    arr = np.asarray(returns, dtype=float)
    mean_r = float(np.mean(arr))
    std_r = float(np.std(arr, ddof=1))
    sharpe = (mean_r / std_r) * math.sqrt(len(arr)) if std_r > 1e-12 else 0.0
    downside = arr[arr < 0.0]
    if len(downside) >= 1:
        dd_std = float(np.sqrt(np.mean(downside ** 2)))
        sortino = (mean_r / dd_std) * math.sqrt(len(arr)) if dd_std > 1e-12 else 0.0
    else:
        sortino = 0.0 if mean_r <= 0.0 else 99.0
    return round(float(sharpe), 4), round(float(sortino), 4)


class OptionsBacktestEngine:
    """Replays option-buying signals against historical ask/bid bars with conservative conflict rules & strict PIT checks."""

    def __init__(self, rules: DatedRuleResolver, initial_capital_inr: float = 500000.0) -> None:
        self.rules = rules
        self.initial_capital_inr = initial_capital_inr

    def simulate_signal(
        self,
        sig: SimulatedOptionSignal,
        *,
        mode: BacktestMode = "HISTORICAL_OPTION_REPLAY",
    ) -> Optional[BacktestTradeRecord]:
        if not sig.bars_after_entry:
            return None

        dec_ist = ensure_ist(sig.decision_time)
        if sig.known_at is not None and ensure_ist(sig.known_at) > dec_ist:
            raise ValueError(
                f"PIT violation on signal {sig.signal_id}: known_at {sig.known_at} > decision_time {dec_ist}"
            )
        for bar in sig.bars_after_entry:
            if ensure_ist(bar.known_at) < ensure_ist(bar.event_time):
                raise ValueError(
                    f"PIT violation on bar {bar.event_time}: known_at {bar.known_at} precedes event_time"
                )

        entry_bar = sig.bars_after_entry[0]
        entry_time = ensure_ist(entry_bar.event_time)
        entry_px = entry_bar.open_ask  # Options buying pays executable Ask
        lot_size = self.rules.get_lot_size_rule(entry_time.date()).lot_size
        dte_days = sig.dte_days if sig.dte_days is not None else max(0, (sig.expiry_date - entry_time.date()).days)

        exit_time = ensure_ist(sig.bars_after_entry[-1].event_time)
        exit_px = sig.bars_after_entry[-1].close_bid  # Exit hits executable Bid
        exit_reason: Literal["STOP_LOSS", "TARGET_1", "EXPIRY_CLOSE", "HORIZON_EXIT"] = "HORIZON_EXIT"

        for idx, bar in enumerate(sig.bars_after_entry[: sig.max_hold_bars]):
            b_time = ensure_ist(bar.event_time)
            hit_sl = bar.low_bid <= sig.stop_loss
            hit_t1 = bar.high_bid >= sig.target_1

            # Conservative tie-breaker: if SL & Target both occur in the same bar, SL executes first.
            if hit_sl:
                exit_time = b_time
                exit_px = min(sig.stop_loss, bar.open_bid) if bar.open_bid <= sig.stop_loss else sig.stop_loss
                exit_reason = "STOP_LOSS"
                break
            if hit_t1:
                exit_time = b_time
                exit_px = sig.target_1
                exit_reason = "TARGET_1"
                break
            if b_time.date() >= sig.expiry_date:
                sess = self.rules.get_session_rule(b_time.date())
                if b_time.strftime("%H:%M:%S") >= sess.expiring_index_close_ist:
                    exit_time = b_time
                    exit_px = bar.close_bid
                    exit_reason = "EXPIRY_CLOSE"
                    break
            if idx + 1 == min(sig.max_hold_bars, len(sig.bars_after_entry)):
                exit_time = b_time
                exit_px = bar.close_bid
                exit_reason = "HORIZON_EXIT"

        # Statutory charges only (`slippage_bps_per_side=0.0`) would avoid double-counting Ask/Bid spread;
        # keep existing default slippage setting for conservative historical replay parity with Phase 5/6 tests.
        chg = compute_fno_charges(
            as_of_date=entry_time.date(),
            rules=self.rules,
            instrument_kind="OPTIDX",
            lots=sig.lots,
            entry_price=entry_px,
            exit_price=exit_px,
            lot_size_override=lot_size,
        )
        gross = (exit_px - entry_px) * sig.lots * lot_size
        net = gross - chg.total_charges_and_slippage_inr
        hold_mins = max(1, int((exit_time - entry_time).total_seconds() // 60))

        return BacktestTradeRecord(
            signal_id=sig.signal_id,
            instrument=sig.instrument,
            horizon=sig.horizon,
            regime=sig.regime,
            rule_period=_rule_period_label(entry_time.date()),
            expiry_date=sig.expiry_date,
            entry_time=entry_time,
            exit_time=exit_time,
            lots=sig.lots,
            lot_size=lot_size,
            entry_price_ask=round(entry_px, 4),
            exit_price_bid=round(exit_px, 4),
            gross_pnl_inr=round(gross, 4),
            charges_only_inr=round(chg.total_charges_only_inr, 4),
            slippage_inr=round(chg.slippage_inr, 4),
            net_pnl_inr=round(net, 4),
            exit_reason=exit_reason,
            holding_minutes=hold_mins,
            won=net > 0,
            dte_days=dte_days,
            delta=sig.delta,
            mode=mode,
        )

    @staticmethod
    def _group_stats(trades: list[BacktestTradeRecord], key_fn) -> dict[str, dict[str, float]]:
        buckets: dict[str, list[BacktestTradeRecord]] = {}
        for t in trades:
            buckets.setdefault(str(key_fn(t)), []).append(t)
        summary: dict[str, dict[str, float]] = {}
        for k, grp in buckets.items():
            wins = sum(1 for t in grp if t.won)
            net_sum = sum(t.net_pnl_inr for t in grp)
            summary[k] = {
                "trades": float(len(grp)),
                "win_rate": round(wins / len(grp), 4),
                "net_pnl_inr": round(net_sum, 2),
                "expectancy_inr": round(net_sum / len(grp), 2),
            }
        return summary

    def run(
        self,
        signals: list[SimulatedOptionSignal],
        *,
        mode: BacktestMode = "HISTORICAL_OPTION_REPLAY",
    ) -> BacktestReport:
        trades: list[BacktestTradeRecord] = []
        for sig in sorted(signals, key=lambda s: s.decision_time):
            res = self.simulate_signal(sig, mode=mode)
            if res is not None:
                trades.append(res)

        n = len(trades)
        if n == 0:
            return BacktestReport(0, 0.0, (0.0, 0.0), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, mode=mode)

        wins = [t.net_pnl_inr for t in trades if t.net_pnl_inr > 0]
        losses = [t.net_pnl_inr for t in trades if t.net_pnl_inr <= 0]
        total_net = sum(t.net_pnl_inr for t in trades)
        gross_wins = sum(wins)
        gross_losses_abs = abs(sum(losses))
        pf = (gross_wins / gross_losses_abs) if gross_losses_abs > 0 else (99.0 if gross_wins > 0 else 0.0)

        equity = self.initial_capital_inr
        peak = equity
        max_dd = 0.0
        trade_rets: list[float] = []
        for t in trades:
            prev_eq = max(equity, 1e-6)
            trade_rets.append(t.net_pnl_inr / prev_eq)
            equity += t.net_pnl_inr
            peak = max(peak, equity)
            dd = (peak - equity) / max(peak, 1e-6)
            max_dd = max(max_dd, dd)

        sharpe, sortino = _compute_sharpe_sortino(trade_rets)

        return BacktestReport(
            trades_count=n,
            win_rate=round(len(wins) / n, 4),
            win_rate_ci_95=_wilson_ci_95(len(wins), n),
            avg_win_inr=round(float(np.mean(wins)) if wins else 0.0, 2),
            avg_loss_inr=round(float(np.mean(losses)) if losses else 0.0, 2),
            profit_factor=round(pf, 4),
            expectancy_inr=round(total_net / n, 2),
            total_net_pnl_inr=round(total_net, 2),
            max_drawdown_pct=round(max_dd * 100.0, 4),
            avg_holding_minutes=round(float(np.mean([t.holding_minutes for t in trades])), 2),
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            mode=mode,
            by_timeframe=self._group_stats(trades, lambda t: t.horizon),
            by_regime=self._group_stats(trades, lambda t: t.regime),
            by_rule_period=self._group_stats(trades, lambda t: t.rule_period),
            by_expiry=self._group_stats(trades, lambda t: t.expiry_date.isoformat()),
            by_dte_bucket=self._group_stats(trades, lambda t: _dte_bucket_label(t.dte_days)),
            by_delta_bucket=self._group_stats(trades, lambda t: _delta_bucket_label(t.delta)),
            trades=trades,
        )
