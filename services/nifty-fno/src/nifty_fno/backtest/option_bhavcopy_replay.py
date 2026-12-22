"""Phase 19 (F3, F4, F5, F9): Cost-aware EOD option replay using real cached NSE OPTIDX bhavcopy.

Strictly HISTORICAL_OPTION_REPLAY — no live execution, no intraday bid/ask quotes.
Replaces cumulative-sum % drawdown with a fixed-capital INR equity curve + concurrency cap,
replaces cash-hiding overlay deltas with per-trade selection effect + clustered placebo tests,
adds gross/statutory/slippage/net decomposition + slippage sensitivity + break-even slippage,
and applies Holm-Bonferroni correction across all structure-horizon cells and overlays.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
import pandas as pd
import yaml

from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.signals.costs_calculator import compute_fno_charges


@dataclass(frozen=True)
class OptionReplayConfig:
    schema_version: str
    protocol_version: str
    mode: str
    data_disclosure: str
    symbol: str
    instrument_type: str
    min_entry_dte_calendar_days: int
    strike_step_pts: float
    require_entry_open_gt: float
    pre_decision_min_signal_day_oi: int
    lots: int
    slippage_pct_per_side: float
    slippage_grid_pct_per_side: tuple[float, ...]
    starting_capital_inr: float
    max_concurrent_positions: int
    horizons: dict[str, int]
    strategies: dict[str, dict[str, Any]]
    overlay_rules: dict[str, dict[str, Any]]
    seed: int
    alpha_family: float
    min_block_length: int
    min_block_length_multiplier_k: int
    n_boot_draws: int
    placebo_draws: int
    min_active_trades: int
    sizing_mode: str = "fixed_lot_unconstrained"


def load_option_replay_config(path: Path) -> OptionReplayConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    cs = raw["contract_selection"]
    costs = raw["costs"]
    ev = raw["evaluation"]
    sizing = raw.get("sizing", {})
    prim_slip = float(costs.get("primary_slippage_pct_per_side", costs.get("slippage_pct_per_side", 0.01)))
    grid_raw = costs.get("slippage_grid_pct_per_side", [0.0, 0.0025, 0.005, 0.01, 0.02])
    return OptionReplayConfig(
        schema_version=str(raw["schema_version"]),
        protocol_version=str(raw["protocol_version"]),
        mode=str(raw["mode"]),
        data_disclosure=str(raw["data_disclosure"]),
        symbol=str(cs["symbol"]),
        instrument_type=str(cs["instrument_type"]),
        min_entry_dte_calendar_days=int(cs["min_entry_dte_calendar_days"]),
        strike_step_pts=float(cs["strike_step_pts"]),
        require_entry_open_gt=float(cs.get("require_next_open_gt", cs.get("require_entry_open_gt", 0.05))),
        pre_decision_min_signal_day_oi=int(cs.get("pre_decision_min_signal_day_oi", 1)),
        lots=int(cs.get("lots", sizing.get("fixed_lots_per_trade", 1))),
        slippage_pct_per_side=prim_slip,
        slippage_grid_pct_per_side=tuple(float(x) for x in grid_raw),
        starting_capital_inr=float(sizing.get("starting_capital_inr", 500000.0)),
        max_concurrent_positions=int(sizing.get("max_concurrent_positions", 5)),
        horizons={str(k): int(v) for k, v in raw["horizons"].items()},
        strategies={str(k): dict(v) for k, v in raw["strategies"].items()},
        overlay_rules={str(k): dict(v) for k, v in raw.get("overlay_rules", {}).items()},
        seed=int(ev["seed"]),
        alpha_family=float(ev["alpha_family"]),
        min_block_length=int(ev.get("min_block_length_floor", ev.get("min_block_length", 5))),
        min_block_length_multiplier_k=int(ev.get("min_block_length_multiplier_k", 2)),
        n_boot_draws=int(ev["n_boot_draws"]),
        placebo_draws=int(ev.get("placebo_draws", 10000)),
        min_active_trades=int(ev.get("min_active_trades", 100)),
        sizing_mode=str(sizing.get("sizing_mode", "fixed_lot_unconstrained")),
    )


def compute_leg_pnl(
    *,
    entry_date: date,
    exit_date: date,
    side: Literal["long", "short"],
    entry_price: float,
    exit_price: float,
    is_expiry_settlement: bool,
    rules: DatedRuleResolver,
    slippage_pct_per_side: float,
    lots: int = 1,
) -> dict[str, float | int]:
    """Compute exact dated INR P&L for one option leg (zero double-counting of slippage)."""
    lot_size = rules.get_lot_size_rule(entry_date).lot_size
    qty = int(lots * lot_size)
    chg = rules.get_charges_rule(exit_date)

    entry_val = float(entry_price) * qty
    exit_val = max(0.0, float(exit_price)) * qty
    worthless_expiry = bool(is_expiry_settlement and exit_price <= 0.0)

    if side == "long":
        gross = exit_val - entry_val
        buy_val, sell_val = entry_val, exit_val
        if worthless_expiry:
            brokerage = float(chg.brokerage_flat_per_order_inr)
            stt = 0.0
            exch_tx = entry_val * chg.options_exchange_tx_rate
            sebi_fee = entry_val * chg.sebi_turnover_rate
            stamp = entry_val * chg.options_stamp_duty_buy_rate
            gst = (brokerage + exch_tx + sebi_fee) * chg.gst_rate
            slip_base = entry_val
        else:
            bd = compute_fno_charges(
                as_of_date=exit_date,
                rules=rules,
                instrument_kind="OPTIDX",
                lots=lots,
                entry_price=float(entry_price),
                exit_price=float(exit_price),
                slippage_bps_per_side=0.0,
                lot_size_override=lot_size,
            )
            brokerage = bd.brokerage_inr
            exch_tx = bd.exchange_tx_inr
            sebi_fee = bd.sebi_fee_inr
            stamp = bd.stamp_duty_inr
            gst = bd.gst_inr
            stt = sell_val * (chg.options_stt_exercise_rate if is_expiry_settlement else chg.options_stt_sell_premium_rate)
            slip_base = buy_val + sell_val
    else:
        gross = entry_val - exit_val
        sell_val, buy_val = entry_val, exit_val
        if worthless_expiry:
            brokerage = float(chg.brokerage_flat_per_order_inr)
            stt = sell_val * chg.options_stt_sell_premium_rate
            exch_tx = sell_val * chg.options_exchange_tx_rate
            sebi_fee = sell_val * chg.sebi_turnover_rate
            stamp = 0.0
            gst = (brokerage + exch_tx + sebi_fee) * chg.gst_rate
            slip_base = sell_val
        else:
            bd = compute_fno_charges(
                as_of_date=exit_date,
                rules=rules,
                instrument_kind="OPTIDX",
                lots=lots,
                entry_price=float(exit_price),
                exit_price=float(entry_price),
                slippage_bps_per_side=0.0,
                lot_size_override=lot_size,
            )
            brokerage = bd.brokerage_inr
            stt = bd.stt_inr
            exch_tx = bd.exchange_tx_inr
            sebi_fee = bd.sebi_fee_inr
            stamp = bd.stamp_duty_inr
            gst = bd.gst_inr
            slip_base = buy_val + sell_val

    slippage = slip_base * slippage_pct_per_side
    statutory = brokerage + stt + exch_tx + sebi_fee + stamp + gst
    net = gross - statutory - slippage
    ret_pct = (net / entry_val) * 100.0 if entry_val > 0.0 else 0.0
    return {
        "quantity": qty,
        "entry_notional_inr": round(entry_val, 6),
        "slippage_base_inr": round(slip_base, 6),
        "gross_pnl_inr": round(gross, 6),
        "brokerage_inr": round(brokerage, 6),
        "stt_inr": round(stt, 6),
        "exchange_tx_inr": round(exch_tx, 6),
        "sebi_fee_inr": round(sebi_fee, 6),
        "stamp_duty_inr": round(stamp, 6),
        "gst_inr": round(gst, 6),
        "statutory_charges_inr": round(statutory, 6),
        "slippage_inr": round(slippage, 6),
        "net_pnl_inr": round(net, 6),
        "net_return_pct": round(ret_pct, 6),
    }


def _moving_block_bootstrap_mean_ci(
    values: np.ndarray,
    *,
    block_length: int,
    n_boot: int,
    alpha: float,
    seed: int,
) -> tuple[float, float, float]:
    n = len(values)
    if n == 0:
        return (0.0, 0.0, 1.0)
    if n == 1:
        v = float(values[0])
        return (v, v, 1.0 if v <= 0.0 else 0.0)
    b = max(1, min(int(block_length), n))
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / b))
    ext = np.concatenate([values, values[: b - 1]])
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    offsets = np.arange(b)
    idx = (starts[:, :, None] + offsets[None, None, :]).reshape(n_boot, -1)[:, :n]
    means = ext[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    p_two_sided = float(2.0 * min(np.mean(means <= 0.0), np.mean(means >= 0.0)))
    return (lo, hi, min(1.0, max(0.0, p_two_sided)))


def resolve_slippage_from_spread_model(
    spread_model_path: Optional[Path],
    *,
    min_sessions: int = 60,
    fallback_pct: float = 0.01,
) -> tuple[float, str]:
    """Phase 23 (G1): Use measured spread model ONLY if recorded_sessions >= min_sessions; else 1% ASSUMED."""
    import json

    if spread_model_path is None or not spread_model_path.exists():
        return float(fallback_pct), "ASSUMED"
    try:
        data = json.loads(spread_model_path.read_text(encoding="utf-8"))
        n_sess = int(data.get("recorded_sessions", 0))
        med = data.get("overall_median_half_spread_pct")
        if n_sess >= int(min_sessions) and med is not None and np.isfinite(float(med)) and float(med) >= 0.0:
            return float(med), "MEASURED_QUOTES"
    except Exception:
        pass
    return float(fallback_pct), "ASSUMED"


def compute_break_even_slippages(df_t: pd.DataFrame) -> dict[str, Any]:
    """Phase 22 (G5): Compute break-even slippage (% per side) on BOTH INR-weighted and equal-weighted bases."""
    if df_t is None or df_t.empty:
        return {
            "break_even_slippage_inr_weighted_pct_per_side": None,
            "break_even_slippage_inr_weighted_status": "NOT_ACHIEVABLE",
            "break_even_slippage_equal_weighted_pct_per_side": None,
            "break_even_slippage_equal_weighted_status": "NOT_ACHIEVABLE",
        }
    gs_arr = (df_t["gross_pnl_inr"] - df_t["statutory_charges_inr"]).to_numpy(dtype=float)
    sb_arr = df_t["slippage_base_inr"].to_numpy(dtype=float)
    ent_arr = df_t["entry_notional_inr"].to_numpy(dtype=float)

    tot_sb = float(np.sum(sb_arr))
    be_inr = (float(np.sum(gs_arr)) / tot_sb * 100.0) if tot_sb > 0.0 else float("nan")
    inr_ok = bool(np.isfinite(be_inr) and be_inr >= 0.0)

    valid_eq = ent_arr > 0.0
    if bool(valid_eq.any()):
        mean_gs_pct = float(np.mean(gs_arr[valid_eq] / ent_arr[valid_eq]))
        mean_sb_pct = float(np.mean(sb_arr[valid_eq] / ent_arr[valid_eq]))
        be_eq = (mean_gs_pct / mean_sb_pct * 100.0) if mean_sb_pct > 0.0 else float("nan")
    else:
        be_eq = float("nan")
    eq_ok = bool(np.isfinite(be_eq) and be_eq >= 0.0)

    return {
        "break_even_slippage_inr_weighted_pct_per_side": round(be_inr, 4) if inr_ok else None,
        "break_even_slippage_inr_weighted_status": "ACHIEVABLE" if inr_ok else "NOT_ACHIEVABLE",
        "break_even_slippage_equal_weighted_pct_per_side": round(be_eq, 4) if eq_ok else None,
        "break_even_slippage_equal_weighted_status": "ACHIEVABLE" if eq_ok else "NOT_ACHIEVABLE",
    }


def compute_inr_equity_drawdown(
    trades_df: pd.DataFrame,
    *,
    starting_capital_inr: float = 500000.0,
    max_concurrent_positions: int = 5,
    sizing_mode: str = "fixed_lot_unconstrained",
) -> dict[str, Any]:
    """Fixed-capital INR equity curve with concurrency cap and optional ruin-aware halt (Phase 22 G3)."""
    if trades_df is None or trades_df.empty:
        return {
            "sizing_mode": sizing_mode,
            "starting_capital_inr": round(float(starting_capital_inr), 2),
            "ending_equity_inr": round(float(starting_capital_inr), 2),
            "min_equity_inr": round(float(starting_capital_inr), 2),
            "max_drawdown_inr": 0.0,
            "max_drawdown_pct_of_capital": 0.0,
            "ruin_at_trade": None,
            "ruin_label": None,
            "n_executed_with_cap": 0,
            "n_skipped_concurrency_cap": 0,
            "max_concurrent_positions": int(max_concurrent_positions),
        }

    ordered = trades_df.sort_values(["entry_date", "exit_date"]).reset_index(drop=True)
    active_exits: list[date] = []
    realized: list[tuple[date, float]] = []
    n_skipped_cap = 0
    ruin_at_trade: Optional[int] = None

    equity = float(starting_capital_inr)
    peak = equity
    min_eq = equity
    max_dd_inr = 0.0

    if sizing_mode == "fixed_fractional_ruin_aware":
        # Event-ordered simulation: settle exits <= entry_date before checking if equity can fund next premium
        open_positions: list[tuple[date, float]] = []
        for idx_t, row in enumerate(ordered.itertuples(index=False)):
            ent_d = row.entry_date
            ex_d = row.exit_date
            still_open: list[tuple[date, float]] = []
            for o_ex, o_pnl in sorted(open_positions, key=lambda x: x[0]):
                if o_ex <= ent_d:
                    equity += o_pnl
                    peak = max(peak, equity)
                    min_eq = min(min_eq, equity)
                    max_dd_inr = max(max_dd_inr, peak - equity)
                else:
                    still_open.append((o_ex, o_pnl))
            open_positions = still_open
            if len(open_positions) >= max_concurrent_positions:
                n_skipped_cap += 1
                continue
            req_prem = float(getattr(row, "entry_notional_inr", 0.0))
            if equity <= 0.0 or equity < req_prem:
                ruin_at_trade = idx_t + 1
                break
            open_positions.append((ex_d, float(row.net_pnl_inr)))
            realized.append((ex_d, float(row.net_pnl_inr)))

        for _o_ex, o_pnl in sorted(open_positions, key=lambda x: x[0]):
            equity += o_pnl
            peak = max(peak, equity)
            min_eq = min(min_eq, equity)
            max_dd_inr = max(max_dd_inr, peak - equity)

        dd_pct = min(100.0, (max_dd_inr / max(float(starting_capital_inr), 1.0)) * 100.0)
        return {
            "sizing_mode": sizing_mode,
            "starting_capital_inr": round(float(starting_capital_inr), 2),
            "ending_equity_inr": round(equity, 2),
            "min_equity_inr": round(max(0.0, min_eq), 2),
            "max_drawdown_inr": round(min(max_dd_inr, float(starting_capital_inr)), 2),
            "max_drawdown_pct_of_capital": round(dd_pct, 2),
            "ruin_at_trade": ruin_at_trade,
            "ruin_label": "account wiped out" if ruin_at_trade is not None else None,
            "n_executed_with_cap": int(len(realized)),
            "n_skipped_concurrency_cap": int(n_skipped_cap),
            "max_concurrent_positions": int(max_concurrent_positions),
        }

    for row in ordered.itertuples(index=False):
        ent_d = row.entry_date
        ex_d = row.exit_date
        active_exits = [d for d in active_exits if d >= ent_d]
        if len(active_exits) >= max_concurrent_positions:
            n_skipped_cap += 1
            continue
        active_exits.append(ex_d)
        realized.append((ex_d, float(row.net_pnl_inr)))

    realized.sort(key=lambda x: x[0])
    for _d, pnl in realized:
        equity += pnl
        if equity > peak:
            peak = equity
        if equity < min_eq:
            min_eq = equity
        dd = peak - equity
        if dd > max_dd_inr:
            max_dd_inr = dd

    dd_pct = (max_dd_inr / max(float(starting_capital_inr), 1.0)) * 100.0
    return {
        "sizing_mode": sizing_mode,
        "starting_capital_inr": round(float(starting_capital_inr), 2),
        "ending_equity_inr": round(equity, 2),
        "min_equity_inr": round(min_eq, 2),
        "max_drawdown_inr": round(max_dd_inr, 2),
        "max_drawdown_pct_of_capital": round(dd_pct, 2),
        "ruin_at_trade": None,
        "ruin_label": "account wiped out" if dd_pct > 100.0 else None,
        "n_executed_with_cap": int(len(realized)),
        "n_skipped_concurrency_cap": int(n_skipped_cap),
        "max_concurrent_positions": int(max_concurrent_positions),
    }


def _extract_run_lengths(mask: np.ndarray) -> tuple[list[int], list[int]]:
    """Return contiguous (on_lengths, off_lengths) preserving clustering."""
    if len(mask) == 0:
        return [], []
    on_lens: list[int] = []
    off_lens: list[int] = []
    cur_val = bool(mask[0])
    cur_len = 1
    for v in mask[1:]:
        bv = bool(v)
        if bv == cur_val:
            cur_len += 1
        else:
            (on_lens if cur_val else off_lens).append(cur_len)
            cur_val = bv
            cur_len = 1
    (on_lens if cur_val else off_lens).append(cur_len)
    return on_lens, off_lens


def _clustered_placebo_selection_effects(
    rets: np.ndarray,
    active_mask: np.ndarray,
    *,
    n_draws: int,
    seed: int,
) -> np.ndarray:
    """Generate `n_draws` random activation masks matching exact active count & run-length clustering."""
    n = len(rets)
    n_on = int(np.sum(active_mask))
    n_off = n - n_on
    total_sum = float(np.sum(rets))
    if n_on == 0 or n_off == 0:
        return np.zeros(n_draws, dtype=float)

    on_lens, off_lens = _extract_run_lengths(active_mask)
    rng = np.random.default_rng(seed)
    prefix = np.concatenate([[0.0], np.cumsum(rets)])
    effects = np.empty(n_draws, dtype=float)

    r_on = len(on_lens)
    on_arr = np.array(on_lens, dtype=int)
    if r_on == 1:
        max_start = max(0, n - n_on)
        starts = rng.integers(0, max_start + 1, size=n_draws)
        on_sums = prefix[starts + n_on] - prefix[starts]
        return (on_sums / n_on) - ((total_sum - on_sums) / n_off)

    # Distribute `n_off` slots across `r_on + 1` gaps (preserving interior >= 1 separation so runs stay distinct)
    min_interior = r_on - 1
    slack = max(0, n_off - min_interior)
    # Fast per-draw clustered construction using shuffled run lengths + random gap placement
    for d in range(n_draws):
        perm_on = on_arr[rng.permutation(r_on)]
        if slack > 0:
            # Split `slack` across `r_on + 1` gaps via sorted uniform cuts
            cuts = np.sort(rng.integers(0, slack + 1, size=r_on))
            gaps = np.diff(np.concatenate([[0], cuts, [slack]]))
        else:
            gaps = np.zeros(r_on + 1, dtype=int)
        pos = int(gaps[0])
        on_sum = 0.0
        for i in range(r_on):
            ln = int(perm_on[i])
            end = min(n, pos + ln)
            on_sum += float(prefix[end] - prefix[pos])
            pos = end + (1 if i < r_on - 1 else 0) + int(gaps[i + 1])
        effects[d] = (on_sum / n_on) - ((total_sum - on_sum) / n_off)
    return effects


def evaluate_overlay_vs_baseline(
    active_mask: np.ndarray,
    structure_returns_pct: np.ndarray,
    *,
    horizon_k: int = 1,
    seed: int = 42,
    min_block_length_floor: int = 5,
    min_block_length_multiplier_k: int = 2,
    n_boot_draws: int = 5000,
    placebo_draws: int = 10000,
    min_active_trades: int = 100,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """
    Phase 19 (F3): Per-trade selection-effect evaluation of an overlay mask on a fixed structure.
    Never compares active-only returns against an always-long series with zeros on flat days.
    Verdicts: VERIFIED_SELECTION_SKILL / NO_SELECTION_SKILL / INSUFFICIENT_TRADES.
    """
    mask = np.asarray(active_mask, dtype=bool)
    rets = np.asarray(structure_returns_pct, dtype=float)
    if len(mask) != len(rets) or len(rets) == 0:
        raise ValueError("active_mask and structure_returns_pct must have equal non-zero length")

    n_obs = len(rets)
    n_active = int(np.sum(mask))
    n_inactive = n_obs - n_active
    b = max(int(min_block_length_floor), int(min_block_length_multiplier_k) * max(1, int(horizon_k)))
    b = min(b, max(1, n_obs // 2))

    if n_active == 0 or n_inactive == 0:
        return {
            "n_obs": int(n_obs),
            "n_active": int(n_active),
            "n_inactive": int(n_inactive),
            "active_rate_pct": round(float(n_active / n_obs * 100.0), 2),
            "active_mean_net_return_pct": round(float(rets[mask].mean()) if n_active else 0.0, 4),
            "inactive_mean_net_return_pct": round(float(rets[~mask].mean()) if n_inactive else 0.0, 4),
            "selection_effect_pct": 0.0,
            "ci_low_pct": 0.0,
            "ci_high_pct": 0.0,
            "placebo_draws": int(placebo_draws),
            "placebo_p_value": 1.0,
            "block_length_used": int(b),
            "verdict": "INSUFFICIENT_TRADES",
        }

    act_mean = float(rets[mask].mean())
    inact_mean = float(rets[~mask].mean())
    sel_eff = act_mean - inact_mean

    # Block-bootstrap CI for selection effect using overlapping circular blocks of (ret, mask)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n_obs / b))
    ext_r = np.concatenate([rets, rets[: b - 1]])
    ext_m = np.concatenate([mask, mask[: b - 1]])
    starts = rng.integers(0, n_obs, size=(n_boot_draws, n_blocks))
    offsets = np.arange(b)
    idx = (starts[:, :, None] + offsets[None, None, :]).reshape(n_boot_draws, -1)[:, :n_obs]
    br = ext_r[idx]
    bm = ext_m[idx]
    cnt_on = bm.sum(axis=1)
    cnt_off = n_obs - cnt_on
    valid = (cnt_on > 0) & (cnt_off > 0)
    if bool(valid.any()):
        on_m = (br[valid] * bm[valid]).sum(axis=1) / cnt_on[valid]
        off_m = (br[valid] * (~bm[valid])).sum(axis=1) / cnt_off[valid]
        diffs = on_m - off_m
        ci_lo = float(np.quantile(diffs, alpha / 2.0))
        ci_hi = float(np.quantile(diffs, 1.0 - alpha / 2.0))
    else:
        ci_lo, ci_hi = sel_eff, sel_eff

    placebo_effs = _clustered_placebo_selection_effects(rets, mask, n_draws=placebo_draws, seed=seed + 17)
    p_placebo = float((1 + int(np.sum(placebo_effs >= sel_eff))) / (1 + placebo_draws))

    if n_active < min_active_trades:
        verdict = "INSUFFICIENT_TRADES"
    elif ci_lo > 0.0 and p_placebo < alpha:
        verdict = "VERIFIED_SELECTION_SKILL"
    else:
        verdict = "NO_SELECTION_SKILL"

    return {
        "n_obs": int(n_obs),
        "n_active": int(n_active),
        "n_inactive": int(n_inactive),
        "active_rate_pct": round(float(n_active / n_obs * 100.0), 2),
        "active_mean_net_return_pct": round(act_mean, 4),
        "inactive_mean_net_return_pct": round(inact_mean, 4),
        "selection_effect_pct": round(sel_eff, 4),
        "ci_low_pct": round(ci_lo, 4),
        "ci_high_pct": round(ci_hi, 4),
        "placebo_draws": int(placebo_draws),
        "placebo_p_value": round(p_placebo, 6),
        "block_length_used": int(b),
        "verdict": verdict,
    }


def apply_holm_bonferroni(p_values: dict[str, float], *, alpha_family: float = 0.05) -> dict[str, dict[str, Any]]:
    """Step-down Holm-Bonferroni correction across a dictionary of named p-values."""
    m = len(p_values)
    if m == 0:
        return {}
    ordered = sorted(p_values.items(), key=lambda kv: float(kv[1]))
    out: dict[str, dict[str, Any]] = {}
    stopped = False
    running_adj = 0.0
    for i, (k, p_raw) in enumerate(ordered):
        p = min(1.0, max(0.0, float(p_raw)))
        thr = alpha_family / (m - i)
        adj = min(1.0, (m - i) * p)
        running_adj = max(running_adj, adj)
        if not stopped and p <= thr:
            rej = True
        else:
            stopped = True
            rej = False
        out[k] = {
            "p_raw": round(p, 6),
            "p_adj": round(running_adj, 6),
            "threshold": round(thr, 6),
            "reject": rej,
        }
    return out


def _build_option_index(
    fo_df: pd.DataFrame,
    *,
    symbol: str,
    instrument_type: str,
) -> tuple[
    dict[tuple[date, date, float, str], tuple[float, float, float, int, int]],
    dict[date, list[date]],
]:
    mask = (fo_df["symbol"] == symbol) & (fo_df["instrument_type"] == instrument_type)
    cols = ["trade_date", "expiry_date", "strike", "option_type", "open", "close", "settlement_price", "contracts_traded"]
    if "open_interest" in fo_df.columns:
        cols.append("open_interest")
    sub = fo_df.loc[mask, cols].copy()
    sub["trade_date"] = pd.to_datetime(sub["trade_date"]).dt.date
    sub["expiry_date"] = pd.to_datetime(sub["expiry_date"]).dt.date
    sub["strike"] = sub["strike"].astype(float)
    sub["option_type"] = sub["option_type"].astype(str).str.upper()
    if "open_interest" not in sub.columns:
        sub["open_interest"] = np.nan

    quote_map: dict[tuple[date, date, float, str], tuple[float, float, float, int, int]] = {}
    expiries_by_day: dict[date, set[date]] = {}
    for row in sub.itertuples(index=False):
        key = (row.trade_date, row.expiry_date, float(row.strike), row.option_type)
        o_px = float(row.open) if pd.notna(row.open) else float("nan")
        c_px = float(row.close) if pd.notna(row.close) else float("nan")
        s_px = float(row.settlement_price) if pd.notna(row.settlement_price) else float("nan")
        vol = int(row.contracts_traded) if pd.notna(row.contracts_traded) else 0
        oi = int(row.open_interest) if pd.notna(row.open_interest) else 0
        quote_map[key] = (o_px, c_px, s_px, vol, oi)
        expiries_by_day.setdefault(row.trade_date, set()).add(row.expiry_date)
    return quote_map, {d: sorted(es) for d, es in expiries_by_day.items()}


def replay_option_strategies(
    *,
    fo_df: pd.DataFrame,
    spot_daily_df: pd.DataFrame,
    rules: DatedRuleResolver,
    cfg: OptionReplayConfig,
    horizons: Optional[dict[str, int]] = None,
    strategies: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Replay pre-registered ATM option structures strictly on real EOD bhavcopy quotes (v2)."""
    hz_map = horizons if horizons is not None else cfg.horizons
    strat_list = strategies if strategies is not None else list(cfg.strategies.keys())
    quote_map, expiries_by_day = _build_option_index(fo_df, symbol=cfg.symbol, instrument_type=cfg.instrument_type)

    spot = spot_daily_df.copy()
    spot["trade_date"] = pd.to_datetime(spot["trade_date"]).dt.date
    spot = spot.sort_values("trade_date").drop_duplicates("trade_date", keep="last").reset_index(drop=True)
    trading_days: list[date] = list(spot["trade_date"])
    spot_close_map = {td: float(cl) for td, cl in zip(spot["trade_date"], spot["close"].astype(float))}

    trades_out: dict[str, pd.DataFrame] = {}
    baselines_summary: dict[str, dict[str, Any]] = {}

    for h_name, k_days in hz_map.items():
        block_len = max(cfg.min_block_length, cfg.min_block_length_multiplier_k * k_days)
        for s_name in strat_list:
            spec = cfg.strategies[s_name]
            side: Literal["long", "short"] = spec["side"]
            legs: list[str] = list(spec["legs"])
            info_only = bool(spec.get("informational_only", False))

            rows: list[dict[str, Any]] = []
            skips: dict[str, int] = {
                "no_expiry_ge_min_dte": 0,
                "skipped_pre_decision_illiquid": 0,
                "skipped_no_trade_at_next_open": 0,
                "missing_exit_quote": 0,
            }
            flagged_last_settle_exit = 0

            for sig_idx in range(0, len(trading_days) - k_days):
                signal_date = trading_days[sig_idx]
                entry_idx = sig_idx + 1
                sched_exit_idx = entry_idx + k_days - 1
                if sched_exit_idx >= len(trading_days):
                    break
                entry_date = trading_days[entry_idx]
                sched_exit_date = trading_days[sched_exit_idx]

                avail_exps = expiries_by_day.get(entry_date, [])
                eligible = [e for e in avail_exps if (e - entry_date).days >= cfg.min_entry_dte_calendar_days]
                if not eligible:
                    skips["no_expiry_ge_min_dte"] += 1
                    continue
                expiry_date = eligible[0]

                ref_spot = spot_close_map[signal_date]
                atm_strike = round(ref_spot / cfg.strike_step_pts) * cfg.strike_step_pts
                is_exp_exit = expiry_date <= sched_exit_date
                exit_date = expiry_date if is_exp_exit else sched_exit_date
                exit_idx_bound = min(len(trading_days) - 1, trading_days.index(exit_date)) if exit_date in trading_days else sched_exit_idx

                leg_quotes: list[tuple[str, float, float]] = []
                skip_reason: Optional[str] = None
                used_last_settle = False
                for opt_type in legs:
                    # F9: pre-decision liquidity check strictly on signal_date (no same-day entry volume lookahead!)
                    sig_q = quote_map.get((signal_date, expiry_date, atm_strike, opt_type))
                    if sig_q is not None and sig_q[4] < cfg.pre_decision_min_signal_day_oi:
                        skip_reason = "skipped_pre_decision_illiquid"
                        break

                    ent_q = quote_map.get((entry_date, expiry_date, atm_strike, opt_type))
                    if ent_q is None:
                        skip_reason = "skipped_no_trade_at_next_open"
                        break
                    e_open, _e_close, _e_settle, _e_vol, _e_oi = ent_q
                    if not np.isfinite(e_open) or e_open <= cfg.require_entry_open_gt:
                        skip_reason = "skipped_no_trade_at_next_open"
                        break

                    ex_q = quote_map.get((exit_date, expiry_date, atm_strike, opt_type))
                    if ex_q is not None:
                        _x_open, x_close, x_settle, _x_vol, _x_oi = ex_q
                        if is_exp_exit:
                            exit_spot = spot_close_map.get(exit_date, float("nan"))
                            if np.isfinite(x_settle) and np.isfinite(exit_spot) and exit_spot > 0.0 and abs(x_settle - exit_spot) / exit_spot < 0.10:
                                exit_px = max(0.0, x_settle - atm_strike) if opt_type == "CE" else max(0.0, atm_strike - x_settle)
                            else:
                                skip_reason = "missing_exit_quote"
                                break
                        else:
                            exit_px = x_close if np.isfinite(x_close) else x_settle
                    else:
                        # F9: missing exit quote -> look back to last known settlement price in [entry_date, exit_date] & flag
                        if is_exp_exit:
                            skip_reason = "missing_exit_quote"
                            break
                        fallback_px = float("nan")
                        for back_i in range(exit_idx_bound, entry_idx - 1, -1):
                            bq = quote_map.get((trading_days[back_i], expiry_date, atm_strike, opt_type))
                            if bq is not None:
                                _bo, bc, bs, _bv, _boi = bq
                                cand = bs if np.isfinite(bs) else bc
                                if np.isfinite(cand):
                                    fallback_px = float(cand)
                                    break
                        if not np.isfinite(fallback_px):
                            skip_reason = "missing_exit_quote"
                            break
                        exit_px = fallback_px
                        used_last_settle = True

                    if not np.isfinite(exit_px):
                        skip_reason = "missing_exit_quote"
                        break
                    leg_quotes.append((opt_type, e_open, max(0.0, exit_px)))

                if skip_reason is not None:
                    skips[skip_reason] += 1
                    continue
                if used_last_settle:
                    flagged_last_settle_exit += 1

                tot_ent = tot_slip_base = tot_gross = tot_stat = tot_slip = tot_net = 0.0
                qty_val = 0
                for _opt_type, e_open, exit_px in leg_quotes:
                    lp = compute_leg_pnl(
                        entry_date=entry_date,
                        exit_date=exit_date,
                        side=side,
                        entry_price=e_open,
                        exit_price=exit_px,
                        is_expiry_settlement=is_exp_exit,
                        rules=rules,
                        slippage_pct_per_side=cfg.slippage_pct_per_side,
                        lots=cfg.lots,
                    )
                    qty_val = int(lp["quantity"])
                    tot_ent += float(lp["entry_notional_inr"])
                    tot_slip_base += float(lp["slippage_base_inr"])
                    tot_gross += float(lp["gross_pnl_inr"])
                    tot_stat += float(lp["statutory_charges_inr"])
                    tot_slip += float(lp["slippage_inr"])
                    tot_net += float(lp["net_pnl_inr"])

                inv_ent = (100.0 / tot_ent) if tot_ent > 0.0 else 0.0
                rows.append(
                    {
                        "signal_date": signal_date,
                        "entry_date": entry_date,
                        "exit_date": exit_date,
                        "expiry_date": expiry_date,
                        "is_expiry_settlement": bool(is_exp_exit),
                        "strike": float(atm_strike),
                        "quantity": qty_val,
                        "entry_price": round(tot_ent / max(1, qty_val), 4),
                        "entry_notional_inr": round(tot_ent, 2),
                        "slippage_base_inr": round(tot_slip_base, 2),
                        "gross_pnl_inr": round(tot_gross, 2),
                        "statutory_charges_inr": round(tot_stat, 2),
                        "slippage_inr": round(tot_slip, 2),
                        "net_pnl_inr": round(tot_net, 2),
                        "gross_return_pct": round(tot_gross * inv_ent, 4),
                        "statutory_pct": round(tot_stat * inv_ent, 4),
                        "slippage_pct": round(tot_slip * inv_ent, 4),
                        "net_return_pct": round(tot_net * inv_ent, 4),
                    }
                )

            key = f"{h_name}__{s_name}"
            df_t = pd.DataFrame(rows)
            trades_out[key] = df_t
            if df_t.empty:
                baselines_summary[key] = {
                    "horizon": h_name,
                    "structure": s_name,
                    "side": side,
                    "informational_only": info_only,
                    "n_trades": 0,
                    "n_skipped": int(sum(skips.values())),
                    "skip_reasons": skips,
                    "flagged_last_settle_exit": int(flagged_last_settle_exit),
                    "p_value_raw": 1.0,
                }
                continue

            rets = df_t["net_return_pct"].to_numpy(dtype=float)
            lo, hi, p_two = _moving_block_bootstrap_mean_ci(
                rets,
                block_length=min(block_len, max(1, len(rets) // 2)),
                n_boot=cfg.n_boot_draws,
                alpha=cfg.alpha_family,
                seed=cfg.seed,
            )
            dd = compute_inr_equity_drawdown(
                df_t,
                starting_capital_inr=cfg.starting_capital_inr,
                max_concurrent_positions=cfg.max_concurrent_positions,
                sizing_mode=cfg.sizing_mode,
            )
            be_map = compute_break_even_slippages(df_t)
            be_slip = be_map["break_even_slippage_inr_weighted_pct_per_side"]
            sens: dict[str, dict[str, float]] = {}
            ent_arr = df_t["entry_notional_inr"].to_numpy(dtype=float)
            gs_arr = (df_t["gross_pnl_inr"] - df_t["statutory_charges_inr"]).to_numpy(dtype=float)
            sb_arr = df_t["slippage_base_inr"].to_numpy(dtype=float)
            for s_lvl in cfg.slippage_grid_pct_per_side:
                net_s = gs_arr - s_lvl * sb_arr
                ret_s = np.where(ent_arr > 0, (net_s / ent_arr) * 100.0, 0.0)
                sens[f"{s_lvl * 100.0:.2f}%"] = {
                    "mean_net_return_pct": round(float(np.mean(ret_s)), 4),
                    "total_net_pnl_inr": round(float(np.sum(net_s)), 2),
                }

            baselines_summary[key] = {
                "horizon": h_name,
                "structure": s_name,
                "side": side,
                "informational_only": info_only,
                "n_trades": int(len(df_t)),
                "n_skipped": int(sum(skips.values())),
                "skip_reasons": skips,
                "flagged_last_settle_exit": int(flagged_last_settle_exit),
                "gross_mean_pct": round(float(df_t["gross_return_pct"].mean()), 4),
                "statutory_mean_pct": round(float(df_t["statutory_pct"].mean()), 4),
                "slippage_mean_pct": round(float(df_t["slippage_pct"].mean()), 4),
                "net_mean_pct": round(float(rets.mean()), 4),
                "mean_net_return_pct": round(float(rets.mean()), 4),
                "ci_low_pct": round(lo, 4),
                "ci_high_pct": round(hi, 4),
                "p_value_raw": round(p_two, 6),
                "hit_rate_pct": round(float((rets > 0.0).mean() * 100.0), 2),
                "block_length_used": int(min(block_len, max(1, len(rets) // 2))),
                "slippage_sensitivity": sens,
                "break_even_slippage_pct_per_side": be_slip,
                **be_map,
                **dd,
                "total_gross_pnl_inr": round(float(df_t["gross_pnl_inr"].sum()), 2),
                "total_statutory_charges_inr": round(float(df_t["statutory_charges_inr"].sum()), 2),
                "total_slippage_inr": round(float(df_t["slippage_inr"].sum()), 2),
                "total_net_pnl_inr": round(float(df_t["net_pnl_inr"].sum()), 2),
                "avg_entry_premium_inr": round(float(df_t["entry_price"].mean()), 2),
            }

    return {
        "schema_version": cfg.schema_version,
        "protocol_version": cfg.protocol_version,
        "mode": cfg.mode,
        "data_disclosure": cfg.data_disclosure,
        "baselines": baselines_summary,
        "trades": trades_out,
    }
