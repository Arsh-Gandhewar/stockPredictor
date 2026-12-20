"""Phase 16: Cost-aware EOD option replay using real cached NSE OPTIDX bhavcopy.

Strictly HISTORICAL_OPTION_REPLAY — no live execution, no intraday bid/ask quotes,
no synthetic quote interpolation. Missing or illiquid contracts are skipped cleanly.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Literal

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
    require_entry_contracts_traded_gt: int
    lots: int
    slippage_pct_per_side: float
    horizons: dict[str, int]
    strategies: dict[str, dict[str, Any]]
    overlay_rules: dict[str, dict[str, Any]]
    seed: int
    alpha_family: float
    min_block_length: int
    n_boot_draws: int


def load_option_replay_config(path: Path) -> OptionReplayConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    cs = raw["contract_selection"]
    costs = raw["costs"]
    ev = raw["evaluation"]
    return OptionReplayConfig(
        schema_version=str(raw["schema_version"]),
        protocol_version=str(raw["protocol_version"]),
        mode=str(raw["mode"]),
        data_disclosure=str(raw["data_disclosure"]),
        symbol=str(cs["symbol"]),
        instrument_type=str(cs["instrument_type"]),
        min_entry_dte_calendar_days=int(cs["min_entry_dte_calendar_days"]),
        strike_step_pts=float(cs["strike_step_pts"]),
        require_entry_open_gt=float(cs["require_entry_open_gt"]),
        require_entry_contracts_traded_gt=int(cs["require_entry_contracts_traded_gt"]),
        lots=int(cs["lots"]),
        slippage_pct_per_side=float(costs["slippage_pct_per_side"]),
        horizons={str(k): int(v) for k, v in raw["horizons"].items()},
        strategies={str(k): dict(v) for k, v in raw["strategies"].items()},
        overlay_rules={str(k): dict(v) for k, v in raw.get("overlay_rules", {}).items()},
        seed=int(ev["seed"]),
        alpha_family=float(ev["alpha_family"]),
        min_block_length=int(ev["min_block_length"]),
        n_boot_draws=int(ev["n_boot_draws"]),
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
            slippage = entry_val * slippage_pct_per_side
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
            slippage = (buy_val + sell_val) * slippage_pct_per_side
    else:
        # Short mirror: sell at entry, buy back at exit.
        gross = entry_val - exit_val
        sell_val, buy_val = entry_val, exit_val
        if worthless_expiry:
            brokerage = float(chg.brokerage_flat_per_order_inr)
            stt = sell_val * chg.options_stt_sell_premium_rate
            exch_tx = sell_val * chg.options_exchange_tx_rate
            sebi_fee = sell_val * chg.sebi_turnover_rate
            stamp = 0.0
            gst = (brokerage + exch_tx + sebi_fee) * chg.gst_rate
            slippage = sell_val * slippage_pct_per_side
        else:
            bd = compute_fno_charges(
                as_of_date=exit_date,
                rules=rules,
                instrument_kind="OPTIDX",
                lots=lots,
                entry_price=float(exit_price),   # buy leg (closing short)
                exit_price=float(entry_price),   # sell leg (opening short)
                slippage_bps_per_side=0.0,
                lot_size_override=lot_size,
            )
            brokerage = bd.brokerage_inr
            stt = bd.stt_inr
            exch_tx = bd.exchange_tx_inr
            sebi_fee = bd.sebi_fee_inr
            stamp = bd.stamp_duty_inr
            gst = bd.gst_inr
            slippage = (buy_val + sell_val) * slippage_pct_per_side

    statutory = brokerage + stt + exch_tx + sebi_fee + stamp + gst
    net = gross - statutory - slippage
    ret_pct = (net / entry_val) * 100.0 if entry_val > 0.0 else 0.0
    return {
        "quantity": qty,
        "entry_notional_inr": round(entry_val, 6),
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
) -> tuple[float, float]:
    n = len(values)
    if n == 0:
        return (0.0, 0.0)
    if n == 1:
        v = float(values[0])
        return (v, v)
    b = max(1, min(int(block_length), n))
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / b))
    # Circular block indices for vectorised speed
    ext = np.concatenate([values, values[: b - 1]])
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    offsets = np.arange(b)
    idx = (starts[:, :, None] + offsets[None, None, :]).reshape(n_boot, -1)[:, :n]
    means = ext[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return (lo, hi)


def summarize_return_series(
    returns_pct: np.ndarray,
    *,
    seed: int = 42,
    min_block_length: int = 5,
    n_boot_draws: int = 5000,
    alpha: float = 0.05,
) -> dict[str, Any]:
    arr = np.asarray(returns_pct, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return {
            "n_trades": 0,
            "mean_net_return_pct": 0.0,
            "ci_low_pct": 0.0,
            "ci_high_pct": 0.0,
            "hit_rate_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "block_length_used": 0,
        }
    b = max(min_block_length, 1)
    b = min(b, max(1, n // 2))
    lo, hi = _moving_block_bootstrap_mean_ci(
        arr,
        block_length=b,
        n_boot=n_boot_draws,
        alpha=alpha,
        seed=seed,
    )
    eq = np.cumsum(arr)
    peaks = np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]
    max_dd = float(np.max(peaks - eq)) if len(eq) > 0 else 0.0
    return {
        "n_trades": int(n),
        "mean_net_return_pct": round(float(arr.mean()), 4),
        "ci_low_pct": round(lo, 4),
        "ci_high_pct": round(hi, 4),
        "hit_rate_pct": round(float((arr > 0.0).mean() * 100.0), 2),
        "max_drawdown_pct": round(max_dd, 2),
        "block_length_used": int(b),
    }


def evaluate_overlay_vs_baseline(
    overlay_returns_pct: np.ndarray,
    baseline_returns_pct: np.ndarray,
    *,
    seed: int = 42,
    min_block_length: int = 5,
    n_boot_draws: int = 5000,
    alpha: float = 0.05,
) -> dict[str, Any]:
    ov = np.asarray(overlay_returns_pct, dtype=float)
    bl = np.asarray(baseline_returns_pct, dtype=float)
    if len(ov) != len(bl) or len(ov) == 0:
        raise ValueError("Overlay and baseline arrays must have equal non-zero length")
    diff = ov - bl
    b = min(max(min_block_length, 1), max(1, len(diff) // 2))
    lo, hi = _moving_block_bootstrap_mean_ci(
        diff,
        block_length=b,
        n_boot=n_boot_draws,
        alpha=alpha,
        seed=seed,
    )
    cash_lo, cash_hi = _moving_block_bootstrap_mean_ci(
        ov,
        block_length=b,
        n_boot=n_boot_draws,
        alpha=alpha,
        seed=seed,
    )
    active_mask = ov != 0.0
    active_mean = float(ov[active_mask].mean()) if bool(active_mask.any()) else 0.0
    beats_cash = "BEATS_CASH" if cash_lo > 0.0 else "NO_EDGE_VS_CASH"
    if lo > 0.0 and cash_lo > 0.0:
        verdict = "VERIFIED_POSITIVE_OVERLAY"
    elif lo > 0.0:
        verdict = "LESS_LOSS_THAN_ALWAYS_LONG_ONLY"
    else:
        verdict = "NO_OVERLAY_IMPROVEMENT"
    return {
        "n_obs": int(len(diff)),
        "active_rate_pct": round(float(active_mask.mean() * 100.0), 2),
        "active_mean_net_return_pct": round(active_mean, 4),
        "overlay_mean_net_return_pct": round(float(ov.mean()), 4),
        "baseline_mean_net_return_pct": round(float(bl.mean()), 4),
        "mean_delta_pct": round(float(diff.mean()), 4),
        "ci_low_pct": round(lo, 4),
        "ci_high_pct": round(hi, 4),
        "vs_cash_ci_low_pct": round(cash_lo, 4),
        "vs_cash_ci_high_pct": round(cash_hi, 4),
        "beats_cash_verdict": beats_cash,
        "block_length_used": int(b),
        "verdict": verdict,
    }


def _build_option_index(
    fo_df: pd.DataFrame,
    *,
    symbol: str,
    instrument_type: str,
) -> tuple[dict[tuple[date, date, float, str], tuple[float, float, float, int]], dict[date, list[date]]]:
    mask = (fo_df["symbol"] == symbol) & (fo_df["instrument_type"] == instrument_type)
    sub = fo_df.loc[mask, [
        "trade_date",
        "expiry_date",
        "strike",
        "option_type",
        "open",
        "close",
        "settlement_price",
        "contracts_traded",
    ]].copy()
    sub["trade_date"] = pd.to_datetime(sub["trade_date"]).dt.date
    sub["expiry_date"] = pd.to_datetime(sub["expiry_date"]).dt.date
    sub["strike"] = sub["strike"].astype(float)
    sub["option_type"] = sub["option_type"].astype(str).str.upper()

    quote_map: dict[tuple[date, date, float, str], tuple[float, float, float, int]] = {}
    expiries_by_day: dict[date, set[date]] = {}
    for row in sub.itertuples(index=False):
        key = (row.trade_date, row.expiry_date, float(row.strike), row.option_type)
        o_px = float(row.open) if pd.notna(row.open) else float("nan")
        c_px = float(row.close) if pd.notna(row.close) else float("nan")
        s_px = float(row.settlement_price) if pd.notna(row.settlement_price) else float("nan")
        vol = int(row.contracts_traded) if pd.notna(row.contracts_traded) else 0
        quote_map[key] = (o_px, c_px, s_px, vol)
        expiries_by_day.setdefault(row.trade_date, set()).add(row.expiry_date)
    sorted_exp = {d: sorted(es) for d, es in expiries_by_day.items()}
    return quote_map, sorted_exp


def replay_option_strategies(
    *,
    fo_df: pd.DataFrame,
    spot_daily_df: pd.DataFrame,
    rules: DatedRuleResolver,
    cfg: OptionReplayConfig,
    horizons: dict[str, int] | None = None,
    strategies: list[str] | None = None,
) -> dict[str, Any]:
    """Replay pre-registered ATM option structures strictly on real EOD bhavcopy quotes."""
    hz_map = horizons if horizons is not None else cfg.horizons
    strat_list = strategies if strategies is not None else list(cfg.strategies.keys())

    quote_map, expiries_by_day = _build_option_index(
        fo_df,
        symbol=cfg.symbol,
        instrument_type=cfg.instrument_type,
    )
    spot = spot_daily_df.copy()
    spot["trade_date"] = pd.to_datetime(spot["trade_date"]).dt.date
    spot = spot.sort_values("trade_date").drop_duplicates("trade_date", keep="last").reset_index(drop=True)
    trading_days: list[date] = list(spot["trade_date"])
    spot_close_map = {td: float(cl) for td, cl in zip(spot["trade_date"], spot["close"].astype(float))}

    trades_out: dict[str, pd.DataFrame] = {}
    baselines_summary: dict[str, dict[str, Any]] = {}

    for h_name, k_days in hz_map.items():
        for s_name in strat_list:
            spec = cfg.strategies[s_name]
            side: Literal["long", "short"] = spec["side"]
            legs: list[str] = list(spec["legs"])
            info_only = bool(spec.get("informational_only", False))

            rows: list[dict[str, Any]] = []
            skips: dict[str, int] = {
                "no_expiry_ge_min_dte": 0,
                "missing_entry_contract": 0,
                "illiquid_entry": 0,
                "missing_exit_quote": 0,
            }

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

                # Check all legs strictly before executing
                leg_quotes: list[tuple[str, float, float]] = []
                skip_reason: str | None = None
                for opt_type in legs:
                    ent_q = quote_map.get((entry_date, expiry_date, atm_strike, opt_type))
                    if ent_q is None:
                        skip_reason = "missing_entry_contract"
                        break
                    e_open, _e_close, _e_settle, e_vol = ent_q
                    if (
                        not np.isfinite(e_open)
                        or e_open <= cfg.require_entry_open_gt
                        or e_vol <= cfg.require_entry_contracts_traded_gt
                    ):
                        skip_reason = "illiquid_entry"
                        break

                    ex_q = quote_map.get((exit_date, expiry_date, atm_strike, opt_type))
                    if ex_q is None:
                        skip_reason = "missing_exit_quote"
                        break
                    _x_open, x_close, x_settle, _x_vol = ex_q
                    if is_exp_exit:
                        exit_spot = spot_close_map.get(exit_date, float("nan"))
                        # NSE OPTIDX bhavcopy stores official final settlement index level S_T in settlement_price
                        # on expiry day (verified for both legacy & UDiFF), NOT option intrinsic premium.
                        if (
                            np.isfinite(x_settle)
                            and np.isfinite(exit_spot)
                            and exit_spot > 0.0
                            and abs(x_settle - exit_spot) / exit_spot < 0.10
                        ):
                            exit_px = (
                                max(0.0, x_settle - atm_strike)
                                if opt_type == "CE"
                                else max(0.0, atm_strike - x_settle)
                            )
                        else:
                            skip_reason = "missing_exit_quote"
                            break
                    else:
                        exit_px = x_close
                    if not np.isfinite(exit_px):
                        skip_reason = "missing_exit_quote"
                        break
                    leg_quotes.append((opt_type, e_open, max(0.0, exit_px)))

                if skip_reason is not None:
                    skips[skip_reason] += 1
                    continue

                tot_ent = 0.0
                tot_gross = 0.0
                tot_stat = 0.0
                tot_slip = 0.0
                tot_net = 0.0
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
                    tot_gross += float(lp["gross_pnl_inr"])
                    tot_stat += float(lp["statutory_charges_inr"])
                    tot_slip += float(lp["slippage_inr"])
                    tot_net += float(lp["net_pnl_inr"])

                net_ret_pct = (tot_net / tot_ent) * 100.0 if tot_ent > 0.0 else 0.0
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
                        "gross_pnl_inr": round(tot_gross, 2),
                        "statutory_charges_inr": round(tot_stat, 2),
                        "slippage_inr": round(tot_slip, 2),
                        "net_pnl_inr": round(tot_net, 2),
                        "net_return_pct": round(net_ret_pct, 4),
                    }
                )

            key = f"{h_name}__{s_name}"
            df_t = pd.DataFrame(rows)
            trades_out[key] = df_t
            rets = df_t["net_return_pct"].to_numpy(dtype=float) if not df_t.empty else np.array([], dtype=float)
            stats = summarize_return_series(
                rets,
                seed=cfg.seed,
                min_block_length=max(cfg.min_block_length, k_days),
                n_boot_draws=cfg.n_boot_draws,
                alpha=cfg.alpha_family,
            )
            stats.update(
                {
                    "horizon": h_name,
                    "structure": s_name,
                    "side": side,
                    "informational_only": info_only,
                    "n_skipped": int(sum(skips.values())),
                    "skip_reasons": skips,
                    "total_gross_pnl_inr": round(float(df_t["gross_pnl_inr"].sum()), 2) if not df_t.empty else 0.0,
                    "total_statutory_charges_inr": round(float(df_t["statutory_charges_inr"].sum()), 2) if not df_t.empty else 0.0,
                    "total_slippage_inr": round(float(df_t["slippage_inr"].sum()), 2) if not df_t.empty else 0.0,
                    "total_net_pnl_inr": round(float(df_t["net_pnl_inr"].sum()), 2) if not df_t.empty else 0.0,
                    "avg_entry_premium_inr": round(float(df_t["entry_price"].mean()), 2) if not df_t.empty else 0.0,
                }
            )
            baselines_summary[key] = stats

    return {
        "schema_version": cfg.schema_version,
        "protocol_version": cfg.protocol_version,
        "mode": cfg.mode,
        "data_disclosure": cfg.data_disclosure,
        "baselines": baselines_summary,
        "trades": trades_out,
    }
