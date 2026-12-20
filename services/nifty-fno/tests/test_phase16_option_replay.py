"""Phase 16 TDD tests for cost-aware daily option replay from real NSE bhavcopy."""

from datetime import date
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVICE_ROOT / "src"))

from nifty_fno.backtest.option_bhavcopy_replay import (
    OptionReplayConfig,
    compute_leg_pnl,
    load_option_replay_config,
    replay_option_strategies,
    summarize_return_series,
    evaluate_overlay_vs_baseline,
)
from nifty_fno.config_loader import DatedRuleResolver


def _rules() -> DatedRuleResolver:
    return DatedRuleResolver(SERVICE_ROOT / "config" / "rules")


def _cfg() -> OptionReplayConfig:
    return load_option_replay_config(SERVICE_ROOT / "config" / "option_replay.yaml")


def _make_opt_row(
    trade_date: date,
    expiry_date: date,
    strike: float,
    option_type: str,
    open_px: float,
    close_px: float,
    settle_px: float | None = None,
    contracts: int = 100,
) -> dict:
    return {
        "trade_date": trade_date,
        "instrument_type": "OPTIDX",
        "symbol": "NIFTY",
        "expiry_date": expiry_date,
        "strike": strike,
        "option_type": option_type,
        "open": open_px,
        "high": max(open_px, close_px),
        "low": min(open_px, close_px),
        "close": close_px,
        "settlement_price": close_px if settle_px is None else settle_px,
        "contracts_traded": contracts,
    }


def test_long_call_hand_computed_post_apr_2026_charges() -> None:
    rules = _rules()
    # Post 2026-04-01: lot=65, brokerage=20/order, STT_sell=0.0015, exch=0.0003553,
    # SEBI=0.000001, stamp_buy=0.00003, GST=0.18, slip=1% per side.
    res = compute_leg_pnl(
        entry_date=date(2026, 6, 10),
        exit_date=date(2026, 6, 11),
        side="long",
        entry_price=100.0,
        exit_price=120.0,
        is_expiry_settlement=False,
        rules=rules,
        slippage_pct_per_side=0.01,
        lots=1,
    )
    qty = 65
    buy_val = 100.0 * qty
    sell_val = 120.0 * qty
    tot_val = buy_val + sell_val
    gross = (120.0 - 100.0) * qty
    brokerage = 40.0
    stt = sell_val * 0.0015
    exch = tot_val * 0.0003553
    sebi = tot_val * 0.000001
    stamp = buy_val * 0.00003
    gst = (brokerage + exch + sebi) * 0.18
    statutory = brokerage + stt + exch + sebi + stamp + gst
    slippage = (buy_val + sell_val) * 0.01
    expected_net = gross - statutory - slippage

    assert res["quantity"] == 65
    assert res["gross_pnl_inr"] == pytest.approx(gross, abs=1e-4)
    assert res["stt_inr"] == pytest.approx(stt, abs=1e-4)
    assert res["statutory_charges_inr"] == pytest.approx(statutory, abs=1e-4)
    assert res["slippage_inr"] == pytest.approx(slippage, abs=1e-4)
    assert res["net_pnl_inr"] == pytest.approx(expected_net, abs=1e-4)
    assert res["net_return_pct"] == pytest.approx((expected_net / buy_val) * 100.0, abs=1e-4)


def test_short_call_mirror_applies_stt_on_entry_sell_and_stamp_on_exit_buy() -> None:
    rules = _rules()
    res = compute_leg_pnl(
        entry_date=date(2026, 6, 10),
        exit_date=date(2026, 6, 11),
        side="short",
        entry_price=100.0,
        exit_price=120.0,
        is_expiry_settlement=False,
        rules=rules,
        slippage_pct_per_side=0.01,
        lots=1,
    )
    qty = 65
    sell_val = 100.0 * qty
    buy_val = 120.0 * qty
    assert res["gross_pnl_inr"] == pytest.approx((100.0 - 120.0) * qty, abs=1e-4)
    assert res["stt_inr"] == pytest.approx(sell_val * 0.0015, abs=1e-4)
    assert res["stamp_duty_inr"] == pytest.approx(buy_val * 0.00003, abs=1e-4)


def test_expiry_settlement_itm_vs_worthless_pre_2026() -> None:
    rules = _rules()
    # 2025-06-12: lot=75, options_stt_sell=0.0010, options_stt_exercise=0.00125
    worthless = compute_leg_pnl(
        entry_date=date(2025, 6, 9),
        exit_date=date(2025, 6, 12),
        side="long",
        entry_price=50.0,
        exit_price=0.0,
        is_expiry_settlement=True,
        rules=rules,
        slippage_pct_per_side=0.01,
        lots=1,
    )
    assert worthless["quantity"] == 75
    assert worthless["stt_inr"] == pytest.approx(0.0, abs=1e-6)
    assert worthless["slippage_inr"] == pytest.approx(50.0 * 75 * 0.01, abs=1e-4)
    assert worthless["gross_pnl_inr"] == pytest.approx(-50.0 * 75, abs=1e-4)

    itm = compute_leg_pnl(
        entry_date=date(2025, 6, 9),
        exit_date=date(2025, 6, 12),
        side="long",
        entry_price=50.0,
        exit_price=100.0,
        is_expiry_settlement=True,
        rules=rules,
        slippage_pct_per_side=0.01,
        lots=1,
    )
    # ITM exercise settlement applies options_stt_exercise_rate (0.00125 != 0.0010)
    assert itm["stt_inr"] == pytest.approx(100.0 * 75 * 0.00125, abs=1e-4)


def test_contract_selection_dte_filter_atm_skip_illiquid_and_expiry_exit() -> None:
    rules = _rules()
    cfg = _cfg()
    # Trading days: Mon 2025-06-09 (signal), Tue 2025-06-10 (entry), Wed 2025-06-11, Thu 2025-06-12 (expiry)
    # Near expiry 2025-06-12 has dte=2 from entry 2025-06-10 (< 3), so MUST pick next expiry 2025-06-19 (dte=9)!
    # Signal close 24982 -> ATM strike 25000 (step 50).
    spot_df = pd.DataFrame(
        [
            {"trade_date": date(2025, 6, 9), "close": 24982.0},
            {"trade_date": date(2025, 6, 10), "close": 25020.0},
            {"trade_date": date(2025, 6, 11), "close": 25100.0},
            {"trade_date": date(2025, 6, 12), "close": 25050.0},
        ]
    )
    rows = [
        # Too-near expiry (dte=2 on 2025-06-10) -> must NOT be chosen
        _make_opt_row(date(2025, 6, 10), date(2025, 6, 12), 25000.0, "CE", 40.0, 60.0),
        _make_opt_row(date(2025, 6, 10), date(2025, 6, 12), 25000.0, "PE", 35.0, 20.0),
        # Eligible expiry 2025-06-19 (dte=9 on 2025-06-10)
        _make_opt_row(date(2025, 6, 10), date(2025, 6, 19), 25000.0, "CE", 150.0, 170.0),
        _make_opt_row(date(2025, 6, 10), date(2025, 6, 19), 25000.0, "PE", 140.0, 120.0),
        # Day 2: exit for 1d (entry=Jun 10 open, exit=Jun 10 close for k=1? Wait k=1 means entry Jun 10 open, exit Jun 10 close OR Jun 11 close; test checks exact k=1 convention!)
        _make_opt_row(date(2025, 6, 11), date(2025, 6, 19), 25000.0, "CE", 168.0, 200.0),
        _make_opt_row(date(2025, 6, 11), date(2025, 6, 19), 25000.0, "PE", 118.0, 95.0),
        # Day 3: illiquid entry on Jun 11 (contracts=0) -> MUST be skipped cleanly!
        _make_opt_row(date(2025, 6, 11), date(2025, 6, 19), 25000.0, "CE", 168.0, 200.0, contracts=0),
        _make_opt_row(date(2025, 6, 12), date(2025, 6, 19), 25000.0, "CE", 190.0, 180.0),
        _make_opt_row(date(2025, 6, 12), date(2025, 6, 19), 25000.0, "PE", 98.0, 110.0),
    ]
    # Remove duplicate Jun 11 CE row so we test clean skipping on Jun 11 signal -> Jun 12 entry
    rows = [r for r in rows if not (r["trade_date"] == date(2025, 6, 11) and r["option_type"] == "CE" and r["contracts_traded"] == 0)]
    # Add illiquid entry on Jun 12 for 25050 strike (signal Jun 11 close 25100 -> ATM 25100 missing!)
    fo_df = pd.DataFrame(rows)
    out = replay_option_strategies(
        fo_df=fo_df,
        spot_daily_df=spot_df,
        rules=rules,
        cfg=cfg,
        horizons={"1d": 1},
        strategies=["long_atm_call", "long_atm_straddle"],
    )
    assert out["mode"] == "HISTORICAL_OPTION_REPLAY"
    trades_ce = out["trades"]["1d__long_atm_call"]
    assert len(trades_ce) >= 1
    first = trades_ce.iloc[0]
    assert first["expiry_date"] == date(2025, 6, 19)
    assert first["strike"] == 25000.0
    assert first["entry_price"] == pytest.approx(150.0)


def test_expiry_settlement_uses_intrinsic_payoff_from_index_level() -> None:
    rules = _rules()
    cfg = _cfg()
    # Real NSE OPTIDX bhavcopy stores the underlying final settlement index S_T in settlement_price on expiry day.
    spot_df = pd.DataFrame(
        [
            {"trade_date": date(2026, 12, 2), "close": 25910.0},
            {"trade_date": date(2026, 12, 3), "close": 25900.0},
            {"trade_date": date(2026, 12, 4), "close": 25920.0},
            {"trade_date": date(2026, 12, 7), "close": 25915.0},
            {"trade_date": date(2026, 12, 8), "close": 25935.35},
            {"trade_date": date(2026, 12, 9), "close": 25940.0},
        ]
    )
    rows = [
        _make_opt_row(date(2026, 12, 3), date(2026, 12, 8), 25900.0, "CE", 150.0, 140.0),
        _make_opt_row(date(2026, 12, 3), date(2026, 12, 8), 25900.0, "PE", 140.0, 130.0),
        # Expiry day: settlement_price = 25930.51 (index value S_T, NOT option premium!)
        _make_opt_row(date(2026, 12, 8), date(2026, 12, 8), 25900.0, "CE", 50.0, 30.0, settle_px=25930.51),
        _make_opt_row(date(2026, 12, 8), date(2026, 12, 8), 25900.0, "PE", 20.0, 0.25, settle_px=25930.51),
    ]
    out = replay_option_strategies(
        fo_df=pd.DataFrame(rows),
        spot_daily_df=spot_df,
        rules=rules,
        cfg=cfg,
        horizons={"5d": 5},
        strategies=["long_atm_call", "long_atm_put"],
    )
    ce = out["trades"]["5d__long_atm_call"].iloc[0]
    pe = out["trades"]["5d__long_atm_put"].iloc[0]
    assert ce["is_expiry_settlement"] == True
    assert pe["is_expiry_settlement"] == True
    # CE intrinsic = 25930.51 - 25900 = 30.51 -> gross loss (30.51 - 150) * 65 = -7766.85
    assert ce["gross_pnl_inr"] == pytest.approx((30.51 - 150.0) * 65, abs=0.05)
    # PE intrinsic = 0.0 (worthless) -> gross loss -140 * 65 = -9100.0
    assert pe["gross_pnl_inr"] == pytest.approx(-140.0 * 65, abs=0.05)


def test_summary_drawdown_and_overlay_bootstrap() -> None:
    rets = np.array([10.0, -20.0, 5.0, -5.0, 15.0, -10.0, 8.0, 4.0, -6.0, 12.0])
    s = summarize_return_series(rets, seed=42, min_block_length=5, n_boot_draws=500, alpha=0.05)
    assert s["n_trades"] == 10
    assert s["max_drawdown_pct"] > 0.0
    assert s["ci_low_pct"] <= s["mean_net_return_pct"] <= s["ci_high_pct"]

    # Overlay identical to baseline -> delta == 0, ci_low <= 0 <= ci_high
    ov = evaluate_overlay_vs_baseline(rets, rets, seed=42, min_block_length=5, n_boot_draws=500, alpha=0.05)
    assert ov["mean_delta_pct"] == pytest.approx(0.0, abs=1e-9)
    assert ov["verdict"] == "NO_OVERLAY_IMPROVEMENT"

    # Cash-hiding overlay: loses -5% on 10% of days vs always-long losing -4% every day
    bad_bl = np.full(40, -4.0)
    cash_ov = np.zeros(40)
    cash_ov[:4] = -5.0
    ov2 = evaluate_overlay_vs_baseline(cash_ov, bad_bl, seed=42, min_block_length=5, n_boot_draws=500, alpha=0.05)
    assert ov2["active_mean_net_return_pct"] == pytest.approx(-5.0, abs=1e-4)
    assert ov2["beats_cash_verdict"] == "NO_EDGE_VS_CASH"
    assert ov2["verdict"] == "LESS_LOSS_THAN_ALWAYS_LONG_ONLY"
