"""Phase 19 TDD tests (F3, F4, F5, F9): INR equity-curve DD, gross/net/slippage decomposition,
selection-effect + clustered placebo overlay tests, Holm-Bonferroni, and pre-decision skip rules."""

from __future__ import annotations

from datetime import date
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVICE_ROOT / "src"))

from nifty_fno.backtest.option_bhavcopy_replay import (
    apply_holm_bonferroni,
    compute_inr_equity_drawdown,
    evaluate_overlay_vs_baseline,
    load_option_replay_config,
    replay_option_strategies,
)
from nifty_fno.config_loader import DatedRuleResolver


def _rules() -> DatedRuleResolver:
    return DatedRuleResolver(SERVICE_ROOT / "config" / "rules")


def test_inr_equity_curve_drawdown_and_concurrency_cap() -> None:
    # Two sequential trades of -50,000 and +25,000 on 500,000 capital -> DD = 50,000 (10.0%)
    df = pd.DataFrame(
        [
            {"entry_date": date(2026, 6, 1), "exit_date": date(2026, 6, 2), "net_pnl_inr": -50000.0},
            {"entry_date": date(2026, 6, 3), "exit_date": date(2026, 6, 4), "net_pnl_inr": 25000.0},
            {"entry_date": date(2026, 6, 5), "exit_date": date(2026, 6, 6), "net_pnl_inr": -10000.0},
        ]
    )
    dd = compute_inr_equity_drawdown(df, starting_capital_inr=500000.0, max_concurrent_positions=5)
    assert dd["max_drawdown_inr"] == pytest.approx(50000.0, abs=1e-4)
    assert dd["max_drawdown_pct_of_capital"] == pytest.approx(10.0, abs=1e-4)
    assert dd["ending_equity_inr"] == pytest.approx(465000.0, abs=1e-4)
    assert dd["n_executed_with_cap"] == 3
    assert dd["n_skipped_concurrency_cap"] == 0

    # Overlapping trades exceeding max_concurrent_positions=1 must skip the overlapping one
    df_ov = pd.DataFrame(
        [
            {"entry_date": date(2026, 6, 1), "exit_date": date(2026, 6, 5), "net_pnl_inr": -10000.0},
            {"entry_date": date(2026, 6, 2), "exit_date": date(2026, 6, 4), "net_pnl_inr": -99999.0},
        ]
    )
    dd_cap = compute_inr_equity_drawdown(df_ov, starting_capital_inr=500000.0, max_concurrent_positions=1)
    assert dd_cap["n_executed_with_cap"] == 1
    assert dd_cap["n_skipped_concurrency_cap"] == 1
    assert dd_cap["ending_equity_inr"] == pytest.approx(490000.0, abs=1e-4)


def test_overlay_selection_effect_placebo_and_insufficient_trades() -> None:
    rng = np.random.default_rng(7)
    n = 300
    rets = rng.normal(-2.0, 8.0, size=n)

    # Fewer than 100 active trades -> INSUFFICIENT_TRADES (even if huge delta!)
    few_mask = np.zeros(n, dtype=bool)
    few_mask[:50] = True
    r_few = evaluate_overlay_vs_baseline(
        few_mask,
        rets,
        horizon_k=1,
        seed=42,
        n_boot_draws=500,
        placebo_draws=1000,
        min_active_trades=100,
    )
    assert r_few["verdict"] == "INSUFFICIENT_TRADES"
    assert "LESS_LOSS" not in r_few["verdict"]

    # Random 120 active trades -> NO_SELECTION_SKILL
    rand_mask = np.zeros(n, dtype=bool)
    rand_mask[rng.choice(n, size=120, replace=False)] = True
    r_null = evaluate_overlay_vs_baseline(
        rand_mask,
        rets,
        horizon_k=3,
        seed=42,
        n_boot_draws=500,
        placebo_draws=2000,
        min_active_trades=100,
    )
    assert r_null["block_length_used"] >= 6  # >= 2 * k
    assert r_null["verdict"] == "NO_SELECTION_SKILL"
    assert 0.0 <= r_null["placebo_p_value"] <= 1.0

    # Strong genuine selection effect (120 active trades at +15% vs inactive at -5%)
    strong_rets = np.full(n, -5.0) + rng.normal(0.0, 2.0, size=n)
    strong_mask = np.zeros(n, dtype=bool)
    strong_mask[::2][:120] = True
    strong_rets[strong_mask] += 20.0
    r_sig = evaluate_overlay_vs_baseline(
        strong_mask,
        strong_rets,
        horizon_k=1,
        seed=42,
        n_boot_draws=1000,
        placebo_draws=2000,
        min_active_trades=100,
    )
    assert r_sig["selection_effect_pct"] > 15.0
    assert r_sig["placebo_p_value"] < 0.01
    assert r_sig["verdict"] == "VERIFIED_SELECTION_SKILL"


def test_holm_bonferroni_exact_hand_computed() -> None:
    pvals = {"a": 0.005, "b": 0.02, "c": 0.04, "d": 0.50}
    res = apply_holm_bonferroni(pvals, alpha_family=0.05)
    # m=4: sorted a(0.005 <= 0.05/4=0.0125 -> REJECT), b(0.02 > 0.05/3=0.01667 -> FAIL, stops!)
    assert res["a"]["reject"] is True
    assert res["b"]["reject"] is False
    assert res["c"]["reject"] is False
    assert res["d"]["reject"] is False
    assert res["a"]["p_adj"] == pytest.approx(0.02, abs=1e-6)


def test_pre_decision_skip_next_open_and_last_settle_exit_flag() -> None:
    rules = _rules()
    cfg = load_option_replay_config(SERVICE_ROOT / "config" / "option_replay_v2.yaml")
    spot_df = pd.DataFrame(
        [
            {"trade_date": date(2026, 6, 1), "close": 24000.0},
            {"trade_date": date(2026, 6, 2), "close": 24020.0},
            {"trade_date": date(2026, 6, 3), "close": 24050.0},
        ]
    )
    rows = [
        # Signal day Jun 1 has OI > 0 -> passes pre-decision check
        {"trade_date": date(2026, 6, 1), "instrument_type": "OPTIDX", "symbol": "NIFTY", "expiry_date": date(2026, 6, 11), "strike": 24000.0, "option_type": "CE", "open": 100.0, "close": 105.0, "settlement_price": 106.0, "open_interest": 1000, "contracts_traded": 50},
        # Entry day Jun 2 has valid open 110.0 and close 120.0
        {"trade_date": date(2026, 6, 2), "instrument_type": "OPTIDX", "symbol": "NIFTY", "expiry_date": date(2026, 6, 11), "strike": 24000.0, "option_type": "CE", "open": 110.0, "close": 120.0, "settlement_price": 120.0, "open_interest": 1200, "contracts_traded": 60},
        # Jun 3 exit row missing -> for 2d (k=2) entry Jun 2, exit Jun 3 falls back to last settle (120.0) & flags!
    ]
    out = replay_option_strategies(
        fo_df=pd.DataFrame(rows),
        spot_daily_df=spot_df,
        rules=rules,
        cfg=cfg,
        horizons={"2d": 2},
        strategies=["long_atm_call"],
    )
    s = out["baselines"]["2d__long_atm_call"]
    assert s["n_trades"] == 1
    assert s["flagged_last_settle_exit"] == 1
    assert "gross_mean_pct" in s and "statutory_mean_pct" in s and "slippage_mean_pct" in s and "net_mean_pct" in s
    assert s["gross_mean_pct"] - s["statutory_mean_pct"] - s["slippage_mean_pct"] == pytest.approx(s["net_mean_pct"], abs=0.01)
    assert "slippage_sensitivity" in s
    assert "break_even_slippage_pct_per_side" in s
    assert "max_drawdown_pct_of_capital" in s and "max_drawdown_inr" in s
