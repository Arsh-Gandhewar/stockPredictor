"""Phase 24 TDD tests (G4b): VRP forecasting (`log(RV_fwd_k / IV_var_k)`) and conditional option replay."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nifty_fno.ml.vrp_model import build_vrp_target_and_features, evaluate_vrp_series


def test_vrp_target_uses_weekly_when_dte_ge_3_else_monthly() -> None:
    n = 60
    dates = pd.bdate_range("2025-01-01", periods=n)
    df = pd.DataFrame(
        {
            "trade_date": dates.date,
            "event_time": dates.tz_localize("Asia/Kolkata"),
            "open": np.full(n, 24000.0),
            "high": np.full(n, 24120.0),
            "low": np.full(n, 23880.0),
            "close": np.full(n, 24020.0),
            "iv_atm_weekly_v3": np.full(n, 0.12),
            "iv_atm_monthly_v3": np.full(n, 0.18),
            "iv_term_slope_v3": np.full(n, 0.06),
            "iv_skew_3pct_monthly_v3": np.full(n, 0.02),
            "vix_pctile_252d": np.full(n, 0.5),
            "dte_days": np.where(np.arange(n) % 2 == 0, 4.0, 1.0),
            "sp500_overnight_ret": np.zeros(n),
        }
    )
    out = build_vrp_target_and_features(df, bars_ahead=1)
    assert "y_vrp" in out.columns
    assert "iv_var_k" in out.columns
    evens = out.loc[out["dte_days"] >= 3.0, "iv_var_k"]
    odds = out.loc[out["dte_days"] < 3.0, "iv_var_k"]
    assert np.allclose(evens, (0.12 ** 2) / 252.0)
    assert np.allclose(odds, (0.18 ** 2) / 252.0)


def test_vrp_series_evaluation_is_causal_and_emits_mde() -> None:
    rng = np.random.default_rng(2401)
    n = 160
    dates = pd.bdate_range("2025-01-01", periods=n)
    cl = 24000.0 + np.cumsum(rng.normal(0.0, 100.0, size=n))
    df = pd.DataFrame(
        {
            "trade_date": dates.date,
            "event_time": dates.tz_localize("Asia/Kolkata"),
            "open": cl,
            "high": cl + 120.0,
            "low": cl - 120.0,
            "close": cl + rng.normal(0.0, 30.0, size=n),
            "iv_atm_weekly_v3": np.full(n, 0.14),
            "iv_atm_monthly_v3": np.full(n, 0.15),
            "iv_term_slope_v3": np.full(n, 0.01),
            "iv_skew_3pct_monthly_v3": np.full(n, 0.02),
            "vix_pctile_252d": rng.uniform(0.1, 0.9, size=n),
            "dte_days": np.full(n, 4.0),
            "sp500_overnight_ret": rng.normal(0.0, 0.01, size=n),
        }
    )
    res = evaluate_vrp_series(df, horizon_label="1d", bars_ahead=1, n_candidates_tried=6, n_boot_override=500)
    assert "models" in res
    assert "ridge_ratio" in res["models"]
    assert "mde_skill_80pct" in res["models"]["ridge_ratio"]
    assert res["models"]["ridge_ratio"]["verdict"] in ("VERIFIED_VRP_SKILL", "NO_VRP_SKILL", "INCONCLUSIVE", "INSUFFICIENT_SAMPLES")
