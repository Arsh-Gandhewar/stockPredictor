"""Phase 10 tests: QLIKE, MSE log-RV, EWMA(0.94), noise -> NO_VOL_SKILL, and VRP proxy disclaimer."""

from __future__ import annotations

from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import pytest

from nifty_fno.ml.evaluation import load_eval_protocol
from nifty_fno.ml.evaluation_vol import (
    build_forward_realized_var,
    evaluate_vol_series,
    ewma_variance_forecast,
    garman_klass_bar_variance,
    mse_log_rv,
    qlike_loss,
)
from nifty_fno.models.time_contracts import IST


def test_qlike_and_mse_log_rv_properties() -> None:
    r = np.array([1e-4, 4e-4, 9e-4])
    assert np.allclose(qlike_loss(r, r), 0.0, atol=1e-12)
    assert np.allclose(mse_log_rv(r, r), 0.0, atol=1e-12)
    bad = r * 2.0
    assert np.all(qlike_loss(r, bad) > 0.0)
    assert np.all(mse_log_rv(r, bad) > 0.0)

    ew = ewma_variance_forecast(np.array([0.0, 0.01, -0.02, 0.005]), decay=0.94)
    assert len(ew) == 4 and np.all(ew > 0.0)


def test_intraday_forward_realized_var_masks_session_boundary() -> None:
    s_dates = np.array([1, 1, 2, 2])
    bv = np.array([1.0, 2.0, 10.0, 20.0])
    fwd = build_forward_realized_var(bv, bars_ahead=1, session_dates=s_dates, is_intraday=True)
    assert fwd[0] == pytest.approx(2.0)
    assert np.isnan(fwd[1])  # crosses session 1 -> 2
    assert fwd[2] == pytest.approx(20.0)
    assert np.isnan(fwd[3])


def test_vol_series_eval_on_homoskedastic_noise_returns_no_vol_skill() -> None:
    rng = np.random.default_rng(42)
    n = 300
    t0 = datetime(2025, 1, 1, 15, 30, tzinfo=IST)
    closes = 24000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.008, size=n)))
    opens = closes * np.exp(rng.normal(0.0, 0.002, size=n))
    highs = np.maximum(opens, closes) * (1.0 + np.abs(rng.normal(0.0, 0.004, size=n)))
    lows = np.minimum(opens, closes) * (1.0 - np.abs(rng.normal(0.0, 0.004, size=n)))
    df = pd.DataFrame(
        {
            "event_time": [t0 + timedelta(days=i) for i in range(n)],
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "vix_level": rng.uniform(12.0, 18.0, size=n),
            "vix_pctile_252d": rng.uniform(0.0, 1.0, size=n),
        }
    )
    assert np.all(garman_klass_bar_variance(df) > 0)
    proto = load_eval_protocol(version="1.1.0")
    res = evaluate_vol_series(
        df,
        horizon_label="1d",
        bars_ahead=1,
        is_intraday=False,
        extra_feature_cols=["vix_pctile_252d"],
        vix_col="vix_level",
        protocol=proto,
        include_garch=False,
    )
    assert res["vrp_proxy_test"] is not None
    assert "30-day constant-maturity" in res["vrp_proxy_test"]["disclaimer"]
    for mv in res["models"].values():
        for entry in mv.values():
            assert entry["verdict"] != "VERIFIED_VOL_SKILL"
