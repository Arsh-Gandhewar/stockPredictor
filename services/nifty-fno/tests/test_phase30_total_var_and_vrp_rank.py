"""Phase 30 TDD tests: total realised variance (GK + squared overnight) and causal rolling-percentile rank VRP."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest


def _make_daily_ohlc(n: int = 360, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-01", periods=n)
    close = 24000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.008, n)))
    prev_c = np.roll(close, 1)
    prev_c[0] = close[0]
    # Add realistic overnight gap of ~0.5%
    open_p = prev_c * np.exp(rng.normal(0.0, 0.005, n))
    high = np.maximum(open_p, close) * np.exp(np.abs(rng.normal(0.0, 0.004, n)))
    low = np.minimum(open_p, close) * np.exp(-np.abs(rng.normal(0.0, 0.004, n)))
    return pd.DataFrame(
        {
            "event_time": pd.to_datetime(dates).tz_localize("Asia/Kolkata"),
            "trade_date": dates.date,
            "open": open_p,
            "high": high,
            "low": low,
            "close": close,
            "volume": 1_000_000,
        }
    )


def test_total_realized_bar_variance_exact_formula_and_causality() -> None:
    from nifty_fno.ml.evaluation_vol import garman_klass_bar_variance, total_realized_bar_variance

    df = _make_daily_ohlc(40, seed=11)
    gk = garman_klass_bar_variance(df)
    tot = total_realized_bar_variance(df)

    assert tot.shape == gk.shape
    assert np.all(np.isfinite(tot))
    assert tot[0] == pytest.approx(gk[0], rel=1e-12)
    # Exact formula at bar 10
    ov_ret = math.log(float(df["open"].iloc[10]) / float(df["close"].iloc[9]))
    assert tot[10] == pytest.approx(max(gk[10] + ov_ret ** 2, 1e-10), rel=1e-12)
    assert np.all(tot >= gk - 1e-15)
    assert float(np.mean(tot)) > float(np.mean(gk))

    # Strict causality: mutating future bars leaves past values bitwise identical
    df2 = df.copy()
    df2.loc[20:, ["open", "high", "low", "close"]] *= 1.25
    tot2 = total_realized_bar_variance(df2)
    np.testing.assert_array_equal(tot[:20], tot2[:20])


def test_causal_rolling_percentile_rank_is_causal_and_near_one_third() -> None:
    from nifty_fno.ml.vrp_model import causal_rolling_percentile_rank

    rng = np.random.default_rng(42)
    scores = rng.normal(0.0, 1.0, 1200)
    ranks = causal_rolling_percentile_rank(scores, window=252, min_obs=60)

    assert len(ranks) == len(scores)
    assert np.all(np.isnan(ranks[:59]))
    valid = ranks[59:]
    assert np.all(np.isfinite(valid))
    assert np.all((valid >= 0.0) & (valid <= 1.0))

    active_rate = float(np.mean(valid >= (2.0 / 3.0)))
    assert 0.25 <= active_rate <= 0.42, f"Expected active rate near 1/3, got {active_rate:.4f}"

    # Strict causality: mutating future scores leaves past ranks bitwise identical
    mutated = scores.copy()
    mutated[400:] = 999.0
    ranks2 = causal_rolling_percentile_rank(mutated, window=252, min_obs=60)
    np.testing.assert_array_equal(ranks[:400], ranks2[:400])


def test_vrp_total_var_and_rolling_rank_outputs_required_columns() -> None:
    from nifty_fno.ml.vrp_model import build_vrp_target_and_features

    df = _make_daily_ohlc(120, seed=19)
    df["dte_days"] = 10.0
    df["iv_atm_weekly_v3"] = 0.16
    df["iv_atm_monthly_v3"] = 0.17
    df["iv_term_slope_v3"] = 0.01
    df["iv_skew_3pct_monthly_v3"] = 0.02
    df["vix_pctile_252d"] = 0.5
    df["sp500_overnight_ret"] = 0.001

    gk_df = build_vrp_target_and_features(df, bars_ahead=1, variance_estimator="garman_klass")
    tot_df = build_vrp_target_and_features(df, bars_ahead=1, variance_estimator="gk_plus_overnight")

    assert float(tot_df["fwd_var"].dropna().mean()) > float(gk_df["fwd_var"].dropna().mean())
    assert float(tot_df["y_vrp"].dropna().mean()) > float(gk_df["y_vrp"].dropna().mean())
