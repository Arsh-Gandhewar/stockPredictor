"""Phase 13 tests (S1): same-estimator EWMA(GK), causal re-centring, smearing, counterexample & VRP diagnostics."""

from __future__ import annotations

from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import pytest

from nifty_fno.ml.evaluation import load_eval_protocol
from nifty_fno.ml.evaluation_vol import (
    evaluate_vol_series,
    garman_klass_bar_variance,
    mse_log_rv,
)
from nifty_fno.models.time_contracts import IST


def test_intraday_ewma_gk_resets_per_session_no_overnight_gap() -> None:
    from nifty_fno.ml.evaluation_vol import ewma_gk_variance_forecast

    bv = np.array([1e-5, 1e-5, 5e-3, 1e-5, 1e-5])
    s_dates = np.array([1, 1, 1, 2, 2])
    ew = ewma_gk_variance_forecast(bv, decay=0.94, session_dates=s_dates, is_intraday=True)
    # Session 2 bar 0 must initialize solely from session 2, NOT inherit session 1's 5e-3 spike!
    assert ew[3] == pytest.approx(1e-5, rel=1e-6)
    assert ew[3] < ew[2] * 0.05


def test_causal_recentred_ewma_gk_has_low_log_level_bias() -> None:
    from nifty_fno.ml.evaluation_vol import causal_recentre_variance_forecast

    rng = np.random.default_rng(12)
    n = 600
    fwd_true = np.exp(rng.normal(np.log(1e-4), 0.35, size=n))
    # Systematically biased baseline (+0.74 in log space, mirroring Phase 10 S1 daily NIFTY gap)
    raw_base = fwd_true * np.exp(0.74)
    recentred = causal_recentre_variance_forecast(raw_base, fwd_true, bars_ahead=1, min_obs=20)
    raw_bias = abs(float(np.mean(np.log(raw_base[50:]) - np.log(fwd_true[50:]))))
    rec_bias = abs(float(np.mean(np.log(recentred[50:]) - np.log(fwd_true[50:]))))
    assert raw_bias > 0.6
    assert rec_bias < 0.10


def test_scale_mismatched_baseline_inflates_skill_counterexample() -> None:
    """
    Documented S1 counterexample: scoring an unbiased GK variance forecast against a scale-mismatched
    close-to-close baseline (mean log ratio +0.74) falsely creates large positive MSE-log-RV skill,
    whereas scoring against a same-estimator causally re-centred baseline yields skill ~ 0.
    """
    from nifty_fno.ml.evaluation_vol import causal_recentre_variance_forecast

    rng = np.random.default_rng(77)
    n = 800
    target_gk = np.exp(rng.normal(np.log(5e-5), 0.5, size=n))
    # Uninformative model equal to constant mean of target
    model_fc = np.full(n, float(np.exp(np.mean(np.log(target_gk)))))
    mismatched_base = np.full(n, float(np.exp(np.mean(np.log(target_gk)) + 0.74)))
    recentred_base = causal_recentre_variance_forecast(mismatched_base, target_gk, bars_ahead=1, min_obs=20)

    s_mis = 1.0 - float(np.mean(mse_log_rv(target_gk[50:], model_fc[50:]))) / float(
        np.mean(mse_log_rv(target_gk[50:], mismatched_base[50:]))
    )
    s_rec = 1.0 - float(np.mean(mse_log_rv(target_gk[50:], model_fc[50:]))) / float(
        np.mean(mse_log_rv(target_gk[50:], recentred_base[50:]))
    )
    assert s_mis > 0.50  # massive illusory skill solely from level mismatch!
    assert abs(s_rec) < 0.05  # vanishes once baseline is re-centred causally


def test_smearing_correction_and_vrp_diagnostics_present() -> None:
    rng = np.random.default_rng(42)
    n = 350
    t0 = datetime(2025, 1, 1, 15, 30, tzinfo=IST)
    closes = 24000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.008, size=n)))
    opens = closes * np.exp(rng.normal(0.0, 0.004, size=n))
    highs = np.maximum(opens, closes) * (1.0 + np.abs(rng.normal(0.0, 0.005, size=n)))
    lows = np.minimum(opens, closes) * (1.0 - np.abs(rng.normal(0.0, 0.005, size=n)))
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
    proto = load_eval_protocol(version="1.2.0")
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
    assert "har_rv_uncorrected" in res["models"]
    assert "qlike_vs_ewma_gk_recentred" in res["models"]["har_rv"]
    assert "smearing_factors" in res and res["smearing_factors"]["har_rv_mean"] > 1.0
    vrp = res["vrp_diagnostics"]
    assert "vix_calibration" in vrp and "slope_hac_se" in vrp["vix_calibration"]
    assert "encompassing_har_beyond_vix" in vrp and "har_p_value" in vrp["encompassing_har_beyond_vix"]
    assert "gk_vs_cc_vrp" in vrp and "cc_vrp_positive_pct" in vrp["gk_vs_cc_vrp"]
