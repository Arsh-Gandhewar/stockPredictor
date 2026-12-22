"""Phase 18 TDD tests (F2): put-call-parity per-expiry forward, flat-vol skew/IV accuracy,
tick-rounding/deep-OTM guards, and genuine har_vix/har_iv QLIKE evaluation."""

from __future__ import annotations

from datetime import date, datetime, timedelta
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVICE_ROOT / "src"))

from nifty_fno.analytics.greeks_pricing import black76_greeks
from nifty_fno.ml.daily_fno_features_v3 import (
    aggregate_fo_bhavcopy_daily_v3,
    infer_per_expiry_forward_pcp,
)
from nifty_fno.ml.evaluation import load_eval_protocol
from nifty_fno.ml.evaluation_vol import evaluate_vol_iv_series
from nifty_fno.models.time_contracts import IST


def _build_flat_vol_chain(
    *,
    trade_date: date,
    expiry_date: date,
    forward: float,
    sigma: float = 0.14,
    rate: float = 0.065,
    tick_round: bool = False,
) -> pd.DataFrame:
    t_years = max(1, (expiry_date - trade_date).days) / 365.0
    center = round(forward / 50.0) * 50.0
    strikes = np.arange(center - 1500.0, center + 1550.0, 50.0)
    rows = []
    for k in strikes:
        for opt_t in ("CE", "PE"):
            px = black76_greeks(
                futures_price=forward,
                strike=float(k),
                t_years=t_years,
                rate=rate,
                sigma=sigma,
                option_type=opt_t,  # type: ignore[arg-type]
            ).theoretical_price
            if tick_round:
                px = round(px / 0.05) * 0.05
            rows.append(
                {
                    "trade_date": trade_date,
                    "instrument_type": "OPTIDX",
                    "symbol": "NIFTY",
                    "expiry_date": expiry_date,
                    "strike": float(k),
                    "option_type": opt_t,
                    "close": px,
                    "settlement_price": px,
                    "prev_close": px,
                    "open_interest": 10000,
                    "change_in_oi": 100,
                    "contracts_traded": 500,
                }
            )
    return pd.DataFrame(rows)


def test_flat_vol_chain_distinct_weekly_and_monthly_forwards_zero_skew() -> None:
    td = date(2026, 6, 1)
    wk_exp = date(2026, 6, 6)    # 5 days
    mo_exp = date(2026, 6, 27)   # 26 days
    spot = 24000.0
    # 72-pt carry difference between weekly & monthly forwards (exact F2 reproduction!)
    f_wk = 24018.0
    f_mo = 24090.0

    wk_chain = _build_flat_vol_chain(trade_date=td, expiry_date=wk_exp, forward=f_wk, sigma=0.14)
    mo_chain = _build_flat_vol_chain(trade_date=td, expiry_date=mo_exp, forward=f_mo, sigma=0.14)
    fut_rows = pd.DataFrame(
        [
            {
                "trade_date": td,
                "instrument_type": "FUTIDX",
                "symbol": "NIFTY",
                "expiry_date": mo_exp,
                "strike": 0.0,
                "option_type": "XX",
                "close": f_mo,
                "settlement_price": f_mo,
                "prev_close": f_mo,
                "open_interest": 100000,
                "change_in_oi": 500,
                "contracts_traded": 5000,
            }
        ]
    )
    fo_df = pd.concat([fut_rows, wk_chain, mo_chain], ignore_index=True)

    f_est_wk, src_wk = infer_per_expiry_forward_pcp(
        wk_chain, t_years=5 / 365.0, rate=0.065, spot_close=spot, dividend_yield=0.012
    )
    assert src_wk == "pcp"
    assert abs(f_est_wk - f_wk) < 0.25

    out = aggregate_fo_bhavcopy_daily_v3(fo_df, spot_close_by_date={td: spot})
    row = out.iloc[0]
    # ATM IV within 5 bp (0.0005) of 14.00%; skew within 0.05 vol pts (0.0005) of 0.00!
    assert abs(float(row["iv_atm_weekly_v3"]) - 0.14) < 0.0005
    assert abs(float(row["iv_atm_monthly_v3"]) - 0.14) < 0.0005
    assert abs(float(row["iv_skew_3pct_weekly_v3"])) < 0.0005
    assert abs(float(row["iv_skew_3pct_monthly_v3"])) < 0.0005
    assert abs(float(row["iv_term_slope_v3"])) < 0.0005


def test_tick_rounding_and_parity_residual_and_deep_otm_guards() -> None:
    td = date(2026, 6, 1)
    wk_exp = date(2026, 6, 6)
    wk_tick = _build_flat_vol_chain(trade_date=td, expiry_date=wk_exp, forward=24018.0, sigma=0.14, tick_round=True)
    f_est, src = infer_per_expiry_forward_pcp(wk_tick, t_years=5 / 365.0, rate=0.065, spot_close=24000.0)
    assert src == "pcp" and abs(f_est - 24018.0) < 0.50

    # Corrupt parity dispersion -> MUST return NaN (never silently accept garbage forward!)
    bad = wk_tick.copy()
    mask = (bad["strike"] == 24050.0) & (bad["option_type"] == "CE")
    bad.loc[mask, "settlement_price"] = bad.loc[mask, "settlement_price"] + 500.0
    f_bad, src_bad = infer_per_expiry_forward_pcp(
        bad, t_years=5 / 365.0, rate=0.065, spot_close=24000.0, parity_residual_tol_pct=0.005
    )
    assert math.isnan(f_bad)
    assert src_bad == "rejected_parity_residual"

    # Deep-OTM sub-threshold price guard (e.g., 0.10 INR < min_iv_option_price_inr 0.50)
    fut_rows = pd.DataFrame(
        [
            {
                "trade_date": td,
                "instrument_type": "FUTIDX",
                "symbol": "NIFTY",
                "expiry_date": date(2026, 6, 27),
                "strike": 0.0,
                "option_type": "XX",
                "close": 24090.0,
                "settlement_price": 24090.0,
                "prev_close": 24090.0,
                "open_interest": 100000,
                "change_in_oi": 0,
                "contracts_traded": 1000,
            }
        ]
    )
    tiny = wk_tick.copy()
    tiny.loc[tiny["strike"] == 24018.0, "settlement_price"] = 0.10
    tiny.loc[(tiny["strike"] < 23500.0) & (tiny["option_type"] == "PE"), "settlement_price"] = 0.10
    res_tiny = aggregate_fo_bhavcopy_daily_v3(
        pd.concat([fut_rows, tiny], ignore_index=True),
        spot_close_by_date={td: 24000.0},
        min_iv_option_price_inr=0.50,
    )
    assert math.isnan(float(res_tiny.iloc[0]["iv_skew_3pct_weekly_v3"]))


def test_vol_iv_series_has_distinct_har_vix_and_har_iv_and_encompassing() -> None:
    rng = np.random.default_rng(123)
    n = 360
    t0 = datetime(2025, 1, 1, 15, 30, tzinfo=IST)
    closes = 24000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.008, size=n)))
    opens = closes * np.exp(rng.normal(0.0, 0.003, size=n))
    highs = np.maximum(opens, closes) * (1.0 + np.abs(rng.normal(0.0, 0.005, size=n)))
    lows = np.minimum(opens, closes) * (1.0 - np.abs(rng.normal(0.0, 0.005, size=n)))
    df = pd.DataFrame(
        {
            "event_time": [t0 + timedelta(days=i) for i in range(n)],
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "vix_level": rng.uniform(11.0, 22.0, size=n),
            "iv_atm_weekly_v3": rng.uniform(0.11, 0.22, size=n),
            "iv_atm_monthly_v3": rng.uniform(0.12, 0.23, size=n),
            "iv_skew_3pct_monthly_v3": rng.uniform(0.01, 0.06, size=n),
            "iv_term_slope_v3": rng.uniform(-0.02, 0.03, size=n),
        }
    )
    proto = load_eval_protocol(version="1.2.1")
    res = evaluate_vol_iv_series(df, horizon_label="1d", bars_ahead=1, protocol=proto)
    assert set(res["models"].keys()) == {"har_rv", "har_vix", "har_iv"}
    assert "qlike_vs_har_rv" in res["models"]["har_iv"]
    assert "qlike_vs_ewma_gk_ratio_scaled" in res["models"]["har_iv"]
    assert "qlike_vs_ewma_gk_smeared" in res["models"]["har_iv"]
    # Ensure har_iv genuinely differs from har_rv (not duplicated!)
    assert res["models"]["har_iv"]["qlike_vs_ewma_gk_ratio_scaled"]["skill"] != res["models"]["har_rv"]["qlike_vs_ewma_gk_ratio_scaled"]["skill"]
    enc = res["encompassing_har_and_iv_hac"]
    assert "har_coef" in enc and "iv_coef" in enc and "iv_p_value" in enc
