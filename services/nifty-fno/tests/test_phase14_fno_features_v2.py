"""Phase 14 tests (S2): per-expiry PCR/max-pain, expiry-day roll, roll-aware futures & Black-76 IV round-trip."""

from __future__ import annotations

from datetime import date, datetime, timedelta
import math
import numpy as np
import pandas as pd
import pytest

from nifty_fno.analytics.greeks_pricing import black76_greeks
from nifty_fno.models.time_contracts import IST


def test_black76_iv_round_trip_and_bounds() -> None:
    from nifty_fno.ml.daily_fno_features_v2 import invert_black76_iv

    F = 25000.0
    K = 25000.0
    T = 15.0 / 365.0
    r = 0.065
    true_sigma = 0.165
    ce_px = black76_greeks(futures_price=F, strike=K, t_years=T, rate=r, sigma=true_sigma, option_type="CE").theoretical_price
    pe_px = black76_greeks(futures_price=F, strike=K, t_years=T, rate=r, sigma=true_sigma, option_type="PE").theoretical_price
    assert invert_black76_iv(price=ce_px, forward=F, strike=K, t_years=T, rate=r, option_type="CE") == pytest.approx(true_sigma, abs=1e-4)
    assert invert_black76_iv(price=pe_px, forward=F, strike=K, t_years=T, rate=r, option_type="PE") == pytest.approx(true_sigma, abs=1e-4)

    # Below intrinsic or below min tick -> MUST return NaN
    intrinsic_itm = math.exp(-r * T) * (F - 24000.0)
    assert math.isnan(invert_black76_iv(price=intrinsic_itm - 5.0, forward=F, strike=24000.0, t_years=T, rate=r, option_type="CE"))
    assert math.isnan(invert_black76_iv(price=0.04, forward=F, strike=27000.0, t_years=T, rate=r, option_type="CE"))


def test_per_expiry_pcr_max_pain_expiry_day_and_roll_aware_futures() -> None:
    from nifty_fno.ml.daily_fno_features_v2 import aggregate_fo_bhavcopy_daily_v2

    d1 = date(2025, 1, 29)
    d2 = date(2025, 1, 30)  # expiry day for exp_near!
    exp_near = date(2025, 1, 30)
    exp_wk_next = date(2025, 2, 6)
    exp_mon_next = date(2025, 2, 27)
    exp_far_leaps = date(2029, 6, 28)

    rows = [
        # Day 1 futures (exp_near close=24000, prev=23800 -> +0.84%; OI=1000, chg=200 -> prev_oi=800 -> +25%!)
        {"trade_date": d1, "instrument_type": "FUTIDX", "expiry_date": exp_near, "strike": 0.0, "option_type": "XX", "close": 24000.0, "settlement_price": 24000.0, "prev_close": 23800.0, "open_interest": 1000, "change_in_oi": 200, "contracts_traded": 10000},
        {"trade_date": d1, "instrument_type": "FUTIDX", "expiry_date": exp_mon_next, "strike": 0.0, "option_type": "XX", "close": 24120.0, "settlement_price": 24120.0, "prev_close": 23920.0, "open_interest": 500, "change_in_oi": 50, "contracts_traded": 2000},
        # Day 1 weekly options (exp_near): ATM 24000 -> CE OI 100, PE OI 200 -> PCR = 2.0
        {"trade_date": d1, "instrument_type": "OPTIDX", "expiry_date": exp_near, "strike": 24000.0, "option_type": "CE", "close": 120.0, "settlement_price": 120.0, "prev_close": 100.0, "open_interest": 100, "change_in_oi": 10, "contracts_traded": 500},
        {"trade_date": d1, "instrument_type": "OPTIDX", "expiry_date": exp_near, "strike": 24000.0, "option_type": "PE", "close": 115.0, "settlement_price": 115.0, "prev_close": 100.0, "open_interest": 200, "change_in_oi": 20, "contracts_traded": 1000},
        # Massive far-away LEAPS strike (should NOT pollute weekly PCR or max pain!)
        {"trade_date": d1, "instrument_type": "OPTIDX", "expiry_date": exp_far_leaps, "strike": 40000.0, "option_type": "CE", "close": 50.0, "settlement_price": 50.0, "prev_close": 50.0, "open_interest": 999999, "change_in_oi": 0, "contracts_traded": 1},
        # Day 2 (expiry day of exp_near!): near contract MUST roll to exp_mon_next (legacy prev_close=None -> fallback to d1 exp_mon_next close=24120!)
        {"trade_date": d2, "instrument_type": "FUTIDX", "expiry_date": exp_near, "strike": 0.0, "option_type": "XX", "close": 23900.0, "settlement_price": 23900.0, "prev_close": None, "open_interest": 100, "change_in_oi": -900, "contracts_traded": 5000},
        {"trade_date": d2, "instrument_type": "FUTIDX", "expiry_date": exp_mon_next, "strike": 0.0, "option_type": "XX", "close": 24200.0, "settlement_price": 24200.0, "prev_close": None, "open_interest": 1200, "change_in_oi": 200, "contracts_traded": 9000},
        {"trade_date": d2, "instrument_type": "FUTIDX", "expiry_date": date(2025, 3, 27), "strike": 0.0, "option_type": "XX", "close": 24350.0, "settlement_price": 24350.0, "prev_close": None, "open_interest": 300, "change_in_oi": 50, "contracts_traded": 1000},
        # Day 2 weekly expiry MUST pick exp_wk_next (> d2), NOT expiring exp_near
        {"trade_date": d2, "instrument_type": "OPTIDX", "expiry_date": exp_near, "strike": 24000.0, "option_type": "CE", "close": 5.0, "settlement_price": 0.05, "prev_close": 120.0, "open_interest": 50000, "change_in_oi": 0, "contracts_traded": 100},
        {"trade_date": d2, "instrument_type": "OPTIDX", "expiry_date": exp_wk_next, "strike": 24200.0, "option_type": "CE", "close": 180.0, "settlement_price": 180.0, "prev_close": 170.0, "open_interest": 400, "change_in_oi": 50, "contracts_traded": 300},
        {"trade_date": d2, "instrument_type": "OPTIDX", "expiry_date": exp_wk_next, "strike": 24200.0, "option_type": "PE", "close": 170.0, "settlement_price": 170.0, "prev_close": 160.0, "open_interest": 600, "change_in_oi": 60, "contracts_traded": 600},
    ]
    spot_map = {d1: 23950.0, d2: 24100.0}
    out = aggregate_fo_bhavcopy_daily_v2(pd.DataFrame(rows), spot_close_by_date=spot_map)
    r1 = out[out["trade_date"] == d1].iloc[0]
    r2 = out[out["trade_date"] == d2].iloc[0]

    # Day 1 checks
    assert r1["pcr_oi_weekly"] == pytest.approx(2.0)
    assert r1["pcr_vol_weekly"] == pytest.approx(2.0)
    assert r1["fut_oi_chg_pct_v2"] == pytest.approx((200.0 / 800.0) * 100.0)
    assert r1["fut_ret_same_contract_pct"] == pytest.approx(((24000.0 / 23800.0) - 1.0) * 100.0)
    assert r1["fut_calendar_spread_pct"] == pytest.approx(((24120.0 / 24000.0) - 1.0) * 100.0)
    assert r1["fut_roll_flag"] == 0.0

    # Day 2 expiry-day roll checks: rolled to exp_mon_next, legacy fallback uses d1 exp_mon_next close (24120 -> 24200 = +0.3317%)!
    assert r2["fut_roll_flag"] == 1.0
    assert r2["fut_ret_same_contract_pct"] == pytest.approx(((24200.0 / 24120.0) - 1.0) * 100.0, abs=1e-4)
    assert r2["fut_buildup_code_v2"] == 1.0  # positive return & positive OI chg (no roll sign flip!)
    assert r2["pcr_oi_weekly"] == pytest.approx(600.0 / 400.0)
    assert r2["max_pain_dist_pct_weekly"] == pytest.approx(((24200.0 - 24100.0) / 24100.0) * 100.0)
    assert pd.notna(r2["iv_atm_weekly"]) and 0.05 < r2["iv_atm_weekly"] < 0.80
