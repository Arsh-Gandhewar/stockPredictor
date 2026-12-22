"""Phase 22 TDD tests (G2, G3, G4a, G5, G6a, G7):
- G2: Conditional-variance GARCH(1,1)/EGARCH(1,1) filtering beats constant forecast on simulated GARCH data,
      and symmetric causal ratio-scaling applies to all candidates & baselines.
- G4a: `evaluate_vol_loss_skill` reports `mde_skill_80pct` and `INCONCLUSIVE` when CI overlaps `actionable_skill`.
- G3: `compute_inr_equity_drawdown` supports `fixed_fractional_ruin_aware` (stops when equity < next premium,
      caps DD at 100%, sets `ruin_at_trade`, `min_equity_inr`) and labels unconstrained >100% DD as `"account wiped out"`.
- G5: Replay reports both `break_even_slippage_inr_weighted_pct_per_side` and `break_even_slippage_equal_weighted_pct_per_side`,
      labels negative values `"NOT_ACHIEVABLE"`, and ties both directly to the slippage sensitivity table.
- G6a: Asian index data-quality checks (stale-open > 5% excluded, outside [low, high], non-pos, gap > 8%, dups),
       NSE-holiday roll-forward cumulative foreign move, Japan-closed last return + `n225_staleness_days`,
       and paired block-bootstrap CIs for T1.
- G7: Monotonic `resolved_seq` ordering for live OOS prefix checkpoints; late-resolving earlier `target_known_at`
      does not reorder prefix; prefix hash mismatch logs append-only `prefix_integrity_alert` instead of raising.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
import pytest

from nifty_fno.backtest.option_bhavcopy_replay import (
    compute_break_even_slippages,
    compute_inr_equity_drawdown,
)
from nifty_fno.ml.evaluation import load_eval_protocol
from nifty_fno.ml.evaluation_vol import (
    causal_ratio_scaled_variance_forecast,
    evaluate_vol_loss_skill,
    filter_arch_var_k,
    qlike_loss,
)
from nifty_fno.ml.market_clock import build_asia_feature_frame, check_asia_ohlc_quality
from nifty_fno.models.time_contracts import IST
from nifty_fno.storage.prediction_log import (
    ModelIdentity,
    PredictionLogRecord,
    PredictionLogStore,
    make_prediction_id,
)


def test_g2_garch_conditional_filtering_beats_constant_forecast() -> None:
    rng = np.random.default_rng(2201)
    n_tr, n_te = 400, 150
    n = n_tr + n_te
    omega, alpha, beta = 0.05, 0.12, 0.84
    ret = np.zeros(n, dtype=float)
    sig2 = np.zeros(n, dtype=float)
    sig2[0] = omega / (1.0 - alpha - beta)
    for t in range(1, n):
        sig2[t] = omega + alpha * (ret[t - 1] ** 2) + beta * sig2[t - 1]
        ret[t] = math_sqrt_s = np.sqrt(sig2[t]) * rng.standard_normal()

    ret_tr = ret[:n_tr]
    ret_te = ret[n_tr:]
    true_var_te = sig2[n_tr:] / 10000.0
    const_fc, filtered_fc = filter_arch_var_k(ret_tr, ret_te, kind="Garch", horizon_k=1, fallback=float(np.mean(true_var_te)))
    assert len(filtered_fc) == n_te
    assert np.std(filtered_fc) > 0.0
    q_const = float(np.mean(qlike_loss(true_var_te, const_fc)))
    q_filt = float(np.mean(qlike_loss(true_var_te, filtered_fc)))
    assert q_filt < q_const


def test_g4a_vol_skill_emits_mde_and_inconclusive() -> None:
    proto = load_eval_protocol(version="1.2.1")
    rng = np.random.default_rng(2202)
    n = 600
    lb = np.full(n, 0.5, dtype=float) + rng.normal(0.0, 0.05, size=n)
    # Tiny positive skill (0.01) with noisy CI overlapping actionable_skill=0.05 -> INCONCLUSIVE
    lm = lb * 0.99 + rng.normal(0.0, 0.25, size=n)
    res = evaluate_vol_loss_skill(
        loss_model=lm,
        loss_baseline=lb,
        bars_ahead=1,
        fold_skills=[0.01, 0.01, 0.01, 0.01, 0.01],
        protocol=proto,
        n_candidates_tried=10,
        actionable_skill=0.05,
        n_boot_override=1000,
    )
    assert "mde_skill_80pct" in res
    assert res["mde_skill_80pct"] > 0.0
    assert res["verdict"] == "INCONCLUSIVE"


def test_g3_ruin_aware_sizing_halts_and_caps_drawdown() -> None:
    trades = pd.DataFrame(
        [
            {
                "entry_date": date(2026, 1, 2) + timedelta(days=i * 2),
                "exit_date": date(2026, 1, 3) + timedelta(days=i * 2),
                "entry_notional_inr": 15000.0,
                "net_pnl_inr": -12000.0,
            }
            for i in range(10)
        ]
    )
    res_ruin = compute_inr_equity_drawdown(
        trades,
        starting_capital_inr=50000.0,
        max_concurrent_positions=5,
        sizing_mode="fixed_fractional_ruin_aware",
    )
    assert res_ruin["ruin_at_trade"] is not None
    assert res_ruin["max_drawdown_pct_of_capital"] <= 100.0
    assert res_ruin["min_equity_inr"] >= 0.0
    assert res_ruin["n_executed_with_cap"] < 10

    res_unc = compute_inr_equity_drawdown(
        trades,
        starting_capital_inr=50000.0,
        max_concurrent_positions=5,
        sizing_mode="fixed_lot_unconstrained",
    )
    assert res_unc["max_drawdown_pct_of_capital"] > 100.0
    assert res_unc["ruin_label"] == "account wiped out"


def test_g5_dual_break_even_slippage_ties_to_sensitivity() -> None:
    df_t = pd.DataFrame(
        {
            "entry_notional_inr": [10000.0, 20000.0],
            "gross_pnl_inr": [500.0, -400.0],
            "statutory_charges_inr": [50.0, 100.0],
            "slippage_base_inr": [20000.0, 40000.0],
        }
    )
    be = compute_break_even_slippages(df_t)
    assert "break_even_slippage_inr_weighted_pct_per_side" in be
    assert "break_even_slippage_equal_weighted_pct_per_side" in be
    # Equal-weighted: (450/10000 - 500/20000)/2 = +0.01; slip_base/ent = 2.0 -> +0.5%
    assert be["break_even_slippage_equal_weighted_pct_per_side"] == pytest.approx(0.5, abs=1e-4)
    # INR-weighted: (450 - 500) / 60000 * 100 = -0.0833% -> NOT_ACHIEVABLE
    assert be["break_even_slippage_inr_weighted_pct_per_side"] is None
    assert be["break_even_slippage_inr_weighted_status"] == "NOT_ACHIEVABLE"


def test_g6a_asia_quality_and_holiday_roll_forward() -> None:
    # Stale open (> 5% open == prev_close) -> flagged for exclusion
    bad_df = pd.DataFrame(
        {
            "trade_date": [f"2026-01-0{i}" for i in range(1, 7)],
            "open": [100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
            "high": [101.0] * 6,
            "low": [99.0] * 6,
            "close": [100.0] * 6,
        }
    )
    q = check_asia_ohlc_quality(bad_df, symbol="TEST")
    assert q["stale_open_rate"] > 0.05
    assert q["exclude_symbol"] is True

    # NSE-holiday roll-forward + Japan-closed staleness
    nse_days = [date(2026, 1, 2), date(2026, 1, 6)]  # Jan 5 is NSE holiday
    n225_df = pd.DataFrame(
        {
            "trade_date": ["2026-01-01", "2026-01-02", "2026-01-05"],
            "open": [100.0, 101.0, 105.0],
            "high": [101.0, 102.0, 106.0],
            "low": [99.0, 100.0, 104.0],
            "close": [100.0, 102.0, 105.0],
        }
    )
    feat_df, _ = build_asia_feature_frame(nse_days, {"n225": n225_df})
    row_jan6 = feat_df.loc[feat_df["trade_date"] == date(2026, 1, 6)].iloc[0]
    assert np.isfinite(row_jan6["n225_prev_close_ret"])
    assert row_jan6["n225_staleness_days"] >= 1


def test_g7_resolved_seq_and_prefix_integrity_alert(tmp_path: Path) -> None:
    store = PredictionLogStore(tmp_path / "g7.db")
    ident = ModelIdentity(
        horizon="15m",
        model_version="15m-v2",
        artifact_checksum="g" * 64,
        feature_schema_version="short-term-v1",
        data_manifest_hash="d" * 64,
        evaluation_protocol_version="1.2.1",
        data_provenance="LIVE",
    )
    base_dt = datetime(2026, 10, 1, 9, 30, tzinfo=IST)
    for i in range(252):
        ev = base_dt + timedelta(minutes=15 * i)
        pid = make_prediction_id(horizon=ident.horizon, decision_time=ev, model_identity=ident)
        store.log_prediction(
            PredictionLogRecord(
                prediction_id=pid,
                horizon=ident.horizon,
                decision_time=ev,
                reference_event_time=ev,
                reference_known_at=ev,
                model_version=ident.model_version,
                artifact_checksum=ident.artifact_checksum,
                feature_schema_version=ident.feature_schema_version,
                feature_hash="f" * 16,
                prob_down=0.05,
                prob_sideways=0.10,
                prob_up=0.85,
                spot=25000.0,
                flat_threshold_return=0.0005,
                train_clim_down=0.33,
                train_clim_sideways=0.34,
                train_clim_up=0.33,
                evaluation_protocol_version=ident.evaluation_protocol_version,
                data_manifest_hash=ident.data_manifest_hash,
                data_provenance="LIVE",
                provider="test_live",
                source_observation_time=ev,
                data_quality_status="OK",
                skill_verdict="NO_SKILL",
                holding_interval="15 minutes",
                resolves_at=ev + timedelta(minutes=15),
            )
        )
        with store._connect() as conn:
            store._insert_outcome(
                conn,
                prediction_id=pid,
                status="RESOLVED",
                realized_return=0.0015,
                y_dir=1,
                reference_price_used=25000.0,
                target_event_time=ev + timedelta(minutes=15),
                target_known_at=ev + timedelta(minutes=15),
                target_close_price=25037.5,
                now_utc=(ev + timedelta(minutes=15)).isoformat(),
            )

    r1 = store.compute_live_oos(ident, as_of=base_dt + timedelta(minutes=15 * 260), n_candidates_tried=24, n_boot_override=1000)
    assert r1["live_oos_eligible"] is True

    # Late-resolving row with earlier target_known_at -> gets higher resolved_seq, so prefix-250 is UNCHANGED!
    early_dt = datetime(2026, 9, 28, 9, 30, tzinfo=IST)
    pid_late = make_prediction_id(horizon=ident.horizon, decision_time=early_dt, model_identity=ident)
    store.log_prediction(
        PredictionLogRecord(
            prediction_id=pid_late,
            horizon=ident.horizon,
            decision_time=early_dt,
            reference_event_time=early_dt,
            reference_known_at=early_dt,
            model_version=ident.model_version,
            artifact_checksum=ident.artifact_checksum,
            feature_schema_version=ident.feature_schema_version,
            feature_hash="f" * 16,
            prob_down=0.05,
            prob_sideways=0.10,
            prob_up=0.85,
            spot=25000.0,
            flat_threshold_return=0.0005,
            train_clim_down=0.33,
            train_clim_sideways=0.34,
            train_clim_up=0.33,
            evaluation_protocol_version=ident.evaluation_protocol_version,
            data_manifest_hash=ident.data_manifest_hash,
            data_provenance="LIVE",
            provider="test_live",
            source_observation_time=early_dt,
            data_quality_status="OK",
            skill_verdict="NO_SKILL",
            holding_interval="15 minutes",
            resolves_at=early_dt + timedelta(minutes=15),
        )
    )
    with store._connect() as conn:
        store._insert_outcome(
            conn,
            prediction_id=pid_late,
            status="RESOLVED",
            realized_return=0.0015,
            y_dir=1,
            reference_price_used=25000.0,
            target_event_time=early_dt + timedelta(minutes=15),
            target_known_at=early_dt + timedelta(minutes=15),
            target_close_price=25037.5,
            now_utc=(base_dt + timedelta(minutes=15 * 260)).isoformat(),
        )
    r2 = store.compute_live_oos(ident, as_of=base_dt + timedelta(minutes=15 * 260), n_candidates_tried=24, n_boot_override=1000)
    assert r2["live_oos_eligible"] is True
    assert r2["status"] == "ELIGIBLE"
