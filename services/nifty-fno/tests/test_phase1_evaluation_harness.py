"""Phase 1 tests: eval_protocol, BSS vs climatology, moving-block CI, canaries, and model metadata."""

from __future__ import annotations

from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import pytest

from nifty_fno.ml.evaluation import (
    TemporalLeakageError,
    check_feature_leakage_canary,
    climatology_probs,
    evaluate_oos_predictions,
    evaluate_promotion_decision,
    expanding_walk_forward_folds,
    load_eval_protocol,
    multiclass_brier_sum,
    non_flat_binary_metrics,
    per_class_ece,
    verify_temporal_order,
)
from nifty_fno.ml.model_direction import DirectionPredictor
from nifty_fno.ml.model_ensemble import EnsemblePipeline
from nifty_fno.ml.model_positioning import PositioningPredictor
from nifty_fno.ml.model_premium import OptionPremiumPredictor
from nifty_fno.ml.model_regime import MarketRegimeClassifier
from nifty_fno.ml.model_volatility import VolatilityForecaster
from nifty_fno.models.time_contracts import IST


def test_protocol_loads_and_enforces_expanding_walk_forward_purge() -> None:
    proto = load_eval_protocol(version="1.0.0")
    assert proto.protocol_version == "1.0.0"
    assert proto.min_folds >= 5
    assert proto.min_pooled_oos_samples == 500

    folds, holdout = expanding_walk_forward_folds(600, bars_ahead=2, n_folds=5, purge_gap=3, embargo=1)
    assert len(folds) == 5
    prev_train_end = -1
    for f in folds:
        assert f.train_idx.max() > prev_train_end
        prev_train_end = int(f.train_idx.max())
        assert f.train_idx.max() + 3 <= f.val_idx.min()
        assert f.val_idx.max() + 3 <= f.test_idx.min()
        assert f.test_idx.max() < holdout.min()

    t0 = datetime(2026, 9, 1, 9, 15, tzinfo=IST)
    with pytest.raises(TemporalLeakageError):
        verify_temporal_order(
            pd.Series([t0, t0 + timedelta(minutes=30)]),
            pd.Series([t0 + timedelta(minutes=15), t0 + timedelta(minutes=45)]),
        )


def test_canary_a_block_shuffled_labels_yield_zero_skill() -> None:
    proto = load_eval_protocol(version="1.0.0")
    rng = np.random.default_rng(123)
    n = 750
    y_true = rng.choice([-1, 0, 1], size=n, p=[0.30, 0.40, 0.30])
    # Shuffled labels preserve marginals; noisy model centered near climatology yields BSS <= 0 within CI
    y_shuf = rng.permutation(y_true)
    clim = climatology_probs(y_true[:300], n)
    noisy_p = np.clip(clim + rng.normal(0.0, 0.03, size=(n, 3)), 0.01, 0.98)
    noisy_p = noisy_p / noisy_p.sum(axis=1, keepdims=True)
    fold_bss = []
    for k in range(5):
        s, e = k * 150, (k + 1) * 150
        fold_bss.append(1.0 - multiclass_brier_sum(y_shuf[s:e], noisy_p[s:e]) / multiclass_brier_sum(y_shuf[s:e], clim[s:e]))
    oos = evaluate_oos_predictions(
        y_true_dir=y_shuf,
        probs_model=noisy_p,
        probs_climatology=clim,
        bars_ahead=1,
        fold_bss_values=fold_bss,
        protocol=proto,
        n_horizons_evaluated=3,
    )
    assert oos["skill_verdict"] != "VERIFIED_SKILL"
    assert oos["bss_ci_low"] <= 0.02
    assert oos["alpha_bonferroni"] == pytest.approx(0.05 / 3.0, abs=1e-5)
    promoted, status, _ = evaluate_promotion_decision(oos_summary=oos, leakage_detected=False, protocol=proto)
    assert promoted is False and status in ("REJECTED", "DEGRADED")


def test_canary_b_deliberately_leaky_feature_detected_by_pipeline() -> None:
    rng = np.random.default_rng(7)
    n = 260
    t0 = datetime(2026, 9, 1, 9, 15, tzinfo=IST)
    closes = 25000.0 + np.cumsum(rng.normal(0.0, 20.0, size=n))
    df = pd.DataFrame(
        {
            "event_time": [t0 + timedelta(minutes=15 * i) for i in range(n)],
            "known_at": [t0 + timedelta(minutes=15 * i, seconds=1) for i in range(n)],
            "open": closes,
            "high": closes + 5.0,
            "low": closes - 5.0,
            "close": closes,
            "noise": rng.normal(0.0, 1.0, size=n),
        }
    )
    # Inject future return leakage matching the exact target horizon bar shift
    from nifty_fno.ml.horizons import HORIZON_CONFIGS

    k_15m = HORIZON_CONFIGS["15m"].bars_ahead
    future_ret = (df["close"].shift(-k_15m) / df["close"] - 1.0).fillna(0.0)
    df["leaky_future_ret"] = future_ret
    canary = check_feature_leakage_canary(
        df[["noise", "leaky_future_ret"]].to_numpy(dtype=float),
        future_ret.to_numpy(dtype=float),
        ["noise", "leaky_future_ret"],
    )
    assert canary["leakage_detected"] is True
    assert any(f["feature"] == "leaky_future_ret" for f in canary["flagged_features"])

    res = EnsemblePipeline(horizon="15m").fit_and_evaluate(df, feature_cols=["noise", "leaky_future_ret"])
    assert res.promoted is False
    assert res.status == "REJECTED"
    assert res.leakage_canary["leakage_detected"] is True


def test_non_flat_wilson_ci_and_per_class_ece() -> None:
    y = np.array([1, 1, -1, 0, 1, -1, -1, 0, 1, -1])
    p = np.tile(np.array([[0.3, 0.3, 0.4]]), (10, 1))
    c = np.tile(np.array([[0.35, 0.30, 0.35]]), (10, 1))
    nf = non_flat_binary_metrics(y, p, clim_probs_down_side_up=c)
    assert nf["n_non_flat"] == 8
    assert nf["accuracy"] == pytest.approx(0.5)
    assert 0.0 <= nf["accuracy_ci_low"] < 0.5 < nf["accuracy_ci_high"] <= 1.0
    ece = per_class_ece(y, p)
    assert set(ece.keys()) == {"DOWN", "SIDEWAYS", "UP"}


def test_unfitted_models_explicitly_report_metadata_and_fallback() -> None:
    for cls, expected_status in (
        (DirectionPredictor(horizon="15m"), "UNFITTED"),
        (PositioningPredictor(), "HEURISTIC_FALLBACK"),
        (VolatilityForecaster(), "UNFITTED"),
        (OptionPremiumPredictor(), "HEURISTIC_FALLBACK"),
        (MarketRegimeClassifier(), "UNFITTED"),
    ):
        meta = cls.get_metadata()
        assert meta["training_status"] == expected_status
        assert meta["using_fallback"] is True
        assert meta["sample_count"] == 0
