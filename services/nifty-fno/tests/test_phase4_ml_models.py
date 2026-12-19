"""Tests for Phase 4 Models A-G, 9 independent horizons, calibration, MLflow, and walk-forward."""

from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from nifty_fno.analytics.technicals import compute_technical_indicators
from nifty_fno.ml import (
    BaselineRepeatYesterday,
    DirectionPredictor,
    EnsemblePipeline,
    FinancialNewsAnalyzer,
    HORIZONS,
    MarketRegimeClassifier,
    NoTradeBaseline,
    OptionPremiumPredictor,
    PositioningPredictor,
    VolatilityForecaster,
    build_horizon_dataset,
    compute_calibration_metrics,
    purged_walk_forward_splits,
)
from nifty_fno.models.time_contracts import IST


def _synthetic_feature_frame(n: int = 160) -> pd.DataFrame:
    rng = np.random.default_rng(99)
    base = datetime(2026, 9, 1, 9, 15, tzinfo=IST)
    rows = []
    px = 24400.0
    for i in range(n):
        ev = base + timedelta(days=i // 10, minutes=(i % 10) * 15)
        kn = ev + timedelta(seconds=2)
        step = float(rng.normal(1.5, 18.0))
        op = px
        cl = px + step
        hi = max(op, cl) + float(abs(rng.normal(6.0, 4.0)))
        lo = min(op, cl) - float(abs(rng.normal(6.0, 4.0)))
        px = cl
        rows.append(
            {
                "event_time": ev,
                "known_at": kn,
                "open": op,
                "high": hi,
                "low": lo,
                "close": cl,
                "volume": 60000 + i * 200,
                "pcr_oi": float(np.clip(1.0 + rng.normal(0.0, 0.12), 0.6, 1.6)),
                "futures_basis_pct": float(0.002 + rng.normal(0.0, 0.0004)),
                "atm_straddle_pct": float(np.clip(0.012 + rng.normal(0.0, 0.002), 0.005, 0.03)),
                "iv_skew_otm": float(0.015 + rng.normal(0.0, 0.003)),
                "net_gamma_oi_proxy": float(rng.normal(15000.0, 5000.0)),
            }
        )
    df = compute_technical_indicators(pd.DataFrame(rows))
    df["ret_1"] = df["close"].pct_change().fillna(0.0)
    df["ret_5"] = df["close"].pct_change(5).fillna(0.0)
    return df


def test_all_9_horizons_and_purged_walk_forward_no_overlap() -> None:
    assert HORIZONS == ("1m", "5m", "15m", "30m", "60m", "intraday", "1d", "3d", "7d")
    df = _synthetic_feature_frame(140)
    for h in HORIZONS:
        labeled = build_horizon_dataset(df, horizon=h)
        # Session-aware intraday filtering drops the last `bars_ahead` bars of each 10-bar day
        # (so `intraday` k=5 yields 14 * 5 = 70 valid within-session rows instead of overnight gap rows)
        min_expected = 60 if h == "intraday" else 100
        assert len(labeled) > min_expected
        assert (labeled["target_horizon"] == h).all()
        assert set(labeled["target_direction"].unique()).issubset({-1, 0, 1})

    splits_iter, holdout = purged_walk_forward_splits(120, n_splits=3, purge_gap=3, embargo=2)
    splits = list(splits_iter)
    assert len(splits) >= 1
    for tr, va, te in splits:
        assert tr.max() + 3 <= va.min()
        assert va.max() + 3 <= te.min()
        assert te.max() < holdout.min()


def test_models_a_to_f_individual_outputs() -> None:
    df = _synthetic_feature_frame(160)
    labeled = build_horizon_dataset(df, horizon="15m", bars_ahead_override=2)
    fcols = ["rsi_14", "macd_hist", "dist_vwap", "dist_ema_20", "atr_pct", "bb_width", "rvol", "mtf_trend_alignment"]

    # Baselines + Model A (Direction: LogReg, RF, XGBoost, LightGBM)
    no_trade = NoTradeBaseline().predict_proba_classes(5)
    assert np.all(no_trade[:, 1] == 1.0)
    rep = BaselineRepeatYesterday().predict_from_last_direction(np.array([1, -1, 0]))
    assert rep.shape == (3, 3)

    for kind in ("logistic_regression", "random_forest", "xgboost", "lightgbm"):
        dp = DirectionPredictor(horizon="15m", model_kind=kind, feature_cols=fcols).fit(labeled.iloc[:100])
        preds = dp.predict(labeled.iloc[100:105])
        assert len(preds) == 5
        assert abs(preds[0].prob_up + preds[0].prob_down + preds[0].prob_sideways - 1.0) < 1e-4

    # Model B (Positioning + CUSUM)
    pos_model = PositioningPredictor().fit(labeled.iloc[:100])
    p_series = pd.Series([1.0, 1.01, 0.99, 1.02, 1.0, 1.01, 1.95])
    pos_fc = pos_model.predict({"pcr_oi": 1.95}, pcr_history=p_series)
    assert pos_fc.cusum_changepoint_detected and pos_fc.predicted_regime == "ACCUMULATION"

    # Model C (GARCH / EGARCH / HAR-RV / Quantile)
    vf = VolatilityForecaster().fit(labeled.iloc[:100])
    v_fc = vf.predict(
        returns_history=labeled["ret_1"].iloc[:100],
        rv_history=labeled["rv_garman_klass"].iloc[:100],
        latest_row=labeled.iloc[[105]],
        implied_vol=0.14,
    )
    assert 0.04 <= v_fc.garch_annual_vol <= 1.2
    assert 0.04 <= v_fc.egarch_annual_vol <= 1.2
    assert v_fc.quantile_range_p10 <= v_fc.quantile_range_p50 <= v_fc.quantile_range_p90

    # Model D (Option Premium)
    prem_fc = OptionPremiumPredictor().predict(
        current_premium=140.0,
        forecast_underlying_move_pts=80.0,
        forecast_iv_shift=0.005,
        delta=0.52,
        gamma=0.0011,
        theta_daily=-9.0,
        vega_1pct=11.0,
        dte_days=5.0,
        holding_days=0.25,
    )
    assert prem_fc.predicted_premium > 140.0
    assert prem_fc.lower_uncertainty_premium <= prem_fc.predicted_premium <= prem_fc.upper_uncertainty_premium

    # Model E (Market Regime Classifier)
    reg_clf = MarketRegimeClassifier().fit(labeled.iloc[:100])
    reg_fc = reg_clf.predict_latest(labeled.iloc[:105])
    assert reg_fc.label in {
        "BULLISH_TRENDING",
        "BEARISH_TRENDING",
        "SIDEWAYS",
        "HIGH_VOLATILITY",
        "LOW_VOLATILITY",
        "TRANSITIONING",
    }

    # Model F (News Sentiment & Forward Cutoff)
    news = FinancialNewsAnalyzer(enable_finbert=False)
    cutoff = datetime(2026, 12, 16, 10, 0, tzinfo=IST)
    n_out = news.analyze_headline(
        news_id="N1",
        headline="RBI MPC signals rate cut amid cooling inflation",
        event_time=datetime(2026, 12, 16, 10, 5, tzinfo=IST),
        known_at=datetime(2026, 12, 16, 10, 6, tzinfo=IST),
        forward_only_cutoff=cutoff,
    )
    assert n_out.sentiment_label == "bullish" and n_out.event_category == "RBI"
    with pytest.raises(ValueError, match="pre-cutoff"):
        news.analyze_headline(
            news_id="N0",
            headline="Old headline",
            event_time=datetime(2026, 12, 10, 10, 0, tzinfo=IST),
            known_at=datetime(2026, 12, 10, 10, 5, tzinfo=IST),
            forward_only_cutoff=cutoff,
        )


def test_model_g_ensemble_calibration_mlflow_and_leakage_gate(tmp_path: Path) -> None:
    df = _synthetic_feature_frame(160)
    fcols = ["rsi_14", "macd_hist", "dist_vwap", "dist_ema_20", "atr_pct", "bb_width", "rvol", "mtf_trend_alignment"]
    ens = EnsemblePipeline(
        horizon="15m",
        mlflow_tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
    )
    res = ens.fit_and_evaluate(df, feature_cols=fcols)
    assert res.mlflow_run_id is not None
    assert res.test_metrics.sample_count > 0

    # Suspected leakage test: hit rate > 60% MUST flag suspected_leakage=True
    y_perfect = np.array([1, 1, -1, -1, 0, 1, -1, 1, 1, -1])
    p_perfect = np.array([[0.05, 0.05, 0.90] if y > 0 else ([0.90, 0.05, 0.05] if y < 0 else [0.05, 0.90, 0.05]) for y in y_perfect])
    m_leak = compute_calibration_metrics(y_perfect, p_perfect)
    assert m_leak.suspected_leakage is True

    # Boundary test around 60% cap: 70% triggers leakage flag, 50% does not
    p_70 = p_perfect.copy()
    for idx in range(3):
        p_70[idx] = np.array([0.05, 0.90, 0.05]) if y_perfect[idx] != 0 else np.array([0.90, 0.05, 0.05])
    assert compute_calibration_metrics(y_perfect, p_70).suspected_leakage is True

    p_50 = p_perfect.copy()
    for idx in range(5):
        p_50[idx] = np.array([0.05, 0.90, 0.05]) if y_perfect[idx] != 0 else np.array([0.90, 0.05, 0.05])
    assert compute_calibration_metrics(y_perfect, p_50).suspected_leakage is False

    # Calibration degradation alert triggers when Brier exceeds threshold
    p_bad = np.tile(np.array([[0.90, 0.05, 0.05]]), (10, 1))
    m_bad = compute_calibration_metrics(np.ones(10, dtype=int), p_bad, brier_degradation_limit=0.30)
    assert m_bad.calibration_degraded is True
