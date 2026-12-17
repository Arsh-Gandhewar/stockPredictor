"""Tests for dedicated 15m, 30m, and 60m short-term NIFTY 50 training, causality, and API routes."""

from datetime import datetime, timedelta
from pathlib import Path
from fastapi.testclient import TestClient
import numpy as np
import pandas as pd

from nifty_fno.api.main import create_app
from nifty_fno.ml.short_term_trainer import (
    SHORT_TERM_FEATURES,
    SHORT_TERM_HORIZONS,
    compute_intraday_short_term_features,
    predict_from_horizon_artifact,
    train_and_export_short_term_bundle,
    train_short_term_horizon,
)
from nifty_fno.models.time_contracts import IST
from nifty_fno.settings import AppSettings

SERVICE_ROOT = Path(__file__).resolve().parents[1]
RULES_DIR = SERVICE_ROOT / "config" / "rules"
REPLAY_DIR = Path(__file__).resolve().parent / "fixtures" / "synthetic_replay"


def _make_intraday_df(n: int = 240, step_minutes: int = 15) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    base = datetime(2026, 9, 1, 9, 15, tzinfo=IST)
    rows = []
    px = 25100.0
    for i in range(n):
        day = i // 25
        slot = i % 25
        ev = base + timedelta(days=day, minutes=slot * step_minutes)
        kn = ev + timedelta(minutes=step_minutes)
        # Weak momentum regime so labels span down/sideways/up naturally
        drift = 2.0 * np.sin(i / 7.0)
        chg = float(rng.normal(drift, 14.0))
        op = px
        cl = op + chg
        hi = max(op, cl) + float(abs(rng.normal(5.0, 3.0)))
        lo = min(op, cl) - float(abs(rng.normal(5.0, 3.0)))
        px = cl
        rows.append(
            {
                "event_time": ev,
                "known_at": kn,
                "open": round(op, 2),
                "high": round(hi, 2),
                "low": round(lo, 2),
                "close": round(cl, 2),
                "volume": 0.0,  # verify index spot zero-volume VWAP fallback works cleanly
            }
        )
    return pd.DataFrame(rows)


def test_short_term_features_strict_causality_under_future_mutation() -> None:
    df_full = _make_intraday_df(120, 15)
    f_full = compute_intraday_short_term_features(df_full, annual_periods=252 * 25)

    cutoff = 80
    df_cut = df_full.iloc[: cutoff + 1].copy()
    f_cut = compute_intraday_short_term_features(df_cut, annual_periods=252 * 25)

    for col in SHORT_TERM_FEATURES:
        assert np.allclose(
            f_full[col].iloc[26 : cutoff + 1].to_numpy(),
            f_cut[col].iloc[26 : cutoff + 1].to_numpy(),
            atol=1e-10,
        ), f"Feature {col} leaked future bars past index {cutoff}"


def test_short_term_trainer_produces_valid_calibrated_bundle_and_60pct_gate(tmp_path: Path) -> None:
    df15 = _make_intraday_df(260, 15)
    df60 = _make_intraday_df(260, 60)

    bundle = train_and_export_short_term_bundle(
        output_dir=tmp_path / "trained",
        df_15m=df15,
        df_60m=df60,
    )
    assert set(bundle["horizons"].keys()) == set(SHORT_TERM_HORIZONS)
    assert (tmp_path / "trained" / "short_term_bundle.json").exists()

    for h in SHORT_TERM_HORIZONS:
        art = bundle["horizons"][h]
        assert len(art["lgbm_trees"]) == 28 * 3
        assert len(art["isotonic_knots"]) == 3
        assert set(art["feature_importances"].keys()) == set(SHORT_TERM_FEATURES)
        # Inference on fresh causal matrix matches probabilities summing cleanly to 1.0
        src = df60 if h == "60m" else df15
        feat = compute_intraday_short_term_features(src, annual_periods=art["annual_periods"])
        X = feat[list(SHORT_TERM_FEATURES)].tail(5).to_numpy(dtype=float)
        probs, pred_ret, pred_rng = predict_from_horizon_artifact(art, X)
        assert probs.shape == (5, 3)
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)
        assert np.all(pred_rng > 0)
        assert art["metrics"]["test"]["suspected_leakage"] is False


def test_train_short_term_endpoint_updates_orchestrator(tmp_path: Path) -> None:
    settings = AppSettings(
        rules_dir=RULES_DIR,
        replay_data_dir=REPLAY_DIR,
        data_provider="demo",
        demo_mode=True,
        model_artifacts_dir=tmp_path / "models",
        mlflow_tracking_uri="",
        database_url=f"sqlite:///{(tmp_path / 'st_api.db').as_posix()}",
    )
    app = create_app(settings)
    # Give orchestrator enough bars for chronological 15m-60m split inside offline test
    app.state.orchestrator._candles_df = _make_intraday_df(200, 15)
    client = TestClient(app)

    resp = client.post("/api/models/train-short-term?fetch_live=false")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["status"] == "TRAINED"
    assert set(body["horizons"].keys()) == {"15m", "30m", "60m"}

    perf = client.get("/api/models/performance").json()
    by_h = {m["horizon"]: m for m in perf["models"]}
    for h in ("15m", "30m", "60m"):
        assert "lgbm-logreg-iso" in by_h[h]["model_version"]


def test_chart_patterns_cover_textbook_setups_and_api_chat(tmp_path: Path) -> None:
    from nifty_fno.analytics.chart_patterns import CHART_PATTERN_FEATURE_NAMES, compute_chart_pattern_features

    assert len(CHART_PATTERN_FEATURE_NAMES) == 22
    assert len(SHORT_TERM_FEATURES) == 36

    # Craft deterministic bars ending in Double Bottom (W) breakout + Bullish Engulfing
    base = datetime(2026, 9, 1, 9, 15, tzinfo=IST)
    closes = [
        25200, 25180, 25150, 25100, 25050, 25020, 24980, 24960, 24940, 24900,  # trough 1 near idx 10
        24880, 24910, 24950, 25000, 25040, 25080, 25060, 25020, 24980, 24940,  # neckline peak ~25080 at idx 15
        24910, 24885, 24920, 24970, 25010, 25040, 25060, 25075, 25065, 25125,  # trough 2 near idx 21, breakout above neckline at end
    ]
    rows = []
    for i, cl in enumerate(closes):
        op = float(closes[-2] - 6) if i == len(closes) - 1 else (float(cl + 8) if i == len(closes) - 2 else float(cl + 4 if i % 2 else cl - 4))
        rows.append(
            {
                "event_time": base + timedelta(minutes=15 * i),
                "known_at": base + timedelta(minutes=15 * (i + 1)),
                "open": float(op),
                "high": float(max(op, cl) + 8.0),
                "low": float(min(op, cl) - 8.0),
                "close": float(cl),
                "volume": 0.0,
            }
        )
    df = pd.DataFrame(rows)
    pat_df = compute_chart_pattern_features(df)
    assert pat_df["pat_double_top_bottom"].iloc[-1] > 0.5
    assert pat_df["pat_engulfing"].iloc[-1] == 1.0

    # Verify technicals & chatbot surface active chart patterns cleanly
    settings = AppSettings(
        rules_dir=RULES_DIR,
        replay_data_dir=REPLAY_DIR,
        data_provider="demo",
        demo_mode=True,
        mlflow_tracking_uri="",
        database_url=f"sqlite:///{(tmp_path / 'pat_api.db').as_posix()}",
    )
    app = create_app(settings)
    client = TestClient(app)
    breadth = client.get("/api/market/breadth").json()
    assert "active_patterns" in breadth["technicals"]
    chat = client.post("/api/chat", json={"question": "What chart patterns are visible on NIFTY right now?"}).json()
    assert chat["grounded"] is True
    assert "Chart" in chat["answer"] or "Pattern" in chat["answer"] or "pattern" in chat["answer"]
