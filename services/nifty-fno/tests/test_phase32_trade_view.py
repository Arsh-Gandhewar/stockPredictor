"""Phase 32 TDD tests: local-only paper-trade view, touch-probability model, immutable label, fresh chain, append-only log."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
import json
import sqlite3
from typing import Any

from fastapi.testclient import TestClient
import httpx
import numpy as np
import pandas as pd
import pytest

from nifty_fno.api.main import create_app
from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.models.market_records import OptionChainMinuteRecord
from nifty_fno.models.time_contracts import IST
from nifty_fno.settings import AppSettings

SERVICE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SERVICE_ROOT.parents[1]


def _make_ohlc(n: int = 240, *, intraday: bool = False, seed: int = 21) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    if intraday:
        ts: list[datetime] = []
        d = date(2026, 1, 2)
        while len(ts) < n:
            if d.weekday() < 5:
                for bar in range(25):
                    if len(ts) >= n:
                        break
                    dt = datetime(d.year, d.month, d.day, 9, 15, tzinfo=IST) + timedelta(minutes=15 * bar)
                    ts.append(dt)
            d += timedelta(days=1)
    else:
        ts = [
            datetime(d.year, d.month, d.day, 15, 30, tzinfo=IST)
            for d in pd.bdate_range("2025-01-01", periods=n).date
        ]
    close = 24500.0 * np.exp(np.cumsum(rng.normal(0.0, 0.004 if intraday else 0.009, n)))
    open_p = close * np.exp(rng.normal(0.0, 0.001, n))
    high = np.maximum(open_p, close) * (1.0 + np.abs(rng.normal(0.0, 0.0025 if intraday else 0.005, n)))
    low = np.minimum(open_p, close) * (1.0 - np.abs(rng.normal(0.0, 0.0025 if intraday else 0.005, n)))
    return pd.DataFrame(
        {
            "event_time": ts,
            "known_at": ts,
            "open": open_p,
            "high": high,
            "low": low,
            "close": close,
            "volume": 1000,
        }
    )


def _fresh_chain(as_of: datetime, spot: float = 25000.0, age_sec: float = 5.0) -> list[OptionChainMinuteRecord]:
    known = as_of - timedelta(seconds=age_sec)
    exp = date(2026, 12, 29)
    rows: list[OptionChainMinuteRecord] = []
    for strike in (24950.0, 25000.0, 25050.0):
        for opt in ("CE", "PE"):
            rows.append(
                OptionChainMinuteRecord(
                    event_time=known,
                    known_at=known,
                    ingested_at=known,
                    underlying="NIFTY",
                    expiry_date=exp,
                    strike=strike,
                    option_type=opt,
                    lot_size=65,
                    ltp=145.0,
                    bid=144.0,
                    ask=146.0,
                    bid_qty=650,
                    ask_qty=650,
                    volume=50000,
                    open_interest=250000,
                    oi_change=12000,
                    iv=0.145,
                    delta=0.50 if opt == "CE" else -0.50,
                    gamma=0.001,
                    theta=-12.0,
                    vega=8.0,
                    data_source="test_live_chain",
                )
            )
    return rows


def test_trade_view_feature_off_by_default(tmp_path: Path) -> None:
    s = AppSettings(
        data_provider="demo",
        demo_mode=True,
        database_url=f"sqlite:///{(tmp_path / 'tv.db').as_posix()}",
        parquet_data_dir=tmp_path / "parquet",
        model_artifacts_dir=tmp_path / "models",
        mlflow_tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
    )
    assert s.trade_view_enabled is False
    client = TestClient(create_app(s))
    assert client.get("/api/trade-view").status_code == 403
    assert client.get("/api/trade-view/history").status_code == 403
    assert client.post("/api/trade-view/reword", json={"horizon": "15m"}).status_code == 403
    cap = client.get("/api/chat/capabilities").json()
    assert cap["trade_view_enabled"] is False


def test_touch_probability_model_is_causal_and_scored_vs_vol_baseline() -> None:
    from nifty_fno.ml.touch_prob import build_touch_dataset, evaluate_touch_horizon

    df = _make_ohlc(260, intraday=True, seed=31)
    ds1 = build_touch_dataset(df, bars_ahead=1, is_intraday=True, vol_window=20, min_vol_obs=10, sigma_mult=1.0)
    assert ds1["touch_up"].isin([0.0, 1.0, np.nan]).all()
    # Last bar of every session (index 24, 49, ...) must be NaN (never crosses overnight)
    assert pd.isna(ds1.loc[24, "touch_up"])
    assert pd.isna(ds1.loc[24, "touch_down"])

    # Mutating future bars must leave past features & barrier levels bitwise identical
    df2 = df.copy()
    df2.loc[100:, ["open", "high", "low", "close"]] *= 1.3
    ds2 = build_touch_dataset(df2, bars_ahead=1, is_intraday=True, vol_window=20, min_vol_obs=10, sigma_mult=1.0)
    np.testing.assert_allclose(
        ds1.loc[:99, "barrier_x_pct"].to_numpy(),
        ds2.loc[:99, "barrier_x_pct"].to_numpy(),
        equal_nan=True,
    )

    rep = evaluate_touch_horizon(
        df,
        horizon_label="15m",
        bars_ahead=1,
        is_intraday=True,
        vol_window=20,
        min_vol_obs=10,
        sigma_mult=1.0,
    )
    for side in ("up", "down"):
        m = rep[side]
        assert 0.0 <= m["brier_model"] <= 1.0
        assert 0.0 <= m["brier_baseline"] <= 1.0
        assert 0.0 <= m["ece_model"] <= 1.0
        assert m["n_oos"] > 0
        assert len(m["reliability_bins"]) > 0


def test_card_label_cannot_be_removed_and_requires_fresh_chain() -> None:
    from nifty_fno.trade_view.card import build_paper_trade_card

    rules = DatedRuleResolver(SERVICE_ROOT / "config" / "rules")
    as_of = datetime(2026, 12, 24, 11, 0, tzinfo=IST)

    # 1. Missing chain -> NO strike, NO premium, NO breakeven, NO max_loss; UNPROVEN label forced
    c_none = build_paper_trade_card(
        horizon="15m",
        as_of_ist=as_of,
        spot=25000.0,
        prob_up=0.52,
        prob_sideways=0.28,
        prob_down=0.20,
        touch_up_prob=0.35,
        touch_down_prob=0.22,
        barrier_pts=60.0,
        chain=None,
        rules=rules,
        walk_forward_verdict="NO_SKILL",
        live_oos_status="INSUFFICIENT_DATA",
        measured_hit_rate=None,
        sample_size=0,
        reliability_label_override="PROVEN EDGE",  # Must be ignored!
    )
    assert c_none["lean"] == "CE"
    assert c_none["reliability_label"] == "UNPROVEN - paper trade"
    assert c_none["strike"] is None
    assert c_none["premium"] is None
    assert c_none["breakeven"] is None
    assert c_none["max_loss_inr"] is None
    assert c_none["order_execution"] == "DISABLED_PAPER_ONLY"

    # 2. Stale chain (age=600s > 300s) -> still NO strike / premium!
    stale_chain = _fresh_chain(as_of, spot=25000.0, age_sec=600.0)
    c_stale = build_paper_trade_card(
        horizon="15m",
        as_of_ist=as_of,
        spot=25000.0,
        prob_up=0.20,
        prob_sideways=0.25,
        prob_down=0.55,
        touch_up_prob=0.18,
        touch_down_prob=0.40,
        barrier_pts=60.0,
        chain=stale_chain,
        rules=rules,
        walk_forward_verdict="VERIFIED_SKILL",  # Walk-forward alone is NOT enough!
        live_oos_status="PROVISIONAL",
        measured_hit_rate=None,
        sample_size=0,
    )
    assert c_stale["lean"] == "PE"
    assert c_stale["reliability_label"] == "UNPROVEN - paper trade"
    assert c_stale["strike"] is None
    assert c_stale["premium"] is None

    # 3. Fresh chain + min_prob_gap check (gap < 0.05 -> NONE)
    fresh = _fresh_chain(as_of, spot=25000.0, age_sec=10.0)
    c_flat = build_paper_trade_card(
        horizon="15m",
        as_of_ist=as_of,
        spot=25000.0,
        prob_up=0.35,
        prob_sideways=0.33,
        prob_down=0.32,
        touch_up_prob=0.30,
        touch_down_prob=0.29,
        barrier_pts=60.0,
        chain=fresh,
        rules=rules,
        walk_forward_verdict="NO_SKILL",
        live_oos_status="INSUFFICIENT_DATA",
        measured_hit_rate=None,
        sample_size=0,
    )
    assert c_flat["lean"] == "NONE"
    assert c_flat["strike"] is None
    assert c_flat["premium"] is None

    # 4. Fresh chain + clear CE lean -> strike, premium, dated breakeven, max_loss, exit level & time populated
    c_fresh = build_paper_trade_card(
        horizon="15m",
        as_of_ist=as_of,
        spot=25000.0,
        prob_up=0.55,
        prob_sideways=0.25,
        prob_down=0.20,
        touch_up_prob=0.41,
        touch_down_prob=0.19,
        barrier_pts=65.0,
        chain=fresh,
        rules=rules,
        walk_forward_verdict="NO_SKILL",
        live_oos_status="INSUFFICIENT_DATA",
        measured_hit_rate=0.44,
        sample_size=18,
    )
    assert c_fresh["lean"] == "CE"
    assert c_fresh["strike"] == 25000.0
    assert c_fresh["premium"] == 146.0  # ask price
    assert c_fresh["breakeven"] > 25146.0  # includes dated round-trip charges + slippage
    assert c_fresh["max_loss_inr"] > 146.0 * 65
    assert c_fresh["exit_level"] == pytest.approx(25065.0)
    assert "11:15:00" in c_fresh["exit_time_ist"]
    assert c_fresh["measured_hit_rate"] == pytest.approx(0.44)
    assert c_fresh["sample_size"] == 18

    # 5. ONLY walk-forward VERIFIED_SKILL AND live OOS ELIGIBLE lifts UNPROVEN label
    c_ver = build_paper_trade_card(
        horizon="15m",
        as_of_ist=as_of,
        spot=25000.0,
        prob_up=0.55,
        prob_sideways=0.25,
        prob_down=0.20,
        touch_up_prob=0.41,
        touch_down_prob=0.19,
        barrier_pts=65.0,
        chain=fresh,
        rules=rules,
        walk_forward_verdict="VERIFIED_SKILL",
        live_oos_status="ELIGIBLE",
        measured_hit_rate=0.56,
        sample_size=260,
    )
    assert "UNPROVEN" not in c_ver["reliability_label"]


def test_trade_view_log_is_append_only_and_resolves_vs_baselines(tmp_path: Path) -> None:
    from nifty_fno.storage.trade_view_log import TradeViewLogStore
    from nifty_fno.trade_view.card import build_paper_trade_card

    rules = DatedRuleResolver(SERVICE_ROOT / "config" / "rules")
    db = tmp_path / "trade_view_log.db"
    store = TradeViewLogStore(db, rules=rules)
    as_of = datetime(2026, 12, 24, 10, 0, tzinfo=IST)
    fresh = _fresh_chain(as_of, spot=25000.0, age_sec=5.0)
    card = build_paper_trade_card(
        horizon="15m",
        as_of_ist=as_of,
        spot=25000.0,
        prob_up=0.55,
        prob_sideways=0.25,
        prob_down=0.20,
        touch_up_prob=0.40,
        touch_down_prob=0.20,
        barrier_pts=50.0,
        chain=fresh,
        rules=rules,
        walk_forward_verdict="NO_SKILL",
        live_oos_status="INSUFFICIENT_DATA",
        measured_hit_rate=None,
        sample_size=0,
    )
    assert store.log_view(card) == "INSERTED"
    assert store.log_view(card) == "DUPLICATE_IDEMPOTENT"

    # Append-only trigger check on trade_views_log
    with sqlite3.connect(str(db)) as conn:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE trade_views_log SET reliability_label = 'FAKE'")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("DELETE FROM trade_views_log")

    # Resolve with a forward bar touching upside 25050
    res = store.resolve_view(
        view_id=card["view_id"],
        high_fwd=25075.0,
        low_fwd=24990.0,
        option_exit_bid=180.0,
    )
    assert res["level_up_touched"] is True
    assert res["level_down_touched"] is False
    assert res["no_trade_pnl_inr"] == 0.0
    assert res["random_lean"] in ("CE", "PE")
    assert res["option_net_pnl_inr"] is not None

    # Append-only trigger check on trade_view_outcomes
    with sqlite3.connect(str(db)) as conn:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE trade_view_outcomes SET option_net_pnl_inr = 999999.0")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("DELETE FROM trade_view_outcomes")

    summary = store.summarize_outcomes("15m")
    assert summary["sample_size"] == 1
    assert summary["measured_hit_rate"] == pytest.approx(1.0)
    assert summary["vs_no_trade_delta_inr"] == pytest.approx(res["option_net_pnl_inr"])


def test_local_llm_reword_cannot_remove_label_or_invent_numbers(monkeypatch: pytest.MonkeyPatch) -> None:
    from nifty_fno.chat.local_llm import OllamaLocalRewriter
    from nifty_fno.trade_view.card import build_paper_trade_card, reword_paper_trade_card

    rules = DatedRuleResolver(SERVICE_ROOT / "config" / "rules")
    as_of = datetime(2026, 12, 24, 10, 0, tzinfo=IST)
    card = build_paper_trade_card(
        horizon="15m",
        as_of_ist=as_of,
        spot=25000.0,
        prob_up=0.55,
        prob_sideways=0.25,
        prob_down=0.20,
        touch_up_prob=0.40,
        touch_down_prob=0.20,
        barrier_pts=50.0,
        chain=None,
        rules=rules,
        walk_forward_verdict="NO_SKILL",
        live_oos_status="INSUFFICIENT_DATA",
        measured_hit_rate=None,
        sample_size=0,
    )

    def fake_bad(self: httpx.Client, url: str, **kwargs: Any) -> httpx.Response:
        return httpx.Response(
            200,
            json={"message": {"content": json.dumps({"summary": "Buy guaranteed 29,000 breakout!", "bullets": []})}},
        )

    monkeypatch.setattr(httpx.Client, "post", fake_bad)
    rewriter = OllamaLocalRewriter(base_url="http://127.0.0.1:11434", model="qwen3.5:4b")
    out_bad = reword_paper_trade_card(card, rewriter=rewriter)
    assert out_bad["mode"] == "DETERMINISTIC_CARD"
    assert "UNPROVEN - paper trade" in out_bad["text"]
    assert "29,000" not in out_bad["text"]


def test_vercel_engine_does_not_expose_trade_view() -> None:
    vercel_src = (REPO_ROOT / "apps" / "web" / "src" / "lib" / "fno-vercel-engine.ts").read_text(encoding="utf-8")
    assert "/api/trade-view" not in vercel_src
