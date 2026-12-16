"""Tests for Phase 2 multi-broker adapters, 20-table DB, Parquet, Redis, CSV import, and stream hub."""

import asyncio
from datetime import date, datetime
from pathlib import Path
import httpx
import pytest
from sqlalchemy import inspect

from nifty_fno.adapters import (
    AdapterError,
    DemoMarketDataAdapter,
    DhanHQReadOnlyAdapter,
    KiteReadOnlyAdapter,
    LicensedNseFeedAdapter,
    UpstoxReadOnlyAdapter,
)
from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.db.session import create_db_engine, init_db, session_scope
from nifty_fno.loaders.csv_importer import import_ohlcv_csv, import_option_chain_csv
from nifty_fno.models.time_contracts import IST
from nifty_fno.settings import AppSettings
from nifty_fno.storage import ParquetArchiveStore, RedisCacheClient
from nifty_fno.stream import LiveStreamManager


RULES_DIR = Path(__file__).resolve().parents[1] / "config" / "rules"


def test_all_20_required_database_tables_created(tmp_path: Path) -> None:
    engine = create_db_engine(f"sqlite:///{(tmp_path / 'schema20.db').as_posix()}")
    init_db(engine)
    inspector = inspect(engine)
    existing = set(inspector.get_table_names())
    required_20 = {
        "market_ticks",
        "ohlc_candles",
        "option_chain_snapshots",
        "options_contracts",
        "contract_master",
        "futures_data",
        "market_features",
        "technical_indicators",
        "volatility_features",
        "market_breadth",
        "news_events",
        "economic_events",
        "model_predictions",
        "generated_signals",
        "signal_outcomes",
        "paper_trades",
        "backtest_results",
        "model_registry",
        "model_performance",
        "data_quality_logs",
    }
    missing = required_20 - existing
    assert not missing, f"Missing required tables: {missing}"


def test_upstox_dhan_kite_and_licensed_nse_adapters_mocked() -> None:
    rules = DatedRuleResolver(RULES_DIR)

    # 1. Upstox v2
    def upstox_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v2/option/chain":
            return httpx.Response(
                200,
                json={
                    "status": "success",
                    "data": [
                        {
                            "strike_price": 24800,
                            "underlying_spot_price": 24810.0,
                            "call_options": {
                                "market_data": {"ltp": 140.0, "volume": 10000, "oi": 250000, "prev_oi": 220000},
                                "option_greeks": {"delta": 0.52, "gamma": 0.001, "theta": -8.0, "vega": 11.0, "iv": 13.4},
                            },
                            "put_options": {
                                "market_data": {"ltp": 122.0, "volume": 9000, "oi": 240000, "prev_oi": 245000},
                                "option_greeks": {"delta": -0.48, "iv": 13.8},
                            },
                        }
                    ],
                },
            )
        return httpx.Response(404)

    upstox = UpstoxReadOnlyAdapter(
        AppSettings(rules_dir=RULES_DIR, upstox_access_token="upstox-test-tok"),
        rules,
        client=httpx.Client(transport=httpx.MockTransport(upstox_handler)),
    )
    up_chain = upstox.fetch_option_chain(date(2026, 12, 29), as_of=datetime(2026, 12, 16, 10, 0, tzinfo=IST))
    assert len(up_chain) == 2
    assert up_chain[0].iv == pytest.approx(0.134)
    assert up_chain[0].oi_change == 30000

    # 2. DhanHQ v2 with 3-second cooldown gate
    dhan_calls = {"count": 0}
    mono_t = {"now": 100.0}

    def dhan_handler(req: httpx.Request) -> httpx.Response:
        dhan_calls["count"] += 1
        return httpx.Response(
            200,
            json={
                "data": {
                    "last_price": 24815.0,
                    "oc": {
                        "24800": {
                            "ce": {"last_price": 142.0, "oi": 300000, "previous_oi": 280000, "implied_volatility": 13.5},
                            "pe": {"last_price": 120.0, "oi": 290000, "previous_oi": 295000, "implied_volatility": 14.0},
                        }
                    },
                }
            },
        )

    dhan = DhanHQReadOnlyAdapter(
        AppSettings(rules_dir=RULES_DIR, dhan_client_id="cid", dhan_access_token="dtok"),
        rules,
        client=httpx.Client(transport=httpx.MockTransport(dhan_handler)),
        clock=lambda: mono_t["now"],
    )
    exp = date(2026, 12, 29)
    c1 = dhan.fetch_option_chain(exp, as_of=datetime(2026, 12, 16, 10, 0, tzinfo=IST))
    mono_t["now"] = 101.5  # Within 3.0s -> MUST reuse cached chain!
    c2 = dhan.fetch_option_chain(exp, as_of=datetime(2026, 12, 16, 10, 0, tzinfo=IST))
    assert dhan_calls["count"] == 1 and len(c1) == 2 and len(c2) == 2
    mono_t["now"] = 103.5  # Past 3.0s -> fetches fresh
    dhan.fetch_option_chain(exp, as_of=datetime(2026, 12, 16, 10, 0, tzinfo=IST))
    assert dhan_calls["count"] == 2

    # 3. Kite Connect v3
    def kite_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/instruments":
            return httpx.Response(
                200,
                text="instrument_token,tradingsymbol,name,expiry,strike,instrument_type,segment\n"
                "1001,NIFTY26DEC24800CE,NIFTY,2026-12-29,24800,CE,NFO-OPT\n",
            )
        if req.url.path == "/quote":
            return httpx.Response(
                200,
                json={
                    "status": "success",
                    "data": {
                        "NFO:NIFTY26DEC24800CE": {
                            "last_price": 141.0,
                            "volume": 50000,
                            "oi": 450000,
                            "depth": {"buy": [{"price": 140.5}], "sell": [{"price": 141.5}]},
                        }
                    },
                },
            )
        return httpx.Response(404)

    kite = KiteReadOnlyAdapter(
        AppSettings(rules_dir=RULES_DIR, kite_api_key="kkey", kite_access_token="ktok"),
        rules,
        client=httpx.Client(transport=httpx.MockTransport(kite_handler)),
    )
    kc = kite.fetch_option_chain(exp, as_of=datetime(2026, 12, 16, 10, 0, tzinfo=IST))
    assert len(kc) == 1 and kc[0].bid == 140.5 and kc[0].ask == 141.5

    # 4. Licensed NSE fails closed when unconfigured
    nse_lic = LicensedNseFeedAdapter(AppSettings(rules_dir=RULES_DIR))
    with pytest.raises(AdapterError, match="LICENSED_NSE_FEED_UNAVAILABLE"):
        nse_lic.fetch_option_chain(exp)


def test_demo_adapter_explicitly_labelled_and_deterministic() -> None:
    rules = DatedRuleResolver(RULES_DIR)
    demo = DemoMarketDataAdapter(rules, seed=123)
    ts = datetime(2026, 12, 16, 10, 0, tzinfo=IST)
    fut = demo.fetch_futures_quote(date(2026, 12, 29), as_of=ts)
    chain = demo.fetch_option_chain(date(2026, 12, 29), as_of=ts)
    assert fut.source == "DEMO_MODE_SYNTHETIC"
    assert len(chain) == 34  # 17 strikes * CE/PE
    assert all(r.source == "DEMO_MODE_SYNTHETIC" and r.lot_size == 65 for r in chain)


def test_parquet_redis_csv_importer_and_live_stream_hub(tmp_path: Path) -> None:
    # Parquet round-trip with strict point-in-time cutoff
    pq_store = ParquetArchiveStore(tmp_path / "parquet")
    pq_store.write_partition(
        "ohlc_candles",
        date(2026, 12, 16),
        [
            {
                "event_time": datetime(2026, 12, 16, 9, 15, tzinfo=IST),
                "known_at": datetime(2026, 12, 16, 9, 16, tzinfo=IST),
                "symbol": "NIFTY",
                "close": 24810.0,
            },
            {
                "event_time": datetime(2026, 12, 16, 9, 30, tzinfo=IST),
                "known_at": datetime(2026, 12, 16, 9, 31, tzinfo=IST),
                "symbol": "NIFTY",
                "close": 24840.0,
            },
        ],
    )
    df_filtered = pq_store.read_dataset(
        "ohlc_candles", decision_time=datetime(2026, 12, 16, 9, 20, tzinfo=IST)
    )
    assert len(df_filtered) == 1
    assert float(df_filtered.iloc[0]["close"]) == 24810.0

    # Redis cache fallback & PubSub
    cache = RedisCacheClient(redis_url=None)
    assert cache.backend_name == "memory_fallback"
    cache.set_json("nifty:spot", {"ltp": 24815.0}, ttl_seconds=10)
    assert cache.get_json("nifty:spot") == {"ltp": 24815.0}

    # CSV Importer dedup
    csv_file = tmp_path / "hist.csv"
    csv_file.write_text(
        "event_time,open,high,low,close,volume\n"
        "2026-12-15T09:15:00+05:30,24750,24820,24740,24805,120000\n"
        "2026-12-15T09:15:00+05:30,24750,24820,24740,24805,120000\n",
        encoding="utf-8",
    )
    engine = create_db_engine(f"sqlite:///{(tmp_path / 'csv.db').as_posix()}")
    init_db(engine)
    with session_scope(engine) as sess:
        stats = import_ohlcv_csv(csv_file, sess)
        assert stats == {"raw_rows": 2, "inserted": 1, "duplicates": 1}

    # LiveStreamManager out-of-order, dup, stale, gap, and reconnect
    hub = LiveStreamManager(provider="demo_mode", is_demo=True, stale_threshold_sec=10.0)
    r1 = hub.process_tick(
        symbol_key="NIFTY",
        event_time=datetime(2026, 12, 16, 9, 20, tzinfo=IST),
        known_at=datetime(2026, 12, 16, 9, 20, 2, tzinfo=IST),
    )
    assert r1.accepted
    r_dup = hub.process_tick(
        symbol_key="NIFTY",
        event_time=datetime(2026, 12, 16, 9, 20, tzinfo=IST),
        known_at=datetime(2026, 12, 16, 9, 20, 3, tzinfo=IST),
    )
    assert r_dup.is_duplicate
    r_ooo = hub.process_tick(
        symbol_key="NIFTY",
        event_time=datetime(2026, 12, 16, 9, 19, tzinfo=IST),
        known_at=datetime(2026, 12, 16, 9, 20, 4, tzinfo=IST),
    )
    assert r_ooo.is_out_of_order
    r_stale = hub.process_tick(
        symbol_key="NIFTY",
        event_time=datetime(2026, 12, 16, 9, 22, tzinfo=IST),
        known_at=datetime(2026, 12, 16, 9, 22, 25, tzinfo=IST),
    )
    assert r_stale.is_stale and not r_stale.accepted
    assert hub.metrics.missing_gaps_detected == 1

    attempts = {"n": 0}

    async def flaky_conn() -> None:
        attempts["n"] += 1
        if attempts["n"] < 2:
            raise ConnectionError("ws dropped")

    async def no_sleep(_: float) -> None:
        return None

    asyncio.run(hub.run_with_reconnect(flaky_conn, max_attempts=3, sleep_fn=no_sleep))
    assert hub.metrics.reconnect_count == 1 and hub.metrics.connection_state == "CONNECTED"
