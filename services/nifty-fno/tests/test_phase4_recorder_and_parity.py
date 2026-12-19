"""Phase 4 tests: Parquet intraday recorder path, >=250-session gate, and Python/Vercel parity."""

from datetime import date, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from nifty_fno.adapters.replay_adapter import ReplayAdapter
from nifty_fno.api.main import create_app
from nifty_fno.calendar_rules import NSEExpiryCalendar
from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.db.session import create_db_engine, init_db, session_scope
from nifty_fno.models.market_records import OptionChainMinuteRecord
from nifty_fno.models.time_contracts import IST
from nifty_fno.recorder.chain_recorder import OptionChainRecorder
from nifty_fno.settings import AppSettings
from nifty_fno.storage.parquet_store import ParquetArchiveStore


SERVICE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SERVICE_ROOT.parents[1]
RULES_DIR = SERVICE_ROOT / "config" / "rules"
REPLAY_DIR = Path(__file__).resolve().parent / "fixtures" / "synthetic_replay"


def test_persist_snapshot_to_parquet_writes_option_chain_and_futures_with_known_at(tmp_path: Path) -> None:
    rules = DatedRuleResolver(RULES_DIR)
    calendar = NSEExpiryCalendar(rules)
    adapter = ReplayAdapter(REPLAY_DIR, rules)
    engine = create_db_engine(f"sqlite:///{(tmp_path / 'rec4.db').as_posix()}")
    init_db(engine)
    store = ParquetArchiveStore(tmp_path / "parquet")
    ts = datetime(2026, 12, 16, 9, 15, tzinfo=IST)
    kn = datetime(2026, 12, 16, 9, 15, 2, tzinfo=IST)
    expiry = date(2026, 12, 29)
    opt_rec = OptionChainMinuteRecord(
        event_time=ts,
        known_at=kn,
        expiry_date=expiry,
        strike=24850.0,
        option_type="CE",
        ltp=142.5,
        bid=142.0,
        ask=143.0,
        spot_price=24810.0,
        futures_price=24860.0,
        lot_size=65,
        source="synthetic_test_fixture",
    )
    fut_rec = {
        "event_time": ts,
        "known_at": kn,
        "trading_symbol": "NIFTY26DECFUT",
        "expiry_date": expiry.isoformat(),
        "ltp": 24860.0,
        "open_interest": 1250000,
        "source": "synthetic_test_fixture",
    }

    with session_scope(engine) as session:
        recorder = OptionChainRecorder(adapter=adapter, rules=rules, calendar=calendar, session=session)
        paths = recorder.persist_snapshot_to_parquet(
            parquet_store=store,
            partition_date=date(2026, 12, 16),
            option_records=[opt_rec],
            futures_record=fut_rec,
        )
    assert paths["option_chain_path"] is not None and Path(paths["option_chain_path"]).exists()
    assert paths["futures_path"] is not None and Path(paths["futures_path"]).exists()

    opt_df = store.read_dataset("option_chain_1m")
    fut_df = store.read_dataset("futures_1m")
    assert len(opt_df) == 1 and "known_at" in opt_df.columns
    assert len(fut_df) == 1 and "known_at" in fut_df.columns and int(fut_df.iloc[0]["open_interest"]) == 1250000

    stats = OptionChainRecorder.get_recorded_session_stats(store)
    assert stats["recorded_sessions"] == 1
    assert stats["first_recorded_date"] == "2026-12-16"
    assert stats["last_recorded_date"] == "2026-12-16"
    assert stats["intraday_fno_features_trainable"] is False
    assert stats["intraday_feature_set"] == "price_only"


def test_recorded_session_stats_enforces_250_session_gate(tmp_path: Path) -> None:
    store = ParquetArchiveStore(tmp_path / "parquet_250")
    base = date(2025, 1, 1)
    for i in range(249):
        d = base + timedelta(days=i)
        p = store.base_dir / "option_chain_1m" / f"date={d.isoformat()}"
        p.mkdir(parents=True, exist_ok=True)
        (p / "data.parquet").write_bytes(b"")

    stats_249 = OptionChainRecorder.get_recorded_session_stats(store)
    assert stats_249["recorded_sessions"] == 249
    assert stats_249["intraday_fno_features_trainable"] is False
    assert stats_249["intraday_feature_set"] == "price_only"

    p250 = store.base_dir / "option_chain_1m" / f"date={(base + timedelta(days=249)).isoformat()}"
    p250.mkdir(parents=True, exist_ok=True)
    (p250 / "data.parquet").write_bytes(b"")

    stats_250 = OptionChainRecorder.get_recorded_session_stats(store)
    assert stats_250["recorded_sessions"] == 250
    assert stats_250["intraday_fno_features_trainable"] is True
    assert stats_250["intraday_feature_set"] == "price_plus_intraday_fno"


def test_ingest_futures_candles_credential_gate(tmp_path: Path) -> None:
    rules = DatedRuleResolver(RULES_DIR)
    calendar = NSEExpiryCalendar(rules)
    mock_adapter = MagicMock()
    as_of = datetime(2026, 12, 16, 10, 0, tzinfo=IST)
    expiry = date(2026, 12, 29)
    mock_fut = MagicMock()
    mock_fut.model_dump.return_value = {
        "event_time": as_of,
        "known_at": as_of + timedelta(seconds=1),
        "trading_symbol": "NIFTY26DECFUT",
        "expiry_date": expiry.isoformat(),
        "ltp": 24900.0,
        "open_interest": 999000,
        "source": "mock_broker_http",
    }
    mock_adapter.fetch_futures_quote.return_value = mock_fut

    engine = create_db_engine(f"sqlite:///{(tmp_path / 'fut.db').as_posix()}")
    init_db(engine)
    store = ParquetArchiveStore(tmp_path / "parquet_fut")

    with session_scope(engine) as session:
        recorder = OptionChainRecorder(adapter=mock_adapter, rules=rules, calendar=calendar, session=session)
        skipped = recorder.ingest_futures_candles_if_configured(
            expiry_date=expiry,
            as_of=as_of,
            parquet_store=store,
            credentials_configured=False,
        )
        assert skipped == {"status": "SKIPPED_NO_CREDENTIALS", "rows_written": 0}
        mock_adapter.fetch_futures_quote.assert_not_called()

        ingested = recorder.ingest_futures_candles_if_configured(
            expiry_date=expiry,
            as_of=as_of,
            parquet_store=store,
            credentials_configured=True,
        )
        assert ingested["status"] == "INGESTED"
        assert ingested["rows_written"] == 1
        assert ingested["futures_path"] is not None
        mock_adapter.fetch_futures_quote.assert_called_once()


def test_data_health_endpoint_exposes_recorded_session_fields(tmp_path: Path) -> None:
    settings = AppSettings(
        data_provider="replay",
        replay_data_dir=REPLAY_DIR,
        parquet_data_dir=tmp_path / "empty_parquet",
        database_url=f"sqlite:///{(tmp_path / 'api_p4.db').as_posix()}",
    )
    app = create_app(settings)
    with TestClient(app) as client:
        resp = client.get("/api/system/data-health")
    assert resp.status_code == 200
    body = resp.json()
    for key in (
        "recorded_sessions",
        "first_recorded_date",
        "last_recorded_date",
        "intraday_fno_features_trainable",
        "intraday_feature_set",
    ):
        assert key in body
    assert body["recorded_sessions"] == 0
    assert body["intraday_fno_features_trainable"] is False
    assert body["intraday_feature_set"] == "price_only"


def test_vercel_ts_never_falsely_reports_ml_service_connected_or_fakes_training() -> None:
    vercel_src = (REPO_ROOT / "apps" / "web" / "src" / "lib" / "fno-vercel-engine.ts").read_text(encoding="utf-8")
    quant_src = (REPO_ROOT / "apps" / "web" / "src" / "lib" / "fno-quant-models.ts").read_text(encoding="utf-8")

    assert "ml_service_connected: true" not in vercel_src
    assert "mlServiceConnected: true" not in vercel_src
    assert "ml_service_connected: true" not in quant_src
    assert "mlServiceConnected: true" not in quant_src
    assert "status: 503" in vercel_src
    assert "status: 'UNAVAILABLE'" in vercel_src
    assert "code: 'NOT_CONFIGURED'" in vercel_src
    assert "EVALUATED_ON_LIVE_INTRADAY_FEED" not in vercel_src
    assert "getShortTermBundleProvenance" in vercel_src
