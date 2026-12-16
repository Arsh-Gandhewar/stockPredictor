"""Tests for Phase 1 1-minute option chain recorder, TimescaleDB DDL, survivorship, and quality reports."""

from datetime import date, datetime
from pathlib import Path
from fastapi.testclient import TestClient
from sqlalchemy import select

from nifty_fno.adapters.replay_adapter import ReplayAdapter
from nifty_fno.api.main import create_app
from nifty_fno.calendar_rules import NSEExpiryCalendar
from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.db.schema import ContractMasterRow
from nifty_fno.db.session import create_db_engine, init_db, session_scope
from nifty_fno.models.market_records import OptionChainMinuteRecord
from nifty_fno.models.time_contracts import IST
from nifty_fno.recorder.chain_recorder import OptionChainRecorder
from nifty_fno.recorder.quality_report import format_quality_report_text, generate_data_quality_report
from nifty_fno.settings import AppSettings


SERVICE_ROOT = Path(__file__).resolve().parents[1]
RULES_DIR = SERVICE_ROOT / "config" / "rules"
REPLAY_DIR = Path(__file__).resolve().parent / "fixtures" / "synthetic_replay"


def test_1m_recorder_detects_gaps_duplicates_stale_and_retains_expired_contracts(tmp_path: Path) -> None:
    rules = DatedRuleResolver(RULES_DIR)
    calendar = NSEExpiryCalendar(rules)
    adapter = ReplayAdapter(REPLAY_DIR, rules)
    engine = create_db_engine(f"sqlite:///{(tmp_path / 'recorder.db').as_posix()}")
    init_db(engine)

    with session_scope(engine) as session:
        recorder = OptionChainRecorder(
            adapter=adapter,
            rules=rules,
            calendar=calendar,
            session=session,
            stale_threshold_sec=120,
        )
        # Replay fixture has 09:15, 09:16, 09:18 (intentional 1-minute gap at 09:17).
        summaries = recorder.record_replay_sequence(date(2026, 12, 29))
        assert len(summaries) == 3

        # Re-ingest duplicate + stale rows explicitly to verify duplicate/staleness detection.
        dup_and_stale = [
            OptionChainMinuteRecord(
                event_time=datetime(2026, 12, 16, 9, 15, tzinfo=IST),
                known_at=datetime(2026, 12, 16, 9, 15, 3, tzinfo=IST),
                expiry_date=date(2026, 12, 29),
                strike=24850.0,
                option_type="CE",
                ltp=142.5,
                spot_price=24810.0,
                lot_size=65,
                source="synthetic_test_fixture",
            ),
            OptionChainMinuteRecord(
                event_time=datetime(2026, 12, 16, 9, 19, tzinfo=IST),
                known_at=datetime(2026, 12, 16, 9, 23, 0, tzinfo=IST),  # 240s > 120s stale
                expiry_date=date(2026, 12, 29),
                strike=24850.0,
                option_type="PE",
                ltp=120.0,
                spot_price=24825.0,
                lot_size=65,
                source="synthetic_test_fixture",
            ),
        ]
        batch = recorder.ingest_option_records(dup_and_stale)
        assert batch.duplicate_option_rows == 1
        assert batch.stale_option_rows == 1
        assert batch.inserted_option_rows == 1

        # Verify expired contract archival never deletes contract_master metadata (zero survivorship bias).
        archived = recorder.mark_expired_contracts(datetime(2026, 12, 29, 15, 35, tzinfo=IST))
        assert archived >= 2
        contracts = session.scalars(select(ContractMasterRow)).all()
        assert len(contracts) >= 3
        assert all(c.is_expired and c.expired_at is not None for c in contracts)

        report = generate_data_quality_report(
            session=session,
            calendar=calendar,
            start_ist=datetime(2026, 12, 16, 9, 15, tzinfo=IST),
            end_ist=datetime(2026, 12, 16, 9, 20, tzinfo=IST),
            contract_kind="non_expiring_fno",
        )
        # Expected minutes in [09:15..09:20] inclusive of minute buckets = 6 (15,16,17,18,19,20)
        # Observed minutes = 4 (15,16,18,19) -> Missing = 2 gaps (09:17 and 09:20)
        assert report.expected_minutes == 6
        assert report.observed_minutes == 4
        assert report.missing_minutes_count == 2
        assert len(report.gaps) == 2
        assert report.duplicate_rows_detected == 1
        assert len(report.duplicates) == 1
        assert report.duplicates[0].strike == 24850.0
        assert report.duplicates[0].option_type == "CE"
        assert report.stale_rows_count == 1
        assert report.lookahead_violations_count == 0
        text = format_quality_report_text(report)
        assert "Missing Minutes:      2 across 2 gap window(s)" in text
        assert "Duplicates Detected:  1" in text


def test_timescaledb_ddl_contains_all_hypertables() -> None:
    ddl_path = SERVICE_ROOT / "src" / "nifty_fno" / "db" / "timescaledb.sql"
    ddl = ddl_path.read_text(encoding="utf-8")
    assert "CREATE EXTENSION IF NOT EXISTS timescaledb" in ddl
    for table in (
        "market_ticks",
        "ohlc_candles",
        "option_chain_snapshots",
        "futures_data",
        "market_features",
        "model_predictions",
        "generated_signals",
        "fo_bhavcopy",
        "cash_bhavcopy",
        "global_cues",
    ):
        assert f"'{table}'" in ddl
        assert "create_hypertable(" in ddl


def test_fastapi_quality_report_and_rules_endpoints(tmp_path: Path) -> None:
    db_file = tmp_path / "api_test.db"
    settings = AppSettings(
        rules_dir=RULES_DIR,
        replay_data_dir=REPLAY_DIR,
        database_url=f"sqlite:///{db_file.as_posix()}",
    )
    app = create_app(settings)
    client = TestClient(app)

    health_res = client.get("/health")
    assert health_res.status_code == 200
    assert health_res.json()["status"] == "ok"

    rules_res = client.get("/api/v1/rules/2026-12-16")
    assert rules_res.status_code == 200
    payload = rules_res.json()
    assert payload["lot_size"] == 65
    assert payload["charges_rule"]["futures_stt_sell_rate"] == 0.0005

    qr_res = client.get(
        "/api/v1/data/quality-report",
        params={
            "start": "2026-12-16T09:15:00+05:30",
            "end": "2026-12-16T09:20:00+05:30",
        },
    )
    assert qr_res.status_code == 200
    qr = qr_res.json()
    assert "gaps" in qr and "duplicates" in qr


def test_cli_record_replay_and_nse_client_mocked(tmp_path: Path, monkeypatch) -> None:
    import httpx
    import pandas as pd
    from nifty_fno.cli import main as cli_main
    from nifty_fno.loaders.global_cues import fetch_yfinance_cues
    from nifty_fno.loaders.nse_bhavcopy import NseArchiveClient

    db_file = tmp_path / "cli_replay.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("RULES_DIR", str(RULES_DIR))
    monkeypatch.setenv("REPLAY_DATA_DIR", str(REPLAY_DIR))

    # First run ingests clean replay minutes (09:15, 09:16, 09:18)
    rc1 = cli_main(
        [
            "record-replay",
            "--expiry",
            "2026-12-29",
            "--start",
            "2026-12-16T09:15:00+05:30",
            "--end",
            "2026-12-16T09:19:00+05:30",
        ]
    )
    assert rc1 == 0

    # Second run against same DB detects duplicates cleanly without inserting duplicate rows
    rc2 = cli_main(
        [
            "record-replay",
            "--expiry",
            "2026-12-29",
            "--start",
            "2026-12-16T09:15:00+05:30",
            "--end",
            "2026-12-16T09:19:00+05:30",
        ]
    )
    assert rc2 == 0

    # Verify NSE Archive client URL generation & mocked download + JSON endpoints
    def nse_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/":
            return httpx.Response(200, text="ok")
        if req.url.path == "/api/fiidiiTradeReact":
            return httpx.Response(
                200,
                json=[{"category": "FII/FPI", "date": "15-Dec-2026", "buyValue": "1000", "sellValue": "1200", "netValue": "-200"}],
            )
        if req.url.path == "/api/allIndices":
            return httpx.Response(
                200,
                json={
                    "timestamp": "16-Dec-2026 09:30:00",
                    "data": [{"index": "INDIA VIX", "last": 13.5, "open": 13.4, "high": 13.7, "low": 13.2, "previousClose": 13.38}],
                },
            )
        if req.url.path == "/api/corporate-board-meetings":
            return httpx.Response(
                200,
                json=[{"symbol": "TCS", "purpose": "Financial Results", "meetingDate": "12-Jan-2027", "broadcastDate": "16-Dec-2026 08:20:00"}],
            )
        if req.url.path.endswith("ind_nifty50list.csv"):
            return httpx.Response(200, text="Company Name,Industry,Symbol,Series,ISIN Code\nTCS,IT,TCS,EQ,INE467B01029\n")
        return httpx.Response(200, content=b"mock-zip-bytes")

    nse_client = NseArchiveClient(client=httpx.Client(transport=httpx.MockTransport(nse_handler)))
    cm_url = nse_client.build_cm_bhavcopy_url(date(2026, 12, 15))
    fo_url = nse_client.build_fo_bhavcopy_url(date(2026, 12, 15))
    oi_url = nse_client.build_participant_oi_url(date(2026, 12, 15))
    assert "20261215" in cm_url and "20261215" in fo_url and "15122026" in oi_url
    assert nse_client.download_bytes(cm_url) == b"mock-zip-bytes"

    from nifty_fno.loaders.vix_and_constituents import parse_all_indices_vix
    from nifty_fno.loaders.nse_flows_and_oi import parse_fii_dii_records
    from nifty_fno.loaders.events_loader import parse_nse_corporate_results_json

    rules_inst = DatedRuleResolver(RULES_DIR)
    assert parse_fii_dii_records(nse_client.fetch_fii_dii_json(), rules_inst)[0].net_value_cr == -200.0
    vix_live = parse_all_indices_vix(nse_client.fetch_all_indices_json(), known_at=datetime(2026, 12, 16, 9, 30, 5, tzinfo=IST))
    assert vix_live is not None and vix_live.close == 13.5
    corp_meetings = parse_nse_corporate_results_json(nse_client.fetch_corporate_board_meetings_json())
    assert len(corp_meetings) == 1 and corp_meetings[0].category == "MAJOR_RESULTS"
    assert "TCS" in nse_client.fetch_nifty50_constituents_csv()

    # Verify OptionChainRecorder session window split (15:30 expiring vs 15:45 non-expiring post Dec 7, 2026) & bounded live loop
    cal_inst = NSEExpiryCalendar(rules_inst)
    assert not OptionChainRecorder(
        adapter=ReplayAdapter(REPLAY_DIR, rules_inst),
        rules=rules_inst,
        calendar=cal_inst,
        session=None,  # type: ignore[arg-type]
    ).is_within_recording_window(datetime(2026, 12, 15, 15, 35, tzinfo=IST), date(2026, 12, 15))
    assert OptionChainRecorder(
        adapter=ReplayAdapter(REPLAY_DIR, rules_inst),
        rules=rules_inst,
        calendar=cal_inst,
        session=None,  # type: ignore[arg-type]
    ).is_within_recording_window(datetime(2026, 12, 15, 15, 35, tzinfo=IST), date(2026, 12, 29))

    with session_scope(create_db_engine(f"sqlite:///{(tmp_path / 'live_loop.db').as_posix()}")) as live_sess:
        init_db(live_sess.get_bind())
        live_rec = OptionChainRecorder(
            adapter=ReplayAdapter(REPLAY_DIR, rules_inst),
            rules=rules_inst,
            calendar=cal_inst,
            session=live_sess,
        )
        loop_res = live_rec.run_live_loop(
            date(2026, 12, 29),
            max_polls=2,
            poll_interval_sec=0.0,
            sleep_fn=lambda _: None,
            clock_fn=lambda: datetime(2026, 12, 16, 9, 16, 10, tzinfo=IST),
        )
        assert len(loop_res) == 2
        assert loop_res[0].inserted_option_rows == 2
        assert loop_res[1].duplicate_option_rows == 2

    # Verify mocked yfinance global cue loader respects 08:45 IST cutoff
    class FakeTicker:
        def __init__(self, sym: str) -> None:
            self.sym = sym

        def history(self, period: str, interval: str) -> pd.DataFrame:
            if interval == "1d":
                return pd.DataFrame(
                    {"Open": [6000.0], "High": [6050.0], "Low": [5990.0], "Close": [6040.0]},
                    index=[pd.Timestamp("2026-12-15")],
                )
            return pd.DataFrame(
                {"Open": [84.8, 84.9], "High": [84.9, 85.0], "Low": [84.7, 84.8], "Close": [84.85, 84.95]},
                index=[
                    pd.Timestamp("2026-12-16 07:00:00+05:30"),
                    pd.Timestamp("2026-12-16 09:00:00+05:30"),
                ],
            )

    class FakeYf:
        def Ticker(self, sym: str) -> FakeTicker:
            return FakeTicker(sym)

    cues = fetch_yfinance_cues(datetime(2026, 12, 16, 8, 45, tzinfo=IST), yf_module=FakeYf())
    assert len(cues) == 4  # ^GSPC, ^IXIC, BZ=F (07:00-08:00), USDINR=X (07:00-08:00)
    assert all(c.known_at <= datetime(2026, 12, 16, 8, 45, tzinfo=IST) for c in cues)

