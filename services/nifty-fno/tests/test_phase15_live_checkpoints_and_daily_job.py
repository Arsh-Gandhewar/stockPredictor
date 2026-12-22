"""Phase 15 tests (S5): sequential checkpoints {250, 500, 1000}, registry alpha, no cross-artifact pooling & idempotent daily-job."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
import numpy as np
import pytest

from nifty_fno.calendar_rules import NSEExpiryCalendar
from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.models.time_contracts import IST
from nifty_fno.storage.prediction_log import (
    ModelIdentity,
    PredictionLogRecord,
    PredictionLogStore,
    make_prediction_id,
)

RULES_DIR = Path(__file__).resolve().parents[1] / "config" / "rules"


def _seed_live(store: PredictionLogStore, ident: ModelIdentity, n: int, start_dt: datetime) -> datetime:
    rng = np.random.default_rng(15)
    cal = NSEExpiryCalendar(DatedRuleResolver(RULES_DIR))
    d = start_dt.date()
    ts: list[datetime] = []
    while len(ts) < n:
        if cal.is_trading_day(d):
            for s in range(19):
                if len(ts) < n:
                    ts.append(datetime(d.year, d.month, d.day, 9, 30, tzinfo=IST) + timedelta(minutes=15 * s))
        d += timedelta(days=1)
    for ev in ts:
        y = int(rng.choice([-1, 0, 1], p=[0.33, 0.34, 0.33]))
        p = (0.05, 0.10, 0.85) if y == 1 else ((0.85, 0.10, 0.05) if y == -1 else (0.10, 0.80, 0.10))
        t_end = ev + timedelta(minutes=15)
        pid = make_prediction_id(horizon=ident.horizon, decision_time=ev, model_identity=ident)
        store.log_prediction(
            PredictionLogRecord(
                prediction_id=pid, horizon=ident.horizon, decision_time=ev, reference_event_time=ev, reference_known_at=ev,
                model_version=ident.model_version, artifact_checksum=ident.artifact_checksum,
                feature_schema_version=ident.feature_schema_version, feature_hash="f" * 16,
                prob_down=p[0], prob_sideways=p[1], prob_up=p[2], spot=25000.0, flat_threshold_return=0.0005,
                train_clim_down=0.33, train_clim_sideways=0.34, train_clim_up=0.33,
                evaluation_protocol_version=ident.evaluation_protocol_version,
                data_manifest_hash=ident.data_manifest_hash, data_provenance="LIVE",
                provider="test_live", source_observation_time=ev, data_quality_status="OK",
                skill_verdict="NO_SKILL", holding_interval="15 minutes", resolves_at=t_end,
            )
        )
        end_px = 25000.0 * (1.0 + y * 0.0015)
        with store._connect() as conn:
            store._insert_outcome(
                conn, prediction_id=pid, status="RESOLVED", realized_return=y * 0.0015, y_dir=y,
                reference_price_used=25000.0, target_event_time=t_end, target_known_at=t_end,
                target_close_price=end_px, now_utc=datetime.now(tz=IST).isoformat(),
            )
    return ts[-1] + timedelta(minutes=15)


def test_sequential_checkpoints_and_provisional_status(tmp_path: Path) -> None:
    store = PredictionLogStore(tmp_path / "seq.db")
    ident = ModelIdentity(
        horizon="15m",
        model_version="15m-seq-v1",
        artifact_checksum="1" * 64,
        feature_schema_version="short-term-v1",
        data_manifest_hash="d" * 64,
        evaluation_protocol_version="1.2.0",
        data_provenance="LIVE",
    )
    t_250 = _seed_live(store, ident, 250, datetime(2026, 10, 1, 9, 30, tzinfo=IST))
    r250 = store.compute_live_oos(
        ident,
        as_of=t_250 + timedelta(minutes=30),
        n_candidates_tried=24,
        n_boot_override=2000,
    )
    assert r250["checkpoint_hit"] is True
    assert r250["provisional"] is False
    assert r250["alpha_sequential"] == pytest.approx((0.05 / 24) / 3.0, abs=1e-6)
    assert r250["status"] == "ELIGIBLE"
    assert r250["live_oos_eligible"] is True

    # Updated in Phase 20 (F6): jumping straight to 260 evaluates prefix checkpoint 250 append-only
    # and persists ELIGIBLE (no longer reverts to PROVISIONAL at 251..499 unless revoked).
    store2 = PredictionLogStore(tmp_path / "seq260.db")
    t_260 = _seed_live(store2, ident, 260, datetime(2026, 10, 1, 9, 30, tzinfo=IST))
    r260 = store2.compute_live_oos(
        ident,
        as_of=t_260 + timedelta(minutes=30),
        n_candidates_tried=24,
        n_boot_override=2000,
    )
    assert r260["n_live"] == 260
    assert r260["latest_evaluated_checkpoint"] == 250
    assert r260["checkpoint_n_prefix"] == 250
    assert r260["next_checkpoint"] == 500
    assert r260["status"] == "ELIGIBLE"
    assert r260["live_oos_eligible"] is True


def test_daily_job_idempotent_with_mocked_http(tmp_path: Path) -> None:
    from nifty_fno.ops.daily_job import run_daily_job
    from nifty_fno.settings import AppSettings

    target_d = date(2026, 12, 18)
    csv_po = (
        "Participant Wise Open Interest (no. of contracts) in Equity Derivatives as on Dec 18, 2026\n"
        "Client Type,Future Index Long,Future Index Short,Future Stock Long,Future Stock Short,"
        "Option Index Call Long,Option Index Put Long,Option Index Call Short,Option Index Put Short,"
        "Option Stock Call Long,Option Stock Put Long,Option Stock Call Short,Option Stock Short,"
        "Total Long Contracts,Total Short Contracts\n"
        "FII,100,200,50,60,10,20,30,40,1,2,3,4,183,337\n"
        "DII,50,40,10,10,5,5,5,5,1,1,1,1,72,62\n"
        "Client,10,10,10,10,1,1,1,1,1,1,1,1,24,24\n"
        "Pro,5,5,5,5,1,1,1,1,1,1,1,1,14,14\n"
    ).encode("utf-8")
    csv_fo = (
        "TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,XpryDt,FininstrmActlXpryDt,"
        "StrkPric,OptnTp,FinInstrmNm,OpnPric,HghPric,LwPric,ClsPric,LastPric,PrvsClsgPric,UndrlygPric,"
        "SttlmPric,OpnIntrst,ChngInOpnIntrst,TtlTradgVol,TtlTrfVal,TtlNbOfTxsExctd,SsnId,NewBrdLotQty\n"
        "2026-12-18,2026-12-18,FO,NSE,IDF,1,,NIFTY,,2026-12-29,,0,,NIFTYFUT,25000,25100,24950,25050,25050,24980,25000,25050,10000,500,1000,1000000,500,F1,65\n"
    ).encode("utf-8")

    calls: list[str] = []

    class _FakeResp:
        def __init__(self, content: bytes, status_code: int = 200) -> None:
            self.status_code = status_code
            self.content = content
            self.headers = {"Last-Modified": "Fri, 18 Dec 2026 14:00:00 GMT", "ETag": '"abc123"'}

    class _FakeHttp:
        def get(self, url: str) -> _FakeResp:
            calls.append(url)
            if "participant_oi" in url:
                return _FakeResp(csv_po)
            return _FakeResp(csv_fo)

        def close(self) -> None:
            return None

    settings = AppSettings(
        data_provider="replay",
        demo_mode=False,
        database_url=f"sqlite:///{(tmp_path / 'db.sqlite').as_posix()}",
        parquet_data_dir=tmp_path / "parquet",
        model_artifacts_dir=tmp_path / "models",
        prediction_log_db_path=tmp_path / "pred_log.db",
    )
    res1 = run_daily_job(
        settings=settings,
        target_date=target_d,
        archive_base=tmp_path / "nse_archives",
        manifests_dir=tmp_path / "manifests",
        log_file=tmp_path / "logs" / "daily_job.log",
        http_client=_FakeHttp(),  # type: ignore[arg-type]
        skip_predictions=True,
    )
    assert res1["exit_code"] == 0
    assert len(calls) == 2
    assert (tmp_path / "nse_archives" / "raw" / "fo_bhavcopy" / "2026-12-18.csv").exists()
    assert (tmp_path / "manifests" / "nse_fo_bhavcopy_files.csv.gz").exists()
    assert (tmp_path / "logs" / "daily_job.log").exists()

    # Second run MUST be completely idempotent (0 extra HTTP calls!)
    res2 = run_daily_job(
        settings=settings,
        target_date=target_d,
        archive_base=tmp_path / "nse_archives",
        manifests_dir=tmp_path / "manifests",
        log_file=tmp_path / "logs" / "daily_job.log",
        http_client=_FakeHttp(),  # type: ignore[arg-type]
        skip_predictions=True,
    )
    assert res2["exit_code"] == 0
    assert len(calls) == 2
    assert res2["fetch"]["fo_bhavcopy"]["status"] == "SKIPPED_EXISTING"
