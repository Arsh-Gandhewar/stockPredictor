"""Phase 20 TDD tests (F6): persistent append-only prefix checkpoints, batch-jump safety,
eligibility persistence, rolling-window revocation, idempotency, triggers & artifact isolation."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
import sqlite3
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


def _ident(checksum: str = "a" * 64) -> ModelIdentity:
    return ModelIdentity(
        horizon="15m",
        model_version="15m-v2",
        artifact_checksum=checksum,
        feature_schema_version="short-term-v1",
        data_manifest_hash="d" * 64,
        evaluation_protocol_version="1.2.1",
        data_provenance="LIVE",
    )


def _append_resolved(
    store: PredictionLogStore,
    ident: ModelIdentity,
    start_dt: datetime,
    count: int,
    *,
    good: bool = True,
    seed: int = 20,
) -> datetime:
    rng = np.random.default_rng(seed)
    cal = NSEExpiryCalendar(DatedRuleResolver(RULES_DIR))
    d = start_dt.date()
    ts: list[datetime] = []
    while len(ts) < count:
        if cal.is_trading_day(d):
            for s in range(19):
                ev = datetime(d.year, d.month, d.day, 9, 30, tzinfo=IST) + timedelta(minutes=15 * s)
                if ev >= start_dt and len(ts) < count:
                    ts.append(ev)
        d += timedelta(days=1)

    for ev in ts:
        y = int(rng.choice([-1, 0, 1], p=[0.33, 0.34, 0.33]))
        if good:
            p = (0.05, 0.10, 0.85) if y == 1 else ((0.85, 0.10, 0.05) if y == -1 else (0.10, 0.80, 0.10))
        else:
            # Deliberately wrong forecasts to trigger rolling degradation revocation
            p = (0.85, 0.10, 0.05) if y == 1 else ((0.05, 0.10, 0.85) if y == -1 else (0.45, 0.10, 0.45))
        t_end = ev + timedelta(minutes=15)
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
                prob_down=p[0],
                prob_sideways=p[1],
                prob_up=p[2],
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
                resolves_at=t_end,
            )
        )
        with store._connect() as conn:
            store._insert_outcome(
                conn,
                prediction_id=pid,
                status="RESOLVED",
                realized_return=y * 0.0015,
                y_dir=y,
                reference_price_used=25000.0,
                target_event_time=t_end,
                target_known_at=t_end,
                target_close_price=25000.0 * (1.0 + y * 0.0015),
                now_utc=t_end.isoformat(),
            )
    return ts[-1] + timedelta(minutes=15)


def test_batch_jump_evaluates_prefix_250_persists_and_is_idempotent(tmp_path: Path) -> None:
    store = PredictionLogStore(tmp_path / "cp.db")
    ident = _ident("a" * 64)
    # Seed 249 first -> still EVALUATING
    t_249 = _append_resolved(store, ident, datetime(2026, 10, 1, 9, 30, tzinfo=IST), 249, good=True)
    r249 = store.compute_live_oos(ident, as_of=t_249 + timedelta(minutes=30), n_candidates_tried=24, n_boot_override=1000)
    assert r249["status"] == "EVALUATING"
    assert r249["live_oos_eligible"] is False

    # Batch jump directly from 249 -> 260 (skipping exact count 250!)
    t_260 = _append_resolved(store, ident, t_249, 11, good=True, seed=21)
    r260 = store.compute_live_oos(ident, as_of=t_260 + timedelta(minutes=30), n_candidates_tried=24, n_boot_override=1000)
    assert r260["status"] == "ELIGIBLE"
    assert r260["live_oos_eligible"] is True
    assert r260["latest_evaluated_checkpoint"] == 250
    assert r260["checkpoint_n_prefix"] == 250

    with store._connect() as conn:
        cp_rows = conn.execute("SELECT * FROM live_oos_checkpoint_results").fetchall()
        assert len(cp_rows) == 1
        assert int(cp_rows[0]["checkpoint_n"]) == 250
        eval_ts = str(cp_rows[0]["evaluated_at_utc"])

        # Append-only triggers MUST abort UPDATE and DELETE
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("UPDATE live_oos_checkpoint_results SET passed = 0")
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("DELETE FROM live_oos_checkpoint_results")

    # Idempotent re-evaluation at 260 -> exact same stored checkpoint row & timestamp
    r260_again = store.compute_live_oos(ident, as_of=t_260 + timedelta(minutes=30), n_candidates_tried=24, n_boot_override=1000)
    assert r260_again["live_oos_eligible"] is True
    with store._connect() as conn:
        cp_rows2 = conn.execute("SELECT * FROM live_oos_checkpoint_results").fetchall()
        assert len(cp_rows2) == 1
        assert str(cp_rows2[0]["evaluated_at_utc"]) == eval_ts

    # Segmentation by artifact_checksum: Model B inherits ZERO eligibility from Model A
    ident_b = _ident("b" * 64)
    rb = store.compute_live_oos(ident_b, as_of=t_260 + timedelta(minutes=30), n_candidates_tried=24, n_boot_override=1000)
    assert rb["live_oos_eligible"] is False
    assert rb["n_live"] == 0


def test_rolling_degradation_revokes_and_persists_append_only(tmp_path: Path) -> None:
    store = PredictionLogStore(tmp_path / "rev.db")
    ident = _ident("c" * 64)
    t_255 = _append_resolved(store, ident, datetime(2026, 10, 1, 9, 30, tzinfo=IST), 255, good=True)
    r_ok = store.compute_live_oos(ident, as_of=t_255 + timedelta(minutes=30), n_candidates_tried=24, n_boot_override=1000)
    assert r_ok["status"] == "ELIGIBLE"
    assert r_ok["live_oos_eligible"] is True

    # Shift forward with a bad rolling window (only bad rows inside last 90 days)
    t_bad = _append_resolved(store, ident, t_255 + timedelta(days=120), 60, good=False, seed=99)
    r_rev = store.compute_live_oos(ident, as_of=t_bad + timedelta(minutes=30), n_candidates_tried=24, n_boot_override=1000)
    assert r_rev["status"] == "REVOKED"
    assert r_rev["live_oos_eligible"] is False

    with store._connect() as conn:
        rev_rows = conn.execute("SELECT * FROM live_oos_revocations").fetchall()
        assert len(rev_rows) >= 1
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("UPDATE live_oos_revocations SET rolling_bss = 0.5")
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("DELETE FROM live_oos_revocations")


def test_checkpoint_prefix_integrity_rejects_modified_history(tmp_path: Path) -> None:
    store = PredictionLogStore(tmp_path / "tamper.db")
    ident = _ident("e" * 64)
    t_260 = _append_resolved(store, ident, datetime(2026, 10, 1, 9, 30, tzinfo=IST), 260, good=True)
    r1 = store.compute_live_oos(ident, as_of=t_260 + timedelta(minutes=30), n_candidates_tried=24, n_boot_override=1000)
    assert r1["live_oos_eligible"] is True

    # Insert an earlier backdated observation inside the first-250 ordering -> prefix hash changes!
    _append_resolved(store, ident, datetime(2026, 9, 28, 9, 30, tzinfo=IST), 1, good=True, seed=77)
    r2 = store.compute_live_oos(ident, as_of=t_260 + timedelta(minutes=30), n_candidates_tried=24, n_boot_override=1000)
    assert r2["status"] == "INVALID_DATA"
    assert r2["live_oos_eligible"] is False
