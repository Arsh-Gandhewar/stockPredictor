"""Phase 11.1 Critical Integration Tests A-J for Live OOS Evaluation & Prediction Logging.

All synthetic fixtures in this file are strictly unit/integration test inputs for verifying
integrity, isolation, resolution, statistical gating, and runtime wiring. They do NOT represent
real market data or demonstrated live predictive skill.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
import json
from pathlib import Path
import sqlite3
from typing import Any

import numpy as np
import pandas as pd
import pytest

from nifty_fno.calendar_rules import NSEExpiryCalendar
from nifty_fno.cli import main as cli_main
from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.ml.model_direction import DirectionPredictor
from nifty_fno.ml.model_premium import BarrierHitEstimate
from nifty_fno.ml.short_term_trainer import train_short_term_horizon
from nifty_fno.models.market_records import FuturesTickRecord, OptionChainMinuteRecord
from nifty_fno.models.time_contracts import IST
from nifty_fno.service import PlatformOrchestrator
from nifty_fno.settings import AppSettings
from nifty_fno.storage.prediction_log import (
    ModelIdentity,
    PredictionConflictError,
    PredictionLogRecord,
    PredictionLogStore,
    PredictionValidationError,
    SchemaMigrationError,
    canonical_target_end_time,
    make_prediction_id,
)


RULES_DIR = Path(__file__).resolve().parents[1] / "config" / "rules"


def _make_session_15m_bars(
    n_days: int = 20,
    start_day: date = date(2026, 11, 2),
    end_at: datetime | None = None,
    seed: int = 7,
) -> pd.DataFrame:
    """Generate clean 15m synthetic session bars strictly for test fixtures (09:15..15:15 IST)."""
    rng = np.random.default_rng(seed)
    rules = DatedRuleResolver(RULES_DIR)
    cal = NSEExpiryCalendar(rules)
    if end_at is not None:
        d_list: list[date] = []
        cd = end_at.date()
        while len(d_list) < n_days:
            if cal.is_trading_day(cd):
                d_list.append(cd)
            cd -= timedelta(days=1)
        trading_days = list(reversed(d_list))
    else:
        trading_days = []
        cd = start_day
        while len(trading_days) < n_days:
            if cal.is_trading_day(cd):
                trading_days.append(cd)
            cd += timedelta(days=1)

    rows: list[dict[str, Any]] = []
    px = 25000.0
    for d in trading_days:
        for step in range(25):  # 09:15 to 15:15 inclusive (25 bars)
            ev = datetime(d.year, d.month, d.day, 9, 15, tzinfo=IST) + timedelta(minutes=15 * step)
            if end_at is not None and ev > end_at:
                break
            chg = float(rng.normal(0.5, 22.0))
            op = px
            cl = max(1000.0, op + chg)
            hi = max(op, cl) + float(abs(rng.normal(5.0, 3.0)))
            lo = min(op, cl) - float(abs(rng.normal(5.0, 3.0)))
            px = cl
            rows.append(
                {
                    "event_time": ev,
                    "known_at": ev,
                    "open": round(op, 2),
                    "high": round(hi, 2),
                    "low": round(lo, 2),
                    "close": round(cl, 2),
                    "volume": 50000,
                }
            )
    return pd.DataFrame(rows)


def _identity(
    *,
    horizon: str = "15m",
    model_version: str = "15m-test-v1",
    artifact_checksum: str = "a" * 64,
    feature_schema_version: str = "short-term-v1",
    data_manifest_hash: str = "m" * 64,
    evaluation_protocol_version: str = "1.1.0",
    data_provenance: str = "LIVE",
) -> ModelIdentity:
    return ModelIdentity(
        horizon=horizon,
        model_version=model_version,
        artifact_checksum=artifact_checksum,
        feature_schema_version=feature_schema_version,
        data_manifest_hash=data_manifest_hash,
        evaluation_protocol_version=evaluation_protocol_version,
        data_provenance=data_provenance,
    )


def _seed_resolved_series(
    store: PredictionLogStore,
    identity: ModelIdentity,
    *,
    n: int,
    start_dt: datetime,
    cadence_minutes: int = 15,
    clim: tuple[float, float, float] = (0.33, 0.34, 0.33),
    skillful: bool = True,
    flat_thresh: float = 0.0005,
    seed: int = 11,
    spot_base: float = 25000.0,
) -> tuple[datetime, datetime]:
    """Insert `n` intraday resolved predictions cleanly using test-only bar series."""
    rng = np.random.default_rng(seed)
    bar_rows: list[dict[str, Any]] = []
    # Lay out cleanly within IST trading sessions (20 slots per day starting 09:30 -> 14:15)
    ts_list: list[datetime] = []
    outcome_map: list[tuple[str, datetime, int, float]] = []
    curr_d = start_dt.date()
    rules = DatedRuleResolver(RULES_DIR)
    cal = NSEExpiryCalendar(rules)
    per_day = max(1, (285 // max(1, cadence_minutes)))
    while len(ts_list) < n:
        if cal.is_trading_day(curr_d):
            for s in range(per_day):
                if len(ts_list) >= n:
                    break
                ev = datetime(curr_d.year, curr_d.month, curr_d.day, 9, 30, tzinfo=IST) + timedelta(minutes=cadence_minutes * s)
                ts_list.append(ev)
        curr_d += timedelta(days=1)

    for ev in ts_list:
        y = int(rng.choice([-1, 0, 1], p=list(clim)))
        if skillful:
            if y == 1:
                probs = (0.05, 0.10, 0.85)
            elif y == -1:
                probs = (0.85, 0.10, 0.05)
            else:
                probs = (0.10, 0.80, 0.10)
        else:
            # Intentionally worse than climatology
            if y == 1:
                probs = (0.75, 0.15, 0.10)
            elif y == -1:
                probs = (0.10, 0.15, 0.75)
            else:
                probs = (0.45, 0.10, 0.45)

        t_end = ev + timedelta(minutes=15)
        if y == 1:
            end_px = spot_base * (1.0 + flat_thresh * 3.0)
        elif y == -1:
            end_px = spot_base * (1.0 - flat_thresh * 3.0)
        else:
            end_px = spot_base

        pid = make_prediction_id(horizon=identity.horizon, decision_time=ev, model_identity=identity)
        rec = PredictionLogRecord(
            prediction_id=pid,
            horizon=identity.horizon,
            decision_time=ev,
            reference_event_time=ev,
            reference_known_at=ev,
            model_version=identity.model_version,
            artifact_checksum=identity.artifact_checksum,
            feature_schema_version=identity.feature_schema_version,
            feature_hash="f" * 16,
            prob_down=probs[0],
            prob_sideways=probs[1],
            prob_up=probs[2],
            spot=spot_base,
            flat_threshold_return=flat_thresh,
            train_clim_down=clim[0],
            train_clim_sideways=clim[1],
            train_clim_up=clim[2],
            evaluation_protocol_version=identity.evaluation_protocol_version,
            data_manifest_hash=identity.data_manifest_hash,
            data_provenance=identity.data_provenance,
            provider="test_fixture",
            source_observation_time=ev,
            data_quality_status="OK",
            skill_verdict="NO_SKILL",
            holding_interval="15 minutes",
            resolves_at=t_end,
        )
        store.log_prediction(rec)
        # Resolve directly via SQLite outcome insert ONLY when cadence < 15 creates overlapping 15m targets
        # (non-overlapping bars resolve cleanly via resolve_outcomes below).
        bar_rows.append(
            {
                "event_time": ev,
                "known_at": ev,
                "open": spot_base,
                "high": max(spot_base, end_px) + 5.0,
                "low": min(spot_base, end_px) - 5.0,
                "close": spot_base,
            }
        )
        if cadence_minutes >= 15:
            bar_rows.append(
                {
                    "event_time": t_end,
                    "known_at": t_end,
                    "open": end_px,
                    "high": end_px + 5.0,
                    "low": end_px - 5.0,
                    "close": end_px,
                }
            )
            outcome_map.append((pid, t_end, y, end_px))
        else:
            # For 1m cadence overlapping test, record exact resolved outcome directly (still validated by triggers/CHECKs)
            fwd_ret = (end_px / spot_base) - 1.0
            with store._connect() as conn:
                store._insert_outcome(
                    conn,
                    prediction_id=pid,
                    status="RESOLVED",
                    realized_return=fwd_ret,
                    y_dir=y,
                    reference_price_used=spot_base,
                    target_event_time=t_end,
                    target_known_at=t_end,
                    target_close_price=end_px,
                    now_utc=datetime.now(tz=IST).isoformat(),
                )

    last_end = ts_list[-1] + timedelta(minutes=15)
    if cadence_minutes >= 15:
        df = pd.DataFrame(bar_rows).drop_duplicates(subset=["event_time"]).sort_values("event_time").reset_index(drop=True)
        # Note: if two adjacent 15m preds share a boundary bar with different closes, resolve each cleanly with exact target
        if cadence_minutes > 15:
            res = store.resolve_outcomes({"15m": df}, as_of=last_end + timedelta(minutes=15))
            assert res["resolved"] == n
        else:
            # Cadence == 15m: t_end of pred[i] shares timestamp with ev of pred[i+1], so resolve each explicitly
            for pid, t_end, y, end_px in outcome_map:
                fwd_ret = (end_px / spot_base) - 1.0
                with store._connect() as conn:
                    store._insert_outcome(
                        conn,
                        prediction_id=pid,
                        status="RESOLVED",
                        realized_return=fwd_ret,
                        y_dir=y,
                        reference_price_used=spot_base,
                        target_event_time=t_end,
                        target_known_at=t_end,
                        target_close_price=end_px,
                        now_utc=datetime.now(tz=IST).isoformat(),
                    )
    return ts_list[0], last_end


def _write_trained_bundle(tmp_path: Path, bars_15m: pd.DataFrame, *, manifest_hash: str = "d" * 64) -> dict[str, Any]:
    art = train_short_term_horizon(
        bars_15m,
        horizon="15m",
        n_candidates_tried=1,
        data_manifest_hash=manifest_hash,
    )
    bundle = {
        "schema_version": "short-term-v1",
        "feature_schema_hash": art["feature_schema_hash"],
        "generated_at_ist": art["trained_at_ist"],
        "horizons": {"15m": art},
    }
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    (models_dir / "short_term_bundle.json").write_text(json.dumps(bundle), encoding="utf-8")
    bars_15m.to_csv(models_dir / "nsei_15m_train_archive.csv", index=False)
    return art


def _base_settings(tmp_path: Path, *, db_path: Path | None = None, data_provider: str = "replay") -> AppSettings:
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    return AppSettings(
        data_provider=data_provider,  # type: ignore[arg-type]
        demo_mode=False,
        database_url=f"sqlite:///{(tmp_path / 'nifty.db').as_posix()}",
        parquet_data_dir=tmp_path / "parquet",
        model_artifacts_dir=models_dir,
        prediction_log_db_path=db_path or (tmp_path / "pred_log.db"),
    )


# ── Test A: Actual service exports full metadata & logs valid record ─────────
def test_a_service_exports_complete_metadata_and_logs_valid_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bars_15m = _make_session_15m_bars(
        n_days=22,
        end_at=datetime(2026, 12, 16, 9, 15, tzinfo=IST),
        seed=21,
    )
    art = _write_trained_bundle(tmp_path, bars_15m, manifest_hash="e" * 64)
    assert "train_class_frequencies" in art
    assert abs(sum(art["train_class_frequencies"].values()) - 1.0) <= 1e-4
    assert art["feature_schema_version"] == "short-term-v1"

    db_path = tmp_path / "canonical_log.db"
    settings = _base_settings(tmp_path, db_path=db_path, data_provider="replay")
    orch = PlatformOrchestrator(settings)
    preds, sigs = orch.get_predictions_and_signals()
    p15 = next(p for p in preds if p["horizon"] == "15m")
    assert p15["available"] is True
    assert p15["metadata_complete"] is True, f"Missing: {p15['missing_metadata_fields']}"
    assert p15["artifact_checksum"] == art["artifact_checksum"]
    assert p15["feature_schema_version"] == "short-term-v1"
    assert p15["data_manifest_hash"] == "e" * 64
    assert p15["evaluation_protocol_version"] == art["evaluation_protocol_version"]
    assert p15["train_class_frequencies"] == art["train_class_frequencies"]
    assert p15["flat_threshold_return"] == art["flat_threshold_return"]
    assert p15["spot"] > 0

    # Run real CLI logger pointing to same settings via env vars
    monkeypatch.setenv("MODEL_ARTIFACTS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("PREDICTION_LOG_DB_PATH", str(db_path))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'nifty.db').as_posix()}")
    monkeypatch.setenv("DATA_PROVIDER", "replay")
    monkeypatch.setenv("DEMO_MODE", "false")
    rc = cli_main(["log-predictions"])
    assert rc == 0

    store = PredictionLogStore(db_path)
    rows = store.list_predictions("15m")
    assert len(rows) == 1
    r = rows[0]
    assert r["artifact_checksum"] == art["artifact_checksum"]
    assert r["feature_schema_version"] == "short-term-v1"
    assert r["data_manifest_hash"] == "e" * 64
    assert r["spot"] == pytest.approx(p15["spot"])
    assert r["flat_threshold_return"] == pytest.approx(art["flat_threshold_return"])
    assert r["train_clim_down"] == pytest.approx(art["train_class_frequencies"]["DOWN"])
    assert r["train_clim_sideways"] == pytest.approx(art["train_class_frequencies"]["SIDEWAYS"])
    assert r["train_clim_up"] == pytest.approx(art["train_class_frequencies"]["UP"])
    assert r["data_provenance"] == "REPLAY"
    assert r["provider"] != "none"
    assert r["resolves_at"] != ""
    # Confirm no signal slipped through on NO_SKILL / REPLAY
    s15 = next(s for s in sigs if s["horizon"] == "15m")
    assert s15["action"] == "NO_TRADE"

    # Also verify legacy incomplete artifact (missing train_class_frequencies / data_manifest_hash) is REJECTED loudly
    bad_dir = tmp_path / "bad_models"
    bad_dir.mkdir()
    legacy_art = {k: v for k, v in art.items() if k not in ("train_class_frequencies", "data_manifest_hash")}
    (bad_dir / "short_term_bundle.json").write_text(json.dumps({"horizons": {"15m": legacy_art}}), encoding="utf-8")
    monkeypatch.setenv("MODEL_ARTIFACTS_DIR", str(bad_dir))
    bad_db = tmp_path / "bad_log.db"
    monkeypatch.setenv("PREDICTION_LOG_DB_PATH", str(bad_db))
    rc_bad = cli_main(["log-predictions"])
    assert rc_bad == 2
    assert len(PredictionLogStore(bad_db).list_predictions("15m")) == 0


# ── Test B: Baseline integrity (empirical train freq, no fake BSS) ───────────
def test_b_climatology_matches_training_frequencies_and_cannot_game_bss(tmp_path: Path) -> None:
    # Build strongly imbalanced dataset: 60% UP, 25% SIDEWAYS, 15% DOWN
    n_fit = 200
    rng = np.random.default_rng(99)
    y_dir = np.array([1] * 120 + [0] * 50 + [-1] * 30)
    rng.shuffle(y_dir)
    df = pd.DataFrame(
        {
            "event_time": [datetime(2026, 12, 1, 9, 15, tzinfo=IST) + timedelta(minutes=15 * i) for i in range(n_fit)],
            "f1": rng.normal(0, 1, n_fit),
            "target_direction": y_dir,
            "target_return": y_dir * 0.002,
            "target_range_pct": np.full(n_fit, 0.004),
            "flat_threshold_used": np.full(n_fit, 0.00075),
        }
    )
    m = DirectionPredictor(horizon="15m", model_kind="logistic_regression", feature_cols=["f1"])
    m.fit(df)
    meta = m.get_metadata()
    freqs = meta["train_class_frequencies"]
    assert freqs == {"DOWN": pytest.approx(0.15), "SIDEWAYS": pytest.approx(0.25), "UP": pytest.approx(0.60)}
    assert meta["flat_threshold_return"] == pytest.approx(0.00075)

    # Reproducing training climatology on 260 live rows MUST yield BSS == 0.0 (never positive)
    store = PredictionLogStore(tmp_path / "clim.db")
    ident = _identity(model_version="15m-clim-check", artifact_checksum="c" * 64)
    start_dt = datetime(2026, 10, 1, 9, 30, tzinfo=IST)
    y_seq = rng.choice([-1, 0, 1], size=260, p=[0.15, 0.25, 0.60])
    d = start_dt.date()
    cal = NSEExpiryCalendar(DatedRuleResolver(RULES_DIR))
    ts_list: list[datetime] = []
    while len(ts_list) < 260:
        if cal.is_trading_day(d):
            for s in range(18):
                if len(ts_list) < 260:
                    ts_list.append(datetime(d.year, d.month, d.day, 9, 30, tzinfo=IST) + timedelta(minutes=15 * s))
        d += timedelta(days=1)
    for ev, y in zip(ts_list, y_seq):
        pid = make_prediction_id(horizon="15m", decision_time=ev, model_identity=ident)
        t_end = ev + timedelta(minutes=15)
        rec = PredictionLogRecord(
            prediction_id=pid, horizon="15m", decision_time=ev, reference_event_time=ev, reference_known_at=ev,
            model_version=ident.model_version, artifact_checksum=ident.artifact_checksum,
            feature_schema_version=ident.feature_schema_version, feature_hash="f" * 16,
            prob_down=0.15, prob_sideways=0.25, prob_up=0.60,
            spot=25000.0, flat_threshold_return=0.00075,
            train_clim_down=0.15, train_clim_sideways=0.25, train_clim_up=0.60,
            evaluation_protocol_version=ident.evaluation_protocol_version,
            data_manifest_hash=ident.data_manifest_hash, data_provenance="LIVE",
            provider="test_feed", source_observation_time=ev, data_quality_status="OK",
            skill_verdict="NO_SKILL", holding_interval="15 minutes", resolves_at=t_end,
        )
        store.log_prediction(rec)
        end_px = 25000.0 * (1.0 + int(y) * 0.002)
        with store._connect() as conn:
            store._insert_outcome(
                conn, prediction_id=pid, status="RESOLVED", realized_return=int(y) * 0.002,
                y_dir=int(y), reference_price_used=25000.0, target_event_time=t_end,
                target_known_at=t_end, target_close_price=end_px, now_utc=datetime.now(tz=IST).isoformat(),
            )

    oos = store.compute_live_oos(ident, as_of=ts_list[-1] + timedelta(minutes=30), n_boot_override=200)
    assert oos["rolling_bss"] == pytest.approx(0.0, abs=1e-9)
    assert oos["bss_ci_low"] <= 0.0
    assert oos["live_oos_eligible"] is False


# ── Test C: Version / artifact / schema / manifest / protocol isolation ──────
def test_c_model_identity_isolation_no_cross_inheritance(tmp_path: Path) -> None:
    store = PredictionLogStore(tmp_path / "iso.db")
    id_a = _identity(model_version="15m-v1", artifact_checksum="a" * 64)
    id_b = _identity(model_version="15m-v1", artifact_checksum="b" * 64)  # Same display version, different checksum!
    id_schema = _identity(model_version="15m-v1", artifact_checksum="a" * 64, feature_schema_version="short-term-v2")
    id_proto = _identity(model_version="15m-v1", artifact_checksum="a" * 64, evaluation_protocol_version="1.2.0")

    _, last_end = _seed_resolved_series(
        store, id_a, n=250, start_dt=datetime(2026, 10, 1, 9, 30, tzinfo=IST), cadence_minutes=15, skillful=True
    )
    as_of = last_end + timedelta(minutes=30)

    oos_a = store.compute_live_oos(id_a, as_of=as_of, n_boot_override=200)
    assert oos_a["n_live"] == 250
    assert oos_a["status"] == "ELIGIBLE"
    assert oos_a["live_oos_eligible"] is True

    for other in (id_b, id_schema, id_proto):
        oos_o = store.compute_live_oos(other, as_of=as_of, n_boot_override=200)
        assert oos_o["n_live"] == 0
        assert oos_o["excluded_breakdown"]["identity_mismatch"] == 250
        assert oos_o["live_oos_eligible"] is False
        assert oos_o["status"] == "INSUFFICIENT_DATA"


# ── Test D: Provenance isolation (REPLAY & SYNTHETIC_DEMO excluded) ──────────
def test_d_replay_and_synthetic_demo_cannot_qualify_for_production(tmp_path: Path) -> None:
    store = PredictionLogStore(tmp_path / "prov.db")
    id_replay = _identity(data_provenance="REPLAY")
    id_demo = _identity(data_provenance="SYNTHETIC_DEMO")
    id_live = _identity(data_provenance="LIVE")

    _, last_end = _seed_resolved_series(
        store, id_replay, n=260, start_dt=datetime(2026, 10, 1, 9, 30, tzinfo=IST), cadence_minutes=15, skillful=True, seed=3
    )
    _seed_resolved_series(
        store, id_demo, n=260, start_dt=datetime(2026, 10, 1, 9, 30, tzinfo=IST), cadence_minutes=15, skillful=True, seed=4
    )
    as_of = last_end + timedelta(minutes=30)

    oos_r = store.compute_live_oos(id_replay, as_of=as_of, n_boot_override=150)
    assert oos_r["evaluation_scope"] == "RESEARCH_REPLAY"
    assert oos_r["status"] == "INELIGIBLE"
    assert oos_r["live_oos_eligible"] is False

    oos_d = store.compute_live_oos(id_demo, as_of=as_of, n_boot_override=150)
    assert oos_d["evaluation_scope"] == "SYNTHETIC_DEMO_EXCLUDED"
    assert oos_d["status"] == "INELIGIBLE"
    assert oos_d["live_oos_eligible"] is False

    oos_l = store.compute_live_oos(id_live, as_of=as_of, n_boot_override=150)
    assert oos_l["n_live"] == 0
    assert oos_l["excluded_breakdown"]["provenance_excluded"] == 520
    assert oos_l["live_oos_eligible"] is False


# ── Test E: Outcome resolution integrity, daily calendar, triggers & CHECKs ──
def test_e_strict_resolution_and_daily_trading_calendar_and_triggers(tmp_path: Path) -> None:
    db_path = tmp_path / "outcome_strict.db"
    store = PredictionLogStore(db_path)
    cal = NSEExpiryCalendar(DatedRuleResolver(RULES_DIR))
    ident_15 = _identity(horizon="15m")
    ident_30 = _identity(horizon="30m")
    ident_1d = _identity(horizon="1d")

    def _mk_rec(ident: ModelIdentity, pid: str, dec: datetime, ref_ev: datetime, ref_kn: datetime, spot: float, resolves: datetime) -> PredictionLogRecord:
        return PredictionLogRecord(
            prediction_id=pid, horizon=ident.horizon, decision_time=dec,
            reference_event_time=ref_ev, reference_known_at=ref_kn,
            model_version=ident.model_version, artifact_checksum=ident.artifact_checksum,
            feature_schema_version=ident.feature_schema_version, feature_hash="f" * 16,
            prob_down=0.2, prob_sideways=0.2, prob_up=0.6, spot=spot,
            flat_threshold_return=0.001, train_clim_down=0.33, train_clim_sideways=0.34, train_clim_up=0.33,
            evaluation_protocol_version=ident.evaluation_protocol_version,
            data_manifest_hash=ident.data_manifest_hash, data_provenance="LIVE",
            provider="test_feed", source_observation_time=ref_kn, data_quality_status="OK",
            skill_verdict="NO_SKILL", holding_interval="test", resolves_at=resolves,
        )

    base = datetime(2026, 12, 16, 10, 0, tzinfo=IST)
    # 1. Exact ref + preserved prediction reference spot (25050 vs candle close 25000)
    store.log_prediction(_mk_rec(ident_15, "p-spot", base, base, base, 25050.0, base + timedelta(minutes=15)))
    # 2. Missing reference within old 60s tolerance (bar at +30s must NOT match!)
    m_dt = base + timedelta(minutes=45)
    store.log_prediction(_mk_rec(ident_15, "p-miss", m_dt, m_dt, m_dt, 25000.0, m_dt + timedelta(minutes=15)))
    # 3. Duplicate candles at reference timestamp -> SKIPPED_AMBIGUOUS
    dup_dt = base + timedelta(minutes=90)
    store.log_prediction(_mk_rec(ident_15, "p-dup", dup_dt, dup_dt, dup_dt, 25000.0, dup_dt + timedelta(minutes=15)))
    # 4. Delayed known_at in bar feed -> SKIPPED_DELAYED_KNOWN_AT
    del_dt = base + timedelta(minutes=135)
    store.log_prediction(_mk_rec(ident_15, "p-delay", del_dt, del_dt, del_dt, 25000.0, del_dt + timedelta(minutes=15)))
    # 5. Incomplete 30m window (missing intermediate 15m bar)
    inc_dt = base + timedelta(minutes=180)
    store.log_prediction(_mk_rec(ident_30, "p-inc", inc_dt, inc_dt, inc_dt, 25000.0, inc_dt + timedelta(minutes=30)))
    # 6. Invalid OHLC bar on target
    bad_dt = base + timedelta(minutes=240)
    store.log_prediction(_mk_rec(ident_15, "p-badohlc", bad_dt, bad_dt, bad_dt, 25000.0, bad_dt + timedelta(minutes=15)))
    # 7. Market-close crossing -> SKIPPED_SESSION_BOUNDARY
    close_dt = datetime(2026, 12, 16, 15, 15, tzinfo=IST)
    store.log_prediction(_mk_rec(ident_15, "p-close", close_dt, close_dt, close_dt, 25000.0, close_dt + timedelta(minutes=15)))
    # 8. Pending target whose known_at > as_of (must NOT resolve yet!)
    pend_dt = datetime(2026, 12, 17, 10, 0, tzinfo=IST)
    store.log_prediction(_mk_rec(ident_15, "p-pend", pend_dt, pend_dt, pend_dt, 25000.0, pend_dt + timedelta(minutes=15)))

    bars_15m = pd.DataFrame(
        [
            {"event_time": base, "known_at": base, "open": 25000, "high": 25020, "low": 24980, "close": 25000},
            {"event_time": base + timedelta(minutes=15), "known_at": base + timedelta(minutes=15), "open": 25000, "high": 25160, "low": 24990, "close": 25150},
            # +30s bar near m_dt (must NOT satisfy exact match!)
            {"event_time": m_dt + timedelta(seconds=30), "known_at": m_dt + timedelta(seconds=30), "open": 25000, "high": 25010, "low": 24990, "close": 25000},
            {"event_time": m_dt + timedelta(minutes=15), "known_at": m_dt + timedelta(minutes=15), "open": 25000, "high": 25010, "low": 24990, "close": 25010},
            # Duplicate bars at dup_dt
            {"event_time": dup_dt, "known_at": dup_dt, "open": 25000, "high": 25010, "low": 24990, "close": 25000},
            {"event_time": dup_dt, "known_at": dup_dt, "open": 25005, "high": 25015, "low": 24995, "close": 25005},
            {"event_time": dup_dt + timedelta(minutes=15), "known_at": dup_dt + timedelta(minutes=15), "open": 25010, "high": 25020, "low": 25000, "close": 25010},
            # Delayed known_at (+5 min after decision_time)
            {"event_time": del_dt, "known_at": del_dt + timedelta(minutes=5), "open": 25000, "high": 25010, "low": 24990, "close": 25000},
            {"event_time": del_dt + timedelta(minutes=15), "known_at": del_dt + timedelta(minutes=15), "open": 25010, "high": 25020, "low": 25000, "close": 25020},
            # Missing intermediate bar for 30m: inc_dt, then inc_dt+30m, then inc_dt+45m (ref_idx+2 lands on +45m!)
            {"event_time": inc_dt, "known_at": inc_dt, "open": 25000, "high": 25010, "low": 24990, "close": 25000},
            {"event_time": inc_dt + timedelta(minutes=30), "known_at": inc_dt + timedelta(minutes=30), "open": 25010, "high": 25020, "low": 25000, "close": 25015},
            {"event_time": inc_dt + timedelta(minutes=45), "known_at": inc_dt + timedelta(minutes=45), "open": 25015, "high": 25025, "low": 25005, "close": 25020},
            # Invalid OHLC on target (high < low)
            {"event_time": bad_dt, "known_at": bad_dt, "open": 25000, "high": 25010, "low": 24990, "close": 25000},
            {"event_time": bad_dt + timedelta(minutes=15), "known_at": bad_dt + timedelta(minutes=15), "open": 25000, "high": 24900, "low": 25100, "close": 25000},
            # Session close crossing
            {"event_time": close_dt, "known_at": close_dt, "open": 25000, "high": 25010, "low": 24990, "close": 25000},
            {"event_time": datetime(2026, 12, 17, 9, 15, tzinfo=IST), "known_at": datetime(2026, 12, 17, 9, 15, tzinfo=IST), "open": 25400, "high": 25420, "low": 25390, "close": 25410},
            # Target known_at after as_of cutoff
            {"event_time": pend_dt, "known_at": pend_dt, "open": 25000, "high": 25010, "low": 24990, "close": 25000},
            {"event_time": pend_dt + timedelta(minutes=15), "known_at": pend_dt + timedelta(minutes=90), "open": 25050, "high": 25060, "low": 25040, "close": 25055},
        ]
    )

    # Daily horizon across weekend (Fri -> Mon) AND across an actual configured NSE holiday!
    fri = datetime(2026, 12, 18, 15, 30, tzinfo=IST)
    mon = datetime(2026, 12, 21, 15, 30, tzinfo=IST)
    assert canonical_target_end_time("1d", fri, calendar=cal) == mon
    store.log_prediction(_mk_rec(ident_1d, "p-wknd", fri, fri, fri, 25000.0, mon))

    # Pick first closed weekday holiday in nse_holidays.yaml from 2026
    hol_dates = sorted(d for d, info in DatedRuleResolver(RULES_DIR).holidays.items() if d.year == 2026 and d.weekday() < 5 and info.get("trading_closed", True))
    assert hol_dates, "Expected configured 2026 NSE holidays"
    hol = hol_dates[0]
    pre_hol_d = cal.previous_trading_day(hol, inclusive=False)
    post_hol_d = cal.next_trading_day(hol, inclusive=False)
    pre_hol = datetime(pre_hol_d.year, pre_hol_d.month, pre_hol_d.day, 15, 30, tzinfo=IST)
    post_hol = datetime(post_hol_d.year, post_hol_d.month, post_hol_d.day, 15, 30, tzinfo=IST)
    assert canonical_target_end_time("1d", pre_hol, calendar=cal) == post_hol
    store.log_prediction(_mk_rec(ident_1d, "p-hol", pre_hol, pre_hol, pre_hol, 25000.0, post_hol))

    bars_1d = pd.DataFrame(
        [
            {"event_time": pre_hol, "known_at": pre_hol, "open": 25000, "high": 25050, "low": 24950, "close": 25000},
            {"event_time": post_hol, "known_at": post_hol, "open": 25050, "high": 25150, "low": 25000, "close": 25100},
            {"event_time": fri, "known_at": fri, "open": 25000, "high": 25050, "low": 24950, "close": 25000},
            {"event_time": mon, "known_at": mon, "open": 24900, "high": 24950, "low": 24800, "close": 24850},
        ]
    )

    counts = store.resolve_outcomes(
        {"15m": bars_15m, "1d": bars_1d},
        as_of=datetime(2026, 12, 22, 10, 0, tzinfo=IST),
        calendar=cal,
    )
    # p-spot, p-wknd, p-hol, p-pend resolve (p-pend known_at 11:30 Dec 17 < as_of Dec 22);
    # p-miss, p-dup, p-delay, p-inc, p-badohlc, p-close skip!
    assert counts["resolved"] == 4
    assert counts["skipped_missing_reference"] == 1
    assert counts["skipped_ambiguous"] == 1
    assert counts["skipped_delayed_known_at"] == 1
    assert counts["skipped_incomplete_window"] == 1
    assert counts["skipped_invalid_data"] == 1
    assert counts["skipped_session_boundary"] == 1
    # p-pend target known_at is 11:30 Dec 17 < Dec 22 so test earlier cutoff for pending separately:
    with store._connect() as conn:
        row_spot = conn.execute("SELECT * FROM prediction_outcomes WHERE prediction_id = 'p-spot'").fetchone()
        expected_ret = (25150.0 / 25050.0) - 1.0  # Uses stored prediction spot 25050, NOT candle close 25000!
        assert row_spot["realized_return"] == pytest.approx(expected_ret, abs=1e-7)
        assert row_spot["reference_price_used"] == pytest.approx(25050.0)
        assert row_spot["y_dir"] == 1

        row_wknd = conn.execute("SELECT * FROM prediction_outcomes WHERE prediction_id = 'p-wknd'").fetchone()
        assert row_wknd["y_dir"] == -1
        assert row_wknd["target_event_time"] == mon.isoformat()

        row_hol = conn.execute("SELECT * FROM prediction_outcomes WHERE prediction_id = 'p-hol'").fetchone()
        assert row_hol["y_dir"] == 1
        assert row_hol["target_event_time"] == post_hol.isoformat()

    # Verify target known_at > as_of stays pending on a fresh DB
    store2 = PredictionLogStore(tmp_path / "pend_check.db")
    store2.log_prediction(_mk_rec(ident_15, "p-fut", pend_dt, pend_dt, pend_dt, 25000.0, pend_dt + timedelta(minutes=15)))
    c_early = store2.resolve_outcomes({"15m": bars_15m}, as_of=pend_dt + timedelta(minutes=30))
    assert c_early["pending"] == 1
    assert c_early["resolved"] == 0

    # Verify triggers & SQLite CHECK constraints block direct corruption
    with pytest.raises(sqlite3.IntegrityError, match="immutable"):
        with sqlite3.connect(str(db_path)) as conn:
            conn.execute("UPDATE prediction_outcomes SET y_dir = -1 WHERE prediction_id = 'p-spot'")
    with pytest.raises(sqlite3.IntegrityError, match="immutable"):
        with sqlite3.connect(str(db_path)) as conn:
            conn.execute("DELETE FROM prediction_outcomes WHERE prediction_id = 'p-spot'")
    with pytest.raises(sqlite3.IntegrityError):
        with sqlite3.connect(str(db_path)) as conn:
            conn.execute(
                "INSERT INTO prediction_outcomes VALUES ('p-fut', 'SKIPPED_AMBIGUOUS', 0.01, 1, 25000.0, NULL, NULL, NULL, '2026-12-20T00:00:00+00:00', 999, 1, 'bad')"
            )
    with pytest.raises(sqlite3.IntegrityError):
        with sqlite3.connect(str(db_path)) as conn:
            conn.execute(
                "INSERT INTO prediction_outcomes VALUES ('p-fut', 'RESOLVED', NULL, 2, 25000.0, NULL, NULL, NULL, '2026-12-20T00:00:00+00:00', 999, 1, 'bad')"
            )


# ── Test F: Overlap-aware effective sample size ──────────────────────────────
def test_f_overlapping_1m_cadence_for_15m_fails_eff_sample_gate(tmp_path: Path) -> None:
    store_ov = PredictionLogStore(tmp_path / "ov.db")
    ident = _identity(horizon="15m")
    _, last_end_ov = _seed_resolved_series(
        store_ov, ident, n=260, start_dt=datetime(2026, 10, 1, 9, 30, tzinfo=IST), cadence_minutes=1, skillful=True
    )
    oos_ov = store_ov.compute_live_oos(ident, as_of=last_end_ov + timedelta(minutes=30), n_boot_override=200)
    assert oos_ov["n_live"] == 260
    assert oos_ov["overlap_factor"] == pytest.approx(15.0)
    assert oos_ov["n_eff"] < 20.0
    assert oos_ov["status"] == "INSUFFICIENT_EFFECTIVE_SAMPLE"
    assert oos_ov["live_oos_eligible"] is False

    store_ind = PredictionLogStore(tmp_path / "ind.db")
    _, last_end_ind = _seed_resolved_series(
        store_ind, ident, n=250, start_dt=datetime(2026, 10, 1, 9, 30, tzinfo=IST), cadence_minutes=15, skillful=True
    )
    oos_ind = store_ind.compute_live_oos(ident, as_of=last_end_ind + timedelta(minutes=30), n_boot_override=200)
    assert oos_ind["n_live"] == 250
    assert oos_ind["overlap_factor"] == pytest.approx(1.0)
    assert oos_ind["n_eff"] == pytest.approx(250.0)
    assert oos_ind["status"] == "ELIGIBLE"
    assert oos_ind["live_oos_eligible"] is True


# ── Test G: End-to-end runtime integration through PlatformOrchestrator ──────
def test_g_orchestrator_end_to_end_live_oos_to_signal_engine(tmp_path: Path) -> None:
    """
    Tests actual PlatformOrchestrator -> PredictionLogStore -> compute_live_oos -> SignalEngine.generate_signal().
    Uses a test-only fake LIVE adapter & stubbed barrier estimator ONLY to isolate the live OOS gate
    from Gate 1 (VERIFIED_SKILL) and Gate 4 (barrier estimator).
    """
    bars_15m = _make_session_15m_bars(n_days=22, seed=44)
    art = _write_trained_bundle(tmp_path, bars_15m, manifest_hash="9" * 64)
    # Mark test artifact copy as VERIFIED_SKILL strictly inside tmp_path test fixture
    art_copy = dict(art)
    art_copy["skill_verdict"] = "VERIFIED_SKILL"
    art_copy["model_version"] = "15m-test-e2e-v1"
    bundle_path = tmp_path / "models" / "short_term_bundle.json"
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    bundle["horizons"]["15m"] = art_copy
    bundle_path.write_text(json.dumps(bundle), encoding="utf-8")

    db_path = tmp_path / "e2e_live.db"
    settings = _base_settings(tmp_path, db_path=db_path, data_provider="replay")
    orch = PlatformOrchestrator(settings)
    # Switch provenance to LIVE purely inside this isolated integration test fixture
    orch.data_provenance = "LIVE"
    now_ist = datetime.now(tz=IST)
    exp = orch.calendar.get_weekly_expiry(now_ist.date())
    spot = float(bars_15m["close"].iloc[-1])

    class _TestLiveAdapter:
        adapter_name = "test_live_adapter"

        def fetch_option_chain(self, expiry: date, *, as_of: datetime) -> list[OptionChainMinuteRecord]:
            return [
                OptionChainMinuteRecord(
                    event_time=as_of, known_at=as_of, expiry_date=expiry, strike=round(spot / 50.0) * 50.0,
                    option_type="CE", ltp=140.0, bid=139.5, ask=140.5, volume=150000, open_interest=400000,
                    oi_change=50000, iv=0.14, delta=0.52, gamma=0.0012, theta=-9.5, vega=11.0,
                    spot_price=spot, futures_price=spot + 40.0, lot_size=65, source="test_live_adapter",
                )
            ]

        def fetch_futures_quote(self, expiry: date, *, as_of: datetime) -> FuturesTickRecord:
            return FuturesTickRecord(
                event_time=as_of, known_at=as_of, expiry_date=expiry, trading_symbol="NIFTYFUT",
                ltp=spot + 40.0, volume=100000, open_interest=500000, spot_price=spot, source="test_live_adapter",
            )

        def fetch_vix(self, *, as_of: datetime) -> None:
            return None

        def check_gift_nifty(self, *, as_of: datetime) -> None:
            return None

    orch.adapter = _TestLiveAdapter()  # type: ignore[assignment]
    # Stub barrier estimator ONLY so Gate 4 doesn't mask Gate 1 live OOS test outcomes
    orch.signal_engine.premium_predictor.estimate_barrier_and_quantiles = lambda **kwargs: BarrierHitEstimate(  # type: ignore[method-assign]
        available=True, p_t1=0.62, p_sl=0.23, p_timeout=0.15,
        p10_premium=110.0, p50_premium=150.0, p90_premium=195.0,
        benchmark_greeks_premium=148.0, timeout_exit_premium=145.0, source="test_stub",
    )

    # Case 1: 0 live resolved rows -> MUST emit NO_TRADE (LIVE_OOS_GATE_BLOCKED)
    _, sigs0 = orch.get_predictions_and_signals()
    s15_0 = next(s for s in sigs0 if s["horizon"] == "15m")
    assert s15_0["action"] == "NO_TRADE"
    assert s15_0["live_oos"]["status"] == "INSUFFICIENT_DATA"
    assert any("LIVE_OOS_GATE_BLOCKED" in r for r in s15_0["reasons"])

    ident = _identity(
        horizon="15m",
        model_version="15m-test-e2e-v1",
        artifact_checksum=art_copy["artifact_checksum"],
        feature_schema_version="short-term-v1",
        data_manifest_hash="9" * 64,
        evaluation_protocol_version=art_copy["evaluation_protocol_version"],
        data_provenance="LIVE",
    )
    store = PredictionLogStore(db_path)

    # Case 2: 250 live rows (checkpoint) ending yesterday (fresh within 72h) with negative BSS CI -> MUST emit NO_TRADE
    cal_g = orch.calendar
    end_td = cal_g.previous_trading_day(now_ist.date(), inclusive=False)
    cur_td = end_td
    for _ in range(13):
        cur_td = cal_g.previous_trading_day(cur_td, inclusive=False)
    fresh_start = datetime(cur_td.year, cur_td.month, cur_td.day, 9, 30, tzinfo=IST)
    _seed_resolved_series(
        store, ident, n=250, start_dt=fresh_start, cadence_minutes=15, skillful=False, seed=71
    )
    _, sigs_neg = orch.get_predictions_and_signals()
    s15_neg = next(s for s in sigs_neg if s["horizon"] == "15m")
    assert s15_neg["action"] == "NO_TRADE"
    assert s15_neg["live_oos"]["status"] == "INELIGIBLE"
    assert s15_neg["live_oos"]["bss_ci_low"] <= 0.0

    # Case 3: Fresh DB with 250 live skillful rows (exact Phase 15 sequential checkpoint) -> passes live OOS gate (ELIGIBLE)!
    db_pos = tmp_path / "e2e_live_pos.db"
    orch.prediction_log_db_path = db_pos
    orch.prediction_log = PredictionLogStore(db_pos)
    _seed_resolved_series(
        orch.prediction_log, ident, n=250, start_dt=fresh_start, cadence_minutes=15, skillful=True, seed=72
    )
    preds_pos, sigs_pos = orch.get_predictions_and_signals()
    p15_pos = next(p for p in preds_pos if p["horizon"] == "15m")
    s15_pos = next(s for s in sigs_pos if s["horizon"] == "15m")
    assert p15_pos["live_oos"]["status"] == "ELIGIBLE"
    assert p15_pos["live_oos"]["live_oos_eligible"] is True
    assert not any("LIVE_OOS_GATE_BLOCKED" in r for r in s15_pos["reasons"])

    # Other gates remain strictly independent: flipping skill_verdict back to NO_SKILL MUST block again!
    orch._short_term_bundle["horizons"]["15m"]["skill_verdict"] = "NO_SKILL"  # type: ignore[index]
    _, sigs_blk = orch.get_predictions_and_signals()
    s15_blk = next(s for s in sigs_blk if s["horizon"] == "15m")
    assert s15_blk["action"] == "NO_TRADE"
    assert any("NO_DEMONSTRATED_SKILL" in r for r in s15_blk["reasons"])


# ── Test H: Fail-closed on DB failure, invalid probs, stale & missing meta ───
def test_h_fail_closed_on_db_error_invalid_probs_stale_and_missing_meta(tmp_path: Path) -> None:
    # 1. Invalid probabilities & placeholders rejected (never renormalized!)
    store = PredictionLogStore(tmp_path / "val.db")
    t0 = datetime(2026, 12, 16, 10, 0, tzinfo=IST)
    t1 = t0 + timedelta(minutes=15)
    base_kw = dict(
        prediction_id="p-v", horizon="15m", decision_time=t0, reference_event_time=t0, reference_known_at=t0,
        model_version="15m-v1", artifact_checksum="a" * 64, feature_schema_version="short-term-v1", feature_hash="f" * 16,
        prob_down=0.2, prob_sideways=0.2, prob_up=0.6, spot=25000.0, flat_threshold_return=0.001,
        train_clim_down=0.33, train_clim_sideways=0.34, train_clim_up=0.33,
        evaluation_protocol_version="1.1.0", data_manifest_hash="m" * 64, data_provenance="LIVE",
        provider="feed", source_observation_time=t0, data_quality_status="OK",
        skill_verdict="NO_SKILL", holding_interval="15 minutes", resolves_at=t1,
    )
    for bad_patch in (
        {"prob_up": 0.9},  # sum = 1.3 != 1.0
        {"prob_up": float("nan")},
        {"prob_down": -0.1, "prob_up": 0.9},
        {"train_clim_up": 0.8},  # baseline sum != 1.0
        {"artifact_checksum": "none"},
        {"feature_hash": "unknown"},
        {"spot": 0.0},
        {"flat_threshold_return": 0.0},
        {"reference_known_at": t0 + timedelta(seconds=10)},  # look-ahead
        {"resolves_at": t0},  # non-forward target
        {"decision_time": datetime(2026, 12, 16, 10, 0)},  # naive timestamp
    ):
        with pytest.raises(PredictionValidationError):
            store.log_prediction(PredictionLogRecord(**{**base_kw, **bad_patch}))  # type: ignore[arg-type]

    # 2. Stale resolved live OOS evidence -> STALE, live_oos_eligible=False
    ident = _identity()
    _, last_end = _seed_resolved_series(
        store, ident, n=260, start_dt=datetime(2026, 10, 1, 9, 30, tzinfo=IST), cadence_minutes=15, skillful=True
    )
    oos_stale = store.compute_live_oos(ident, as_of=last_end + timedelta(hours=96), max_staleness_hours=72.0, n_boot_override=150)
    assert oos_stale["status"] == "STALE"
    assert oos_stale["live_oos_eligible"] is False

    # 3. DB unavailable (path points to an existing file / bad target -> simulate error cleanly)
    settings = _base_settings(tmp_path)
    orch = PlatformOrchestrator(settings)
    orch.prediction_log = None
    orch._prediction_log_error = "Simulated DB outage"
    _, sigs = orch.get_predictions_and_signals()
    assert all(s["action"] == "NO_TRADE" for s in sigs)
    assert all(s["live_oos"]["status"] == "UNAVAILABLE" for s in sigs)


# ── Test I: Idempotency, conflict detection & outcome revision audit trail ───
def test_i_idempotent_logging_conflict_detection_and_resolution(tmp_path: Path) -> None:
    store = PredictionLogStore(tmp_path / "idem.db")
    ident1 = _identity(artifact_checksum="1" * 64)
    ident2 = _identity(artifact_checksum="2" * 64)
    t0 = datetime(2026, 12, 16, 10, 0, 15, tzinfo=IST)
    t0_diff_sec = datetime(2026, 12, 16, 10, 0, 45, tzinfo=IST)

    pid1 = make_prediction_id(horizon="15m", decision_time=t0, model_identity=ident1)
    assert pid1 == make_prediction_id(horizon="15m", decision_time=t0, model_identity=ident1)
    assert pid1 != make_prediction_id(horizon="15m", decision_time=t0_diff_sec, model_identity=ident1)
    assert pid1 != make_prediction_id(horizon="15m", decision_time=t0, model_identity=ident2)

    rec = PredictionLogRecord(
        prediction_id=pid1, horizon="15m", decision_time=t0, reference_event_time=t0, reference_known_at=t0,
        model_version=ident1.model_version, artifact_checksum=ident1.artifact_checksum,
        feature_schema_version=ident1.feature_schema_version, feature_hash="f" * 16,
        prob_down=0.2, prob_sideways=0.3, prob_up=0.5, spot=25000.0, flat_threshold_return=0.001,
        train_clim_down=0.33, train_clim_sideways=0.34, train_clim_up=0.33,
        evaluation_protocol_version=ident1.evaluation_protocol_version,
        data_manifest_hash=ident1.data_manifest_hash, data_provenance="LIVE",
        provider="feed", source_observation_time=t0, data_quality_status="OK",
        skill_verdict="NO_SKILL", holding_interval="15 minutes", resolves_at=t0 + timedelta(minutes=15),
    )
    assert store.log_prediction(rec) == "INSERTED"
    assert store.log_prediction(rec) == "DUPLICATE_IDEMPOTENT"
    assert len(store.list_predictions("15m")) == 1

    # Reusing same prediction_id with altered payload MUST raise PredictionConflictError
    altered = PredictionLogRecord(**{**rec.__dict__, "prob_up": 0.6, "prob_sideways": 0.2})
    with pytest.raises(PredictionConflictError, match="ID_PAYLOAD_CONFLICT"):
        store.log_prediction(altered)

    # Resolve twice -> idempotent + revision audit trail preserves original outcome
    bars = pd.DataFrame(
        [
            {"event_time": t0, "known_at": t0, "open": 25000, "high": 25010, "low": 24990, "close": 25000},
            {"event_time": t0 + timedelta(minutes=15), "known_at": t0 + timedelta(minutes=15), "open": 25000, "high": 25080, "low": 24990, "close": 25060},
        ]
    )
    assert store.resolve_outcomes({"15m": bars}, as_of=t0 + timedelta(minutes=30))["resolved"] == 1
    assert store.resolve_outcomes({"15m": bars}, as_of=t0 + timedelta(minutes=30))["skipped_already_resolved"] == 1

    store.record_outcome_revision(
        prediction_id=pid1,
        new_status="SKIPPED_INVALID_DATA",
        correction_reason="Vendor restated closing bar print",
    )
    with store._connect() as conn:
        assert conn.execute("SELECT status FROM prediction_outcomes WHERE prediction_id=?", (pid1,)).fetchone()["status"] == "RESOLVED"
        assert conn.execute("SELECT COUNT(*) FROM prediction_outcome_revisions WHERE prediction_id=?", (pid1,)).fetchone()[0] == 1


# ── Test J: CLI and dashboard share exact canonical DB path across CWDs ──────
def test_j_cli_and_dashboard_share_exact_db_path_across_cwds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bars_15m = _make_session_15m_bars(
        n_days=22,
        end_at=datetime(2026, 12, 16, 9, 15, tzinfo=IST),
        seed=55,
    )
    _write_trained_bundle(tmp_path, bars_15m, manifest_hash="7" * 64)
    canonical_db = (tmp_path / "shared" / "prediction_log.db").resolve()
    other_cwd = tmp_path / "unrelated_cwd"
    other_cwd.mkdir()

    monkeypatch.setenv("PREDICTION_LOG_DB_PATH", str(canonical_db))
    monkeypatch.setenv("MODEL_ARTIFACTS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'nifty.db').as_posix()}")
    monkeypatch.setenv("DATA_PROVIDER", "replay")
    monkeypatch.setenv("DEMO_MODE", "false")
    monkeypatch.chdir(other_cwd)

    assert cli_main(["log-predictions"]) == 0
    settings = AppSettings()
    orch = PlatformOrchestrator(settings)
    perf = orch.get_model_performance_payload()
    assert Path(perf["prediction_log_db_path"]).resolve() == canonical_db
    assert Path(perf["prediction_log_ops"]["db_path"]).resolve() == canonical_db
    assert perf["prediction_log_ops"]["last_successful_collection_utc"] is not None
    assert perf["prediction_log_ops"]["last_collection_status"] == "OK"
    assert len(PredictionLogStore(canonical_db).list_predictions("15m")) == 1


# ── Extra: Legacy non-empty schema refuses silent overwrite/backfill ─────────
def test_legacy_non_empty_schema_raises_migration_error(tmp_path: Path) -> None:
    legacy_db = tmp_path / "legacy.db"
    with sqlite3.connect(str(legacy_db)) as conn:
        conn.execute(
            "CREATE TABLE predictions_log (prediction_id TEXT PRIMARY KEY, horizon TEXT, decision_time TEXT)"
        )
        conn.execute("INSERT INTO predictions_log VALUES ('old1', '15m', '2026-12-01T10:00:00+05:30')")
    with pytest.raises(SchemaMigrationError, match="Refusing to backfill"):
        PredictionLogStore(legacy_db)
