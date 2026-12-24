"""Phase 27 TDD tests — Integrity Fixes:
- Item 0: AGENTS.md contains offline local LLM (Ollama) contract statement.
- Item 1: Versioned schema migration in storage/prediction_log.py with DB backup and
          resolved_seq backfill tested against a real DB built with 1e27a5d code.
- Item 2: scripts/run_phase26_panel_pooling.py invalidates legacy report, actually appends
          multi-underlying rows, computes Driscoll-Kraay SEs, and fails loudly on 0 rows.
- Item 3: ml/evaluation_vol.py removes bare excepts around arch, fixes arch 9.0.0 EGARCH
          forecast bug via exact recursion + simulation for k>1, adds diagnostics &
          plausibility hard-fail, preserves causal filtering, and propagates INCONCLUSIVE.
"""

from __future__ import annotations

from datetime import datetime, timedelta
import importlib.util
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

SERVICE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SERVICE_ROOT.parents[1]
sys.path.insert(0, str(SERVICE_ROOT / "src"))
sys.path.insert(0, str(SERVICE_ROOT / "scripts"))

from nifty_fno.models.time_contracts import IST
from nifty_fno.storage.prediction_log import (
    CURRENT_SCHEMA_VERSION,
    ModelIdentity,
    PredictionLogRecord,
    PredictionLogStore,
    make_prediction_id,
)
from nifty_fno.ml.evaluation_vol import (
    filter_arch_var_k,
    qlike_loss,
    validate_variance_forecast_plausibility,
)
import run_phase26_panel_pooling as p26


def _load_old_prediction_log_module(tmp_path: Path):
    old_src = subprocess.run(
        ["git", "show", "1e27a5d:services/nifty-fno/src/nifty_fno/storage/prediction_log.py"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    mod_path = tmp_path / "prediction_log_1e27a5d.py"
    mod_path.write_text(old_src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("prediction_log_1e27a5d", str(mod_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["prediction_log_1e27a5d"] = mod
    spec.loader.exec_module(mod)
    return mod


def _mk_record(cls_rec, cls_id, pid_fn, ev: datetime, *, checksum: str = "a" * 64, horizon: str = "15m"):
    ident = cls_id(
        horizon=horizon,
        model_version="15m-v2",
        artifact_checksum=checksum,
        feature_schema_version="short-term-v1",
        data_manifest_hash="d" * 64,
        evaluation_protocol_version="1.2.1",
        data_provenance="LIVE",
    )
    pid = pid_fn(horizon=horizon, decision_time=ev, model_identity=ident)
    return ident, cls_rec(
        prediction_id=pid,
        horizon=horizon,
        decision_time=ev,
        reference_event_time=ev,
        reference_known_at=ev,
        model_version=ident.model_version,
        artifact_checksum=ident.artifact_checksum,
        feature_schema_version=ident.feature_schema_version,
        feature_hash="f" * 16,
        prob_down=0.2,
        prob_sideways=0.3,
        prob_up=0.5,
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
        resolves_at=ev + timedelta(minutes=15),
    )


def test_item0_agents_md_documents_offline_local_llm() -> None:
    txt = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert (
        "The app offers an offline local LLM (Ollama) that only rewrites verified facts into plain English; "
        "deterministic text is always the fallback."
    ) in txt


def test_item1_migrate_1e27a5d_db_with_backup_and_backfill(tmp_path: Path) -> None:
    if not (REPO_ROOT / ".git").exists():
        pytest.skip(".git directory not available")
    old_mod = _load_old_prediction_log_module(tmp_path)
    db_path = tmp_path / "legacy_1e27a5d.db"
    old_store = old_mod.PredictionLogStore(db_path)

    # Insert 3 predictions and resolve them in deliberate non-chronological target_known_at order
    t1 = datetime(2026, 10, 1, 10, 0, tzinfo=IST)
    t2 = datetime(2026, 10, 1, 9, 30, tzinfo=IST)  # earlier target_known_at, inserted 2nd!
    t3 = datetime(2026, 10, 1, 10, 30, tzinfo=IST)
    pids = []
    for ev in (t1, t2, t3):
        _id_old, rec = _mk_record(
            old_mod.PredictionLogRecord, old_mod.ModelIdentity, old_mod.make_prediction_id, ev
        )
        old_store.log_prediction(rec)
        pids.append((rec.prediction_id, ev))
        with old_store._connect() as conn:
            old_store._insert_outcome(
                conn,
                prediction_id=rec.prediction_id,
                status="RESOLVED",
                realized_return=0.001,
                y_dir=1,
                reference_price_used=25000.0,
                target_event_time=ev + timedelta(minutes=15),
                target_known_at=ev + timedelta(minutes=15),
                target_close_price=25025.0,
                now_utc=(ev + timedelta(minutes=15)).isoformat(),
            )

    # Confirm pre-migration state truly lacks resolved_seq and is version 0
    with sqlite3.connect(str(db_path)) as conn:
        cols_before = [r[1] for r in conn.execute("PRAGMA table_info(prediction_outcomes)").fetchall()]
        ver_before = int(conn.execute("PRAGMA user_version").fetchone()[0])
    assert "resolved_seq" not in cols_before
    assert ver_before == 0

    # Open with NEW PredictionLogStore -> must back up first, migrate to v2, backfill resolved_seq in rowid order
    new_store = PredictionLogStore(db_path)
    backups = sorted(tmp_path.glob("legacy_1e27a5d.bak.v1_to_v2.*.db"))
    assert len(backups) == 1
    with sqlite3.connect(str(backups[0])) as bconn:
        bcols = [r[1] for r in bconn.execute("PRAGMA table_info(prediction_outcomes)").fetchall()]
        assert "resolved_seq" not in bcols
        assert int(bconn.execute("SELECT COUNT(*) FROM prediction_outcomes").fetchone()[0]) == 3

    with new_store._connect() as conn:
        ver_after = int(conn.execute("PRAGMA user_version").fetchone()[0])
        assert ver_after == CURRENT_SCHEMA_VERSION
        rows = conn.execute(
            "SELECT prediction_id, resolved_seq FROM prediction_outcomes ORDER BY rowid ASC"
        ).fetchall()
        assert [(r["prediction_id"], int(r["resolved_seq"])) for r in rows] == [
            (pids[0][0], 1),
            (pids[1][0], 2),
            (pids[2][0], 3),
        ]
        # Immutability trigger MUST be restored after backfill
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            conn.execute("UPDATE prediction_outcomes SET y_dir = -1")

    # Log and resolve a 4th prediction after migration -> resolved_seq == 4
    t4 = datetime(2026, 10, 1, 11, 0, tzinfo=IST)
    ident_new, rec4 = _mk_record(PredictionLogRecord, ModelIdentity, make_prediction_id, t4)
    new_store.log_prediction(rec4)
    bars = pd.DataFrame(
        [
            {"event_time": t4, "known_at": t4, "open": 25000.0, "high": 25010.0, "low": 24990.0, "close": 25000.0},
            {
                "event_time": t4 + timedelta(minutes=15),
                "known_at": t4 + timedelta(minutes=15),
                "open": 25000.0,
                "high": 25040.0,
                "low": 24995.0,
                "close": 25030.0,
            },
        ]
    )
    res_counts = new_store.resolve_outcomes({"15m": bars}, as_of=t4 + timedelta(minutes=30))
    assert res_counts["resolved"] == 1
    with new_store._connect() as conn:
        r4 = conn.execute(
            "SELECT resolved_seq FROM prediction_outcomes WHERE prediction_id = ?", (rec4.prediction_id,)
        ).fetchone()
        assert int(r4["resolved_seq"]) == 4

    oos = new_store.compute_live_oos(ident_new, as_of=t4 + timedelta(minutes=30), n_candidates_tried=10, n_boot_override=200)
    assert oos["n_live"] == 4

    # Idempotent re-open creates ZERO additional backups
    _ = PredictionLogStore(db_path)
    backups_after = sorted(tmp_path.glob("legacy_1e27a5d.bak.v1_to_v2.*.db"))
    assert len(backups_after) == 1


def test_item2_panel_report_marked_invalid_driscoll_kraay_and_fail_loud() -> None:
    rep = json.loads((SERVICE_ROOT / "docs" / "phase26_panel_pooling_report.json").read_text(encoding="utf-8"))
    assert rep.get("status") == "INVALID"
    assert "legacy_invalid_report" in rep

    # Driscoll-Kraay SE must exceed naive OLS SE under cross-sectional + serial correlation
    rng = np.random.default_rng(2702)
    t_len = 80
    syms = ["A", "B", "C"]
    rows = []
    u_prev = 0.0
    x_prev = 0.0
    for ti in range(t_len):
        u_t = 0.7 * u_prev + rng.normal(0.0, 1.0)
        u_prev = u_t
        x_common = 0.6 * x_prev + rng.normal(0.0, 1.0)
        x_prev = x_common
        for s in syms:
            x = 0.7 * x_common + 0.3 * rng.normal(0.0, 1.0)
            y = 1.0 + 0.5 * x + u_t + rng.normal(0.0, 0.2)
            rows.append({"trade_date": f"2026-01-{(ti % 28) + 1:02d}-{ti:03d}", "underlying": s, "x": x, "y": y})
    panel = pd.DataFrame(rows)
    dk = p26.compute_driscoll_kraay_ols(panel, y_col="y", x_cols=["x"], date_col="trade_date", max_lags=4)
    assert dk["se"][0] > dk["naive_se"][0] * 1.5
    assert dk["se"][1] > dk["naive_se"][1] * 1.5
    assert np.isfinite(dk["params"][1])

    # Must fail loudly when any requested underlying has 0 rows
    with pytest.raises(RuntimeError, match="MIDCPNIFTY"):
        p26.validate_panel_non_empty(
            expected_underlyings=["NIFTY", "BANKNIFTY", "MIDCPNIFTY"],
            per_underlying_rows={"NIFTY": 100, "BANKNIFTY": 80, "MIDCPNIFTY": 0},
        )


def test_item3_egarch_exact_recursion_simulation_no_fallback_and_plausibility() -> None:
    rng = np.random.default_rng(7)
    r = rng.normal(0.0, 0.8, size=320)
    r_tr, r_te = r[:220], r[220:]

    # 1-step EGARCH: must match true order of magnitude (~0.64 / 10000 = 6.4e-5), NOT arch 9.0.0's 33x bug!
    _c1, f1, diag1 = filter_arch_var_k(
        r_tr,
        r_te,
        kind="EGARCH",
        horizon_k=1,
        return_diagnostics=True,
        min_train_obs=100,
    )
    true_var_1 = (0.8 ** 2) / 10000.0
    assert 0.2 * true_var_1 <= float(np.median(f1)) <= 5.0 * true_var_1
    assert diag1["egarch_method"] == "exact_log_var_recursion_verified_against_fit"

    # Multi-step EGARCH (k=3): uses deterministic seeded simulation, NOT constant median fallback
    _c3a, f3a, diag3 = filter_arch_var_k(
        r_tr,
        r_te,
        kind="EGARCH",
        horizon_k=3,
        return_diagnostics=True,
        min_train_obs=100,
        sim_seed=42,
    )
    _c3b, f3b = filter_arch_var_k(r_tr, r_te, kind="EGARCH", horizon_k=3, min_train_obs=100, sim_seed=42)
    assert np.allclose(f3a, f3b)
    assert float(np.std(f3a)) > 0.0
    assert diag3["egarch_method"] == "simulation"
    assert 0.2 * (3.0 * true_var_1) <= float(np.median(f3a)) <= 5.0 * (3.0 * true_var_1)

    # Causality check: mutating future test returns leaves earlier forecasts bitwise identical
    r_te_mod = r_te.copy()
    r_te_mod[40:] = r_te_mod[40:] + 8.0
    _cm, f1_mod = filter_arch_var_k(r_tr, r_te_mod, kind="Garch", horizon_k=1, min_train_obs=100)
    assert np.array_equal(f1_mod[:40], filter_arch_var_k(r_tr, r_te, kind="Garch", horizon_k=1, min_train_obs=100)[1][:40])

    # Plausibility hard-fail checks
    y_ref = np.full(100, 4.0e-5)
    with pytest.raises(ValueError, match="non-finite|NaN"):
        validate_variance_forecast_plausibility(np.array([np.nan] * 100), y_ref, label="test_nan")
    with pytest.raises(ValueError, match="implausible|ratio"):
        validate_variance_forecast_plausibility(np.full(100, 1.0e-11), y_ref, label="test_tiny")
    with pytest.raises(ValueError, match="implausible|ratio"):
        validate_variance_forecast_plausibility(np.full(100, 1.0), y_ref, label="test_huge")

    # Zero bare except or `except Exception:` AST handlers in evaluation_vol.py
    import ast

    src = (SERVICE_ROOT / "src" / "nifty_fno" / "ml" / "evaluation_vol.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    bad_handlers = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.ExceptHandler)
        and (node.type is None or (isinstance(node.type, ast.Name) and node.type.id == "Exception"))
    ]
    assert bad_handlers == [], f"Unexpected bare/broad except handlers at lines {bad_handlers}"
