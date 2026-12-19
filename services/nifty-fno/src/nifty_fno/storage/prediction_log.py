"""Phase 11 (R9): Append-only SQLite forward prediction log, idempotent session-aware resolver & live_oos metrics."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Any, Optional

import numpy as np
import pandas as pd

from nifty_fno.ml.evaluation import (
    EvalProtocol,
    compute_adaptive_block_length,
    load_eval_protocol,
    moving_block_bootstrap_bss,
    multiclass_brier_vector,
)
from nifty_fno.ml.horizons import HORIZON_CONFIGS, compute_session_aware_forward_labels
from nifty_fno.models.time_contracts import IST, ensure_ist


LIVE_OOS_MIN_SAMPLES = 250


@dataclass(frozen=True)
class PredictionLogRecord:
    prediction_id: str
    horizon: str
    decision_time: datetime
    model_version: str
    artifact_checksum: str
    feature_hash: str
    prob_down: float
    prob_sideways: float
    prob_up: float
    skill_verdict: str
    spot: float
    flat_threshold_return: float
    train_clim_down: float
    train_clim_sideways: float
    train_clim_up: float
    resolves_at: datetime


class PredictionLogStore:
    """Append-only SQLite store enforcing immutability via triggers; outcomes reside in a separate table."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS predictions_log (
                    prediction_id TEXT PRIMARY KEY,
                    horizon TEXT NOT NULL,
                    decision_time TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    artifact_checksum TEXT NOT NULL,
                    feature_hash TEXT NOT NULL,
                    prob_down REAL NOT NULL,
                    prob_sideways REAL NOT NULL,
                    prob_up REAL NOT NULL,
                    skill_verdict TEXT NOT NULL,
                    spot REAL NOT NULL,
                    flat_threshold_return REAL NOT NULL,
                    train_clim_down REAL NOT NULL,
                    train_clim_sideways REAL NOT NULL,
                    train_clim_up REAL NOT NULL,
                    resolves_at TEXT NOT NULL,
                    logged_at_utc TEXT NOT NULL
                );

                CREATE TRIGGER IF NOT EXISTS trg_predictions_log_no_update
                BEFORE UPDATE ON predictions_log
                BEGIN
                    SELECT RAISE(ABORT, 'predictions_log is append-only: UPDATE forbidden');
                END;

                CREATE TRIGGER IF NOT EXISTS trg_predictions_log_no_delete
                BEFORE DELETE ON predictions_log
                BEGIN
                    SELECT RAISE(ABORT, 'predictions_log is append-only: DELETE forbidden');
                END;

                CREATE TABLE IF NOT EXISTS prediction_outcomes (
                    prediction_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    realized_return REAL,
                    y_dir INTEGER,
                    target_end_time TEXT,
                    resolved_at_utc TEXT NOT NULL,
                    FOREIGN KEY (prediction_id) REFERENCES predictions_log(prediction_id)
                );
                """
            )

    def log_prediction(self, rec: PredictionLogRecord) -> None:
        dec_ist = ensure_ist(rec.decision_time)
        res_ist = ensure_ist(rec.resolves_at)
        now_utc = datetime.now(tz=timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO predictions_log (
                    prediction_id, horizon, decision_time, model_version, artifact_checksum,
                    feature_hash, prob_down, prob_sideways, prob_up, skill_verdict, spot,
                    flat_threshold_return, train_clim_down, train_clim_sideways, train_clim_up,
                    resolves_at, logged_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.prediction_id,
                    rec.horizon,
                    dec_ist.isoformat(),
                    rec.model_version,
                    rec.artifact_checksum,
                    rec.feature_hash,
                    float(rec.prob_down),
                    float(rec.prob_sideways),
                    float(rec.prob_up),
                    rec.skill_verdict,
                    float(rec.spot),
                    float(rec.flat_threshold_return),
                    float(rec.train_clim_down),
                    float(rec.train_clim_sideways),
                    float(rec.train_clim_up),
                    res_ist.isoformat(),
                    now_utc,
                ),
            )

    def list_predictions(self, horizon: Optional[str] = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if horizon:
                rows = conn.execute("SELECT * FROM predictions_log WHERE horizon = ? ORDER BY decision_time ASC", (horizon,)).fetchall()
            else:
                rows = conn.execute("SELECT * FROM predictions_log ORDER BY decision_time ASC").fetchall()
            return [dict(r) for r in rows]

    def resolve_outcomes(
        self,
        bars_by_interval: dict[str, pd.DataFrame],
        *,
        as_of: Optional[datetime] = None,
    ) -> dict[str, int]:
        """
        Idempotently resolve logged predictions whose window has completed using the EXACT
        `compute_session_aware_forward_labels` function and the stored train-fitted deadband.
        Skips intraday windows crossing an IST session boundary.
        """
        cutoff = ensure_ist(as_of) if as_of is not None else datetime.now(tz=IST)
        counts = {"resolved": 0, "skipped_session_boundary": 0, "skipped_already_resolved": 0, "pending": 0}

        # Precompute session-aware forward labels per interval once
        labeled_cache: dict[tuple[str, int, bool], pd.DataFrame] = {}

        with self._connect() as conn:
            existing_ids = {
                r["prediction_id"]
                for r in conn.execute("SELECT prediction_id FROM prediction_outcomes").fetchall()
            }
            preds = conn.execute("SELECT * FROM predictions_log ORDER BY decision_time ASC").fetchall()
            now_utc = datetime.now(tz=timezone.utc).isoformat()

            for p in preds:
                pid = p["prediction_id"]
                if pid in existing_ids:
                    counts["skipped_already_resolved"] += 1
                    continue
                res_dt = ensure_ist(datetime.fromisoformat(p["resolves_at"]))
                if res_dt > cutoff:
                    counts["pending"] += 1
                    continue

                h = p["horizon"]
                spec = HORIZON_CONFIGS[h]
                df = bars_by_interval.get(spec.bar_interval)
                if df is None or df.empty:
                    counts["pending"] += 1
                    continue

                ck = (spec.bar_interval, spec.bars_ahead, spec.is_intraday)
                if ck not in labeled_cache:
                    labeled_cache[ck] = compute_session_aware_forward_labels(
                        df, bars_ahead=spec.bars_ahead, is_intraday=spec.is_intraday
                    )
                lbl_df = labeled_cache[ck]
                dec_dt = ensure_ist(datetime.fromisoformat(p["decision_time"]))
                ev_col = pd.to_datetime(lbl_df["event_time"])
                if ev_col.dt.tz is None:
                    ev_col = ev_col.dt.tz_localize(IST)
                else:
                    ev_col = ev_col.dt.tz_convert(IST)

                matches = lbl_df.loc[ev_col == dec_dt]
                if matches.empty:
                    # Fallback: nearest bar strictly matching decision minute
                    matches = lbl_df.loc[(ev_col - dec_dt).abs() <= pd.Timedelta(seconds=60)]
                if matches.empty:
                    counts["pending"] += 1
                    continue

                row = matches.iloc[0]
                fwd_ret = row["target_return"]
                t_end = row["target_end_time"]
                if pd.isna(fwd_ret) or pd.isna(t_end):
                    # Either trailing edge of frame or cross-session masked window
                    # Distinguish cross-session window cleanly when later bar exists on another date
                    pos_idx = int(matches.index[0])
                    if spec.is_intraday and pos_idx + spec.bars_ahead < len(lbl_df):
                        conn.execute(
                            "INSERT OR IGNORE INTO prediction_outcomes VALUES (?, ?, NULL, NULL, NULL, ?)",
                            (pid, "SKIPPED_SESSION_BOUNDARY", now_utc),
                        )
                        counts["skipped_session_boundary"] += 1
                    else:
                        counts["pending"] += 1
                    continue

                thr = float(p["flat_threshold_return"])
                fr = float(fwd_ret)
                y_dir = 1 if fr > thr else (-1 if fr < -thr else 0)
                conn.execute(
                    "INSERT OR IGNORE INTO prediction_outcomes VALUES (?, ?, ?, ?, ?, ?)",
                    (pid, "RESOLVED", round(fr, 8), int(y_dir), pd.Timestamp(t_end).isoformat(), now_utc),
                )
                counts["resolved"] += 1

        return counts

    def compute_live_oos(
        self,
        horizon: str,
        *,
        protocol: Optional[EvalProtocol] = None,
        n_boot_override: Optional[int] = None,
    ) -> dict[str, Any]:
        """Compute rolling live OOS BSS vs each prediction's stored train climatology & eligibility gate."""
        proto = protocol or load_eval_protocol(version="1.1.0")
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT p.prob_down, p.prob_sideways, p.prob_up,
                       p.train_clim_down, p.train_clim_sideways, p.train_clim_up,
                       o.y_dir
                FROM predictions_log p
                JOIN prediction_outcomes o ON p.prediction_id = o.prediction_id
                WHERE p.horizon = ? AND o.status = 'RESOLVED' AND o.y_dir IS NOT NULL
                ORDER BY p.decision_time ASC
                """,
                (horizon,),
            ).fetchall()

        n_live = len(rows)
        if n_live == 0:
            return {
                "status": "AVAILABLE",
                "n_live": 0,
                "min_required": LIVE_OOS_MIN_SAMPLES,
                "rolling_bss": None,
                "bss_ci_low": None,
                "bss_ci_high": None,
                "block_len": None,
                "live_oos_eligible": False,
            }

        y_dir = np.array([int(r["y_dir"]) for r in rows], dtype=int)
        p_mod = np.array([[r["prob_down"], r["prob_sideways"], r["prob_up"]] for r in rows], dtype=float)
        p_clm = np.array([[r["train_clim_down"], r["train_clim_sideways"], r["train_clim_up"]] for r in rows], dtype=float)
        lm = multiclass_brier_vector(y_dir, p_mod)
        lc = multiclass_brier_vector(y_dir, p_clm)
        k = HORIZON_CONFIGS[horizon].bars_ahead if horizon in HORIZON_CONFIGS else 1
        eff_b = compute_adaptive_block_length(lm - lc, bars_ahead=k, min_block_length=proto.min_block_length)
        n_boot = int(n_boot_override) if n_boot_override is not None else proto.bootstrap_iterations
        bs = moving_block_bootstrap_bss(
            lm,
            lc,
            bars_ahead=k,
            block_len=eff_b,
            alpha=proto.alpha_family,
            n_boot=n_boot,
            seed=proto.bootstrap_seed,
        )
        ci_low = float(bs["bss_ci_low"])
        return {
            "status": "AVAILABLE",
            "n_live": int(n_live),
            "min_required": LIVE_OOS_MIN_SAMPLES,
            "rolling_bss": bs["bss"],
            "bss_ci_low": ci_low,
            "bss_ci_high": bs["bss_ci_high"],
            "block_len": bs["block_len"],
            "live_oos_eligible": bool(n_live >= LIVE_OOS_MIN_SAMPLES and ci_low > 0.0),
        }
