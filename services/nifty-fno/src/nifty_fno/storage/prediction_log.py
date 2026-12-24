"""Phase 11.1: Hardened append-only SQLite prediction log, strict session-aware resolver & isolated live_oos engine."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import sqlite3
from typing import TYPE_CHECKING, Any, Iterator, Optional

import numpy as np
import pandas as pd

from nifty_fno.ml.evaluation import (
    EvalProtocol,
    compute_adaptive_block_length,
    compute_required_bootstrap_draws,
    load_eval_protocol,
    moving_block_bootstrap_bss,
    multiclass_brier_vector,
)
from nifty_fno.ml.horizons import HORIZONS, HORIZON_CONFIGS
from nifty_fno.models.time_contracts import IST, ensure_ist

if TYPE_CHECKING:
    from nifty_fno.calendar_rules import NSEExpiryCalendar


LIVE_OOS_MIN_SAMPLES = 250
LIVE_OOS_CHECKPOINTS: tuple[int, ...] = (250, 500, 1000)
DEFAULT_LIVE_OOS_MIN_EFF_SAMPLES = 100
DEFAULT_ROLLING_WINDOW_DAYS = 90
DEFAULT_MAX_STALENESS_HOURS = 72.0
PROB_SUM_TOL = 1e-4
CURRENT_SCHEMA_VERSION = 2

VALID_PROVENANCES: tuple[str, ...] = (
    "LIVE",
    "AUTHORIZED_HISTORICAL",
    "REPLAY",
    "SYNTHETIC_DEMO",
)

VALID_OUTCOME_STATUSES: tuple[str, ...] = (
    "RESOLVED",
    "SKIPPED_SESSION_BOUNDARY",
    "SKIPPED_AMBIGUOUS",
    "SKIPPED_MISSING_REFERENCE",
    "SKIPPED_INCOMPLETE_WINDOW",
    "SKIPPED_DELAYED_KNOWN_AT",
    "SKIPPED_INVALID_DATA",
)

LIVE_OOS_STATUSES: tuple[str, ...] = (
    "UNAVAILABLE",
    "INSUFFICIENT_DATA",
    "INSUFFICIENT_EFFECTIVE_SAMPLE",
    "EVALUATING",
    "PROVISIONAL",
    "ELIGIBLE",
    "INELIGIBLE",
    "REVOKED",
    "STALE",
    "INVALID_DATA",
)

_FORBIDDEN_PLACEHOLDERS = frozenset(
    {"", "none", "null", "unknown", "na", "n/a", "missing", "unavailable", "unset"}
)

_REQUIRED_PRED_COLUMNS = frozenset(
    {
        "prediction_id",
        "horizon",
        "decision_time",
        "reference_event_time",
        "reference_known_at",
        "model_version",
        "artifact_checksum",
        "feature_schema_version",
        "feature_hash",
        "prob_down",
        "prob_sideways",
        "prob_up",
        "spot",
        "flat_threshold_return",
        "train_clim_down",
        "train_clim_sideways",
        "train_clim_up",
        "evaluation_protocol_version",
        "data_manifest_hash",
        "data_provenance",
        "provider",
        "source_observation_time",
        "data_quality_status",
        "skill_verdict",
        "holding_interval",
        "resolves_at",
        "logged_at_utc",
    }
)


class PredictionValidationError(ValueError):
    """Raised when a prediction record fails pre-insert integrity or provenance validation."""


class PredictionConflictError(ValueError):
    """Raised when an existing prediction_id is reused with different forecast contents."""


class SchemaMigrationError(RuntimeError):
    """Raised when an existing non-empty database uses an incompatible legacy schema."""


@dataclass(frozen=True)
class ModelIdentity:
    """Exact model identity isolating live OOS evaluation across versions, artifacts, schemas & provenance."""

    horizon: str
    model_version: str
    artifact_checksum: str
    feature_schema_version: str
    data_manifest_hash: str
    evaluation_protocol_version: str
    data_provenance: str

    def to_dict(self) -> dict[str, str]:
        return {
            "horizon": self.horizon,
            "model_version": self.model_version,
            "artifact_checksum": self.artifact_checksum,
            "feature_schema_version": self.feature_schema_version,
            "data_manifest_hash": self.data_manifest_hash,
            "evaluation_protocol_version": self.evaluation_protocol_version,
            "data_provenance": self.data_provenance,
        }

    def fingerprint(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


@dataclass(frozen=True)
class PredictionLogRecord:
    """Complete immutable prediction record required for trustworthy forward OOS evaluation."""

    prediction_id: str
    horizon: str
    decision_time: datetime
    reference_event_time: datetime
    reference_known_at: datetime
    model_version: str
    artifact_checksum: str
    feature_schema_version: str
    feature_hash: str
    prob_down: float
    prob_sideways: float
    prob_up: float
    spot: float
    flat_threshold_return: float
    train_clim_down: float
    train_clim_sideways: float
    train_clim_up: float
    evaluation_protocol_version: str
    data_manifest_hash: str
    data_provenance: str
    provider: str
    source_observation_time: datetime
    data_quality_status: str
    skill_verdict: str
    holding_interval: str
    resolves_at: datetime

    @property
    def model_identity(self) -> ModelIdentity:
        return ModelIdentity(
            horizon=self.horizon,
            model_version=self.model_version,
            artifact_checksum=self.artifact_checksum,
            feature_schema_version=self.feature_schema_version,
            data_manifest_hash=self.data_manifest_hash,
            evaluation_protocol_version=self.evaluation_protocol_version,
            data_provenance=self.data_provenance,
        )


def _require_non_placeholder(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise PredictionValidationError(f"Field '{name}' must be a non-empty string, got {type(value).__name__}.")
    cleaned = value.strip()
    if cleaned.lower() in _FORBIDDEN_PLACEHOLDERS:
        raise PredictionValidationError(f"Field '{name}' cannot be empty or placeholder '{value}'.")
    return cleaned


def _require_tz_aware(name: str, dt: object) -> datetime:
    if not isinstance(dt, datetime):
        raise PredictionValidationError(f"Timestamp '{name}' must be a datetime, got {type(dt).__name__}.")
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise PredictionValidationError(f"Timestamp '{name}' must be timezone-aware (got naive {dt!r}).")
    return ensure_ist(dt)


def _validate_prob_triple(label: str, p_down: float, p_side: float, p_up: float) -> tuple[float, float, float]:
    vals = (p_down, p_side, p_up)
    names = ("DOWN", "SIDEWAYS", "UP")
    out: list[float] = []
    for n, v in zip(names, vals):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise PredictionValidationError(f"{label} {n} probability must be numeric, got {v!r}.")
        fv = float(v)
        if not math.isfinite(fv) or fv < 0.0 or fv > 1.0:
            raise PredictionValidationError(f"{label} {n} probability out of [0, 1] or non-finite: {fv!r}.")
        out.append(fv)
    total = sum(out)
    if abs(total - 1.0) > PROB_SUM_TOL:
        raise PredictionValidationError(
            f"{label} probabilities must sum to 1.0 within {PROB_SUM_TOL} (got {total:.8f}); silent renormalization forbidden."
        )
    return (out[0], out[1], out[2])


def validate_model_identity(identity: ModelIdentity) -> ModelIdentity:
    if identity.horizon not in HORIZON_CONFIGS:
        raise PredictionValidationError(f"Unsupported horizon '{identity.horizon}'. Expected one of {HORIZONS}.")
    prov = _require_non_placeholder("data_provenance", identity.data_provenance)
    if prov not in VALID_PROVENANCES:
        raise PredictionValidationError(f"Invalid data_provenance '{prov}'. Expected one of {VALID_PROVENANCES}.")
    return ModelIdentity(
        horizon=identity.horizon,
        model_version=_require_non_placeholder("model_version", identity.model_version),
        artifact_checksum=_require_non_placeholder("artifact_checksum", identity.artifact_checksum),
        feature_schema_version=_require_non_placeholder("feature_schema_version", identity.feature_schema_version),
        data_manifest_hash=_require_non_placeholder("data_manifest_hash", identity.data_manifest_hash),
        evaluation_protocol_version=_require_non_placeholder(
            "evaluation_protocol_version", identity.evaluation_protocol_version
        ),
        data_provenance=prov,
    )


def validate_prediction_record(rec: PredictionLogRecord) -> None:
    """Strictly validate every field of a PredictionLogRecord before SQLite insertion (never repairs bad data)."""
    if rec.horizon not in HORIZON_CONFIGS:
        raise PredictionValidationError(f"Unsupported horizon '{rec.horizon}'. Expected one of {HORIZONS}.")

    _require_non_placeholder("prediction_id", rec.prediction_id)
    _require_non_placeholder("model_version", rec.model_version)
    _require_non_placeholder("artifact_checksum", rec.artifact_checksum)
    _require_non_placeholder("feature_schema_version", rec.feature_schema_version)
    _require_non_placeholder("feature_hash", rec.feature_hash)
    _require_non_placeholder("evaluation_protocol_version", rec.evaluation_protocol_version)
    _require_non_placeholder("data_manifest_hash", rec.data_manifest_hash)
    _require_non_placeholder("provider", rec.provider)
    _require_non_placeholder("data_quality_status", rec.data_quality_status)
    _require_non_placeholder("skill_verdict", rec.skill_verdict)
    _require_non_placeholder("holding_interval", rec.holding_interval)

    prov = _require_non_placeholder("data_provenance", rec.data_provenance)
    if prov not in VALID_PROVENANCES:
        raise PredictionValidationError(f"Invalid data_provenance '{prov}'. Expected one of {VALID_PROVENANCES}.")

    dec_dt = _require_tz_aware("decision_time", rec.decision_time)
    ref_ev = _require_tz_aware("reference_event_time", rec.reference_event_time)
    ref_kn = _require_tz_aware("reference_known_at", rec.reference_known_at)
    src_ts = _require_tz_aware("source_observation_time", rec.source_observation_time)
    res_dt = _require_tz_aware("resolves_at", rec.resolves_at)

    if ref_ev > dec_dt:
        raise PredictionValidationError(
            f"Look-ahead violation: reference_event_time ({ref_ev.isoformat()}) > decision_time ({dec_dt.isoformat()})."
        )
    if ref_kn > dec_dt:
        raise PredictionValidationError(
            f"Look-ahead violation: reference_known_at ({ref_kn.isoformat()}) > decision_time ({dec_dt.isoformat()})."
        )
    if src_ts > dec_dt:
        raise PredictionValidationError(
            f"Look-ahead violation: source_observation_time ({src_ts.isoformat()}) > decision_time ({dec_dt.isoformat()})."
        )
    if res_dt <= dec_dt or res_dt <= ref_ev:
        raise PredictionValidationError(
            f"Target end resolves_at ({res_dt.isoformat()}) must be strictly after decision_time ({dec_dt.isoformat()}) "
            f"and reference_event_time ({ref_ev.isoformat()})."
        )

    if isinstance(rec.spot, bool) or not isinstance(rec.spot, (int, float)) or not math.isfinite(float(rec.spot)) or float(rec.spot) <= 0.0:
        raise PredictionValidationError(f"Spot reference price must be finite and > 0, got {rec.spot!r}.")
    if (
        isinstance(rec.flat_threshold_return, bool)
        or not isinstance(rec.flat_threshold_return, (int, float))
        or not math.isfinite(float(rec.flat_threshold_return))
        or float(rec.flat_threshold_return) <= 0.0
    ):
        raise PredictionValidationError(
            f"flat_threshold_return must be finite and > 0, got {rec.flat_threshold_return!r}."
        )

    _validate_prob_triple("Forecast", rec.prob_down, rec.prob_sideways, rec.prob_up)
    _validate_prob_triple("Train climatology", rec.train_clim_down, rec.train_clim_sideways, rec.train_clim_up)


def make_prediction_id(
    *,
    horizon: str,
    decision_time: datetime,
    model_identity: ModelIdentity,
) -> str:
    """Create a unique, deterministic prediction_id covering horizon, exact decision timestamp & model identity."""
    dec_utc = _require_tz_aware("decision_time", decision_time).astimezone(timezone.utc)
    ident = validate_model_identity(model_identity)
    material = json.dumps(
        {
            "horizon": horizon,
            "decision_time_utc": dec_utc.isoformat(),
            "model_identity": ident.to_dict(),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]
    stamp = dec_utc.strftime("%Y%m%dT%H%M%SZ")
    return f"pred-{horizon}-{stamp}-{digest}"


def canonical_target_end_time(
    horizon: str,
    reference_event_time: datetime,
    *,
    calendar: Optional["NSEExpiryCalendar"] = None,
) -> datetime:
    """
    Compute canonical target-end timestamp in IST.
    Intraday horizons advance by horizon minutes; daily horizons (`1d`, `3d`, `7d`) advance strictly
    by NSE trading sessions via `NSEExpiryCalendar.add_trading_days` (never calendar minutes).
    """
    if horizon not in HORIZON_CONFIGS:
        raise ValueError(f"Unsupported horizon '{horizon}'.")
    ref_ist = _require_tz_aware("reference_event_time", reference_event_time)
    spec = HORIZON_CONFIGS[horizon]
    if spec.is_intraday:
        return ref_ist + timedelta(minutes=max(1, spec.minutes))
    if calendar is None:
        raise ValueError(f"NSEExpiryCalendar is required to compute trading-day target end for daily horizon '{horizon}'.")
    target_date = calendar.add_trading_days(ref_ist.date(), spec.bars_ahead)
    return datetime(
        target_date.year,
        target_date.month,
        target_date.day,
        ref_ist.hour,
        ref_ist.minute,
        ref_ist.second,
        ref_ist.microsecond,
        tzinfo=IST,
    )


def _normalize_ts_series(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series, errors="coerce")
    if parsed.isna().any():
        return parsed
    if parsed.dt.tz is None:
        return parsed.dt.tz_localize(IST)
    return parsed.dt.tz_convert(IST)


def _row_has_valid_ohlc(row: pd.Series) -> bool:
    try:
        op = float(row["open"])
        hi = float(row["high"])
        lo = float(row["low"])
        cl = float(row["close"])
    except Exception:
        return False
    if not all(math.isfinite(x) and x > 0.0 for x in (op, hi, lo, cl)):
        return False
    if hi < lo or hi < min(op, cl) or lo > max(op, cl):
        return False
    return True


def _canonical_record_tuple(rec: PredictionLogRecord) -> dict[str, Any]:
    return {
        "prediction_id": rec.prediction_id.strip(),
        "horizon": rec.horizon,
        "decision_time": ensure_ist(rec.decision_time).isoformat(),
        "reference_event_time": ensure_ist(rec.reference_event_time).isoformat(),
        "reference_known_at": ensure_ist(rec.reference_known_at).isoformat(),
        "model_version": rec.model_version.strip(),
        "artifact_checksum": rec.artifact_checksum.strip(),
        "feature_schema_version": rec.feature_schema_version.strip(),
        "feature_hash": rec.feature_hash.strip(),
        "prob_down": float(rec.prob_down),
        "prob_sideways": float(rec.prob_sideways),
        "prob_up": float(rec.prob_up),
        "spot": float(rec.spot),
        "flat_threshold_return": float(rec.flat_threshold_return),
        "train_clim_down": float(rec.train_clim_down),
        "train_clim_sideways": float(rec.train_clim_sideways),
        "train_clim_up": float(rec.train_clim_up),
        "evaluation_protocol_version": rec.evaluation_protocol_version.strip(),
        "data_manifest_hash": rec.data_manifest_hash.strip(),
        "data_provenance": rec.data_provenance.strip(),
        "provider": rec.provider.strip(),
        "source_observation_time": ensure_ist(rec.source_observation_time).isoformat(),
        "data_quality_status": rec.data_quality_status.strip(),
        "skill_verdict": rec.skill_verdict.strip(),
        "holding_interval": rec.holding_interval.strip(),
        "resolves_at": ensure_ist(rec.resolves_at).isoformat(),
    }


def _diff_canonical(existing: sqlite3.Row, incoming: dict[str, Any]) -> list[str]:
    diffs: list[str] = []
    float_cols = {
        "prob_down",
        "prob_sideways",
        "prob_up",
        "spot",
        "flat_threshold_return",
        "train_clim_down",
        "train_clim_sideways",
        "train_clim_up",
    }
    ts_cols = {
        "decision_time",
        "reference_event_time",
        "reference_known_at",
        "source_observation_time",
        "resolves_at",
    }
    for k, inc_val in incoming.items():
        ex_val = existing[k]
        if k in float_cols:
            if abs(float(ex_val) - float(inc_val)) > 1e-9:
                diffs.append(k)
        elif k in ts_cols:
            if ensure_ist(datetime.fromisoformat(str(ex_val))) != ensure_ist(datetime.fromisoformat(str(inc_val))):
                diffs.append(k)
        else:
            if str(ex_val) != str(inc_val):
                diffs.append(k)
    return diffs


def _compute_overlap_metrics(
    decision_times: list[datetime],
    *,
    horizon: str,
) -> tuple[float, float, Optional[float]]:
    """
    Estimate conservative overlap-aware effective sample size and overlap factor.

    Assumptions:
    - Target forecast window duration equals `HORIZON_CONFIGS[horizon].minutes`.
    - For intraday horizons, spacing uses positive consecutive `decision_time` deltas within the same IST session.
    - For daily horizons, spacing uses positive consecutive `decision_time` deltas in trading-equivalent minutes (375 min/day).
    - `overlap_factor = max(1.0, window_minutes / median_spacing_minutes)`.
    - `n_eff = min(n / overlap_factor, n / bars_ahead)` (conservative minimum of cadence overlap and bar-horizon overlap).
    """
    n = len(decision_times)
    if n == 0:
        return 0.0, 1.0, None
    spec = HORIZON_CONFIGS[horizon]
    window_minutes = float(max(1, spec.minutes))
    bars_ahead = max(1, spec.bars_ahead)
    if n == 1:
        return round(1.0 / float(bars_ahead), 4), float(bars_ahead), None

    gaps_min: list[float] = []
    for i in range(1, n):
        t0 = decision_times[i - 1]
        t1 = decision_times[i]
        delta_s = (t1 - t0).total_seconds()
        if delta_s <= 0:
            continue
        if spec.is_intraday:
            if t0.date() == t1.date():
                gaps_min.append(delta_s / 60.0)
        else:
            # Approximate trading-day spacing: calendar days >= 1 -> scale 375 min per day
            days = delta_s / 86400.0
            gaps_min.append(days * 375.0)

    if not gaps_min:
        # All intraday forecasts landed across different sessions -> no intra-session cadence overlap
        overlap_factor = 1.0
        med_spacing: Optional[float] = None
    else:
        med_spacing = float(np.median(gaps_min))
        overlap_factor = max(1.0, window_minutes / max(med_spacing, 1e-6))

    n_eff_overlap = float(n) / overlap_factor
    n_eff_bars = float(n) / float(bars_ahead)
    n_eff = min(n_eff_overlap, n_eff_bars)
    return round(n_eff, 4), round(max(overlap_factor, float(bars_ahead)), 4), (
        round(med_spacing, 4) if med_spacing is not None else None
    )


class PredictionLogStore:
    """Append-only SQLite store enforcing strict validation, CHECK constraints, triggers & isolated live OOS."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path).expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _backup_db_file(self, from_version: int, to_version: int) -> Path:
        """Create a consistent SQLite backup before running any schema migration (never overwrites)."""
        ts = datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        base_name = f"{self.db_path.stem}.bak.v{from_version}_to_v{to_version}.{ts}"
        backup_path = self.db_path.parent / f"{base_name}.db"
        counter = 1
        while backup_path.exists():
            backup_path = self.db_path.parent / f"{base_name}_{counter}.db"
            counter += 1
        src = sqlite3.connect(str(self.db_path))
        dst = sqlite3.connect(str(backup_path))
        try:
            src.backup(dst)
        finally:
            dst.close()
            src.close()
        return backup_path

    def _init_schema(self) -> None:
        # Phase 27: Detect pre-existing DB version and create a safe backup BEFORE migrating.
        backup_path_str: Optional[str] = None
        needs_v2_migration = False
        is_new_db = not self.db_path.exists() or self.db_path.stat().st_size == 0
        from_version = 0

        if not is_new_db:
            with self._connect() as conn:
                from_version = int(conn.execute("PRAGMA user_version").fetchone()[0])
                has_pred = (
                    conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' AND name='predictions_log'"
                    ).fetchone()
                    is not None
                )
                has_out = (
                    conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' AND name='prediction_outcomes'"
                    ).fetchone()
                    is not None
                )
                if has_pred:
                    if from_version == 0:
                        from_version = 1
                    missing_seq = False
                    if has_out:
                        out_cols = {r["name"] for r in conn.execute("PRAGMA table_info(prediction_outcomes)").fetchall()}
                        missing_seq = "resolved_seq" not in out_cols
                    pred_cols = {r["name"] for r in conn.execute("PRAGMA table_info(predictions_log)").fetchall()}
                    missing_pred = _REQUIRED_PRED_COLUMNS - pred_cols
                    if missing_pred:
                        row_count = int(conn.execute("SELECT COUNT(*) FROM predictions_log").fetchone()[0])
                        if row_count > 0:
                            raise SchemaMigrationError(
                                f"Legacy predictions_log at {self.db_path} has {row_count} rows and lacks Phase 11.1 columns "
                                f"{sorted(missing_pred)}. Refusing to backfill fabricated metadata; archive legacy DB before continuing."
                            )
                    if (from_version < CURRENT_SCHEMA_VERSION or missing_seq) and not missing_pred:
                        needs_v2_migration = True

        if needs_v2_migration:
            backup_path_str = str(self._backup_db_file(from_version, CURRENT_SCHEMA_VERSION))

        with self._connect() as conn:
            existing_tbl = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='predictions_log'"
            ).fetchone()
            if existing_tbl is not None:
                cols = {r["name"] for r in conn.execute("PRAGMA table_info(predictions_log)").fetchall()}
                missing = _REQUIRED_PRED_COLUMNS - cols
                if missing:
                    row_count = int(conn.execute("SELECT COUNT(*) FROM predictions_log").fetchone()[0])
                    if row_count > 0:
                        raise SchemaMigrationError(
                            f"Legacy predictions_log at {self.db_path} has {row_count} rows and lacks Phase 11.1 columns "
                            f"{sorted(missing)}. Refusing to backfill fabricated metadata; archive legacy DB before continuing."
                        )
                    # Empty pre-Phase-11.1 schema can be replaced cleanly with zero data loss.
                    conn.executescript(
                        """
                        DROP TRIGGER IF EXISTS trg_predictions_log_no_update;
                        DROP TRIGGER IF EXISTS trg_predictions_log_no_delete;
                        DROP TABLE IF EXISTS prediction_outcome_revisions;
                        DROP TABLE IF EXISTS prediction_outcomes;
                        DROP TABLE IF EXISTS predictions_log;
                        """
                    )

            horizons_sql = ", ".join(f"'{h}'" for h in HORIZONS)
            provs_sql = ", ".join(f"'{p}'" for p in VALID_PROVENANCES)
            out_status_sql = ", ".join(f"'{s}'" for s in VALID_OUTCOME_STATUSES)
            bad_sql = ", ".join(f"'{x}'" for x in sorted(_FORBIDDEN_PLACEHOLDERS))

            conn.executescript(
                f"""
                CREATE TABLE IF NOT EXISTS predictions_log (
                    prediction_id TEXT PRIMARY KEY CHECK (length(trim(prediction_id)) > 0),
                    horizon TEXT NOT NULL CHECK (horizon IN ({horizons_sql})),
                    decision_time TEXT NOT NULL CHECK (length(trim(decision_time)) > 0),
                    reference_event_time TEXT NOT NULL CHECK (length(trim(reference_event_time)) > 0),
                    reference_known_at TEXT NOT NULL CHECK (length(trim(reference_known_at)) > 0),
                    model_version TEXT NOT NULL CHECK (lower(trim(model_version)) NOT IN ({bad_sql})),
                    artifact_checksum TEXT NOT NULL CHECK (lower(trim(artifact_checksum)) NOT IN ({bad_sql})),
                    feature_schema_version TEXT NOT NULL CHECK (lower(trim(feature_schema_version)) NOT IN ({bad_sql})),
                    feature_hash TEXT NOT NULL CHECK (lower(trim(feature_hash)) NOT IN ({bad_sql})),
                    prob_down REAL NOT NULL CHECK (prob_down >= 0.0 AND prob_down <= 1.0),
                    prob_sideways REAL NOT NULL CHECK (prob_sideways >= 0.0 AND prob_sideways <= 1.0),
                    prob_up REAL NOT NULL CHECK (prob_up >= 0.0 AND prob_up <= 1.0),
                    spot REAL NOT NULL CHECK (spot > 0.0),
                    flat_threshold_return REAL NOT NULL CHECK (flat_threshold_return > 0.0),
                    train_clim_down REAL NOT NULL CHECK (train_clim_down >= 0.0 AND train_clim_down <= 1.0),
                    train_clim_sideways REAL NOT NULL CHECK (train_clim_sideways >= 0.0 AND train_clim_sideways <= 1.0),
                    train_clim_up REAL NOT NULL CHECK (train_clim_up >= 0.0 AND train_clim_up <= 1.0),
                    evaluation_protocol_version TEXT NOT NULL CHECK (lower(trim(evaluation_protocol_version)) NOT IN ({bad_sql})),
                    data_manifest_hash TEXT NOT NULL CHECK (lower(trim(data_manifest_hash)) NOT IN ({bad_sql})),
                    data_provenance TEXT NOT NULL CHECK (data_provenance IN ({provs_sql})),
                    provider TEXT NOT NULL CHECK (lower(trim(provider)) NOT IN ({bad_sql})),
                    source_observation_time TEXT NOT NULL CHECK (length(trim(source_observation_time)) > 0),
                    data_quality_status TEXT NOT NULL CHECK (lower(trim(data_quality_status)) NOT IN ({bad_sql})),
                    skill_verdict TEXT NOT NULL CHECK (lower(trim(skill_verdict)) NOT IN ({bad_sql})),
                    holding_interval TEXT NOT NULL CHECK (lower(trim(holding_interval)) NOT IN ({bad_sql})),
                    resolves_at TEXT NOT NULL CHECK (length(trim(resolves_at)) > 0),
                    logged_at_utc TEXT NOT NULL CHECK (length(trim(logged_at_utc)) > 0),
                    CHECK (ABS((prob_down + prob_sideways + prob_up) - 1.0) <= {PROB_SUM_TOL}),
                    CHECK (ABS((train_clim_down + train_clim_sideways + train_clim_up) - 1.0) <= {PROB_SUM_TOL})
                );

                CREATE INDEX IF NOT EXISTS idx_pred_identity
                ON predictions_log (
                    horizon, model_version, artifact_checksum, feature_schema_version,
                    data_manifest_hash, evaluation_protocol_version, data_provenance, decision_time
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
                    status TEXT NOT NULL CHECK (status IN ({out_status_sql})),
                    realized_return REAL,
                    y_dir INTEGER CHECK (y_dir IS NULL OR y_dir IN (-1, 0, 1)),
                    reference_price_used REAL CHECK (reference_price_used IS NULL OR reference_price_used > 0.0),
                    target_event_time TEXT,
                    target_known_at TEXT,
                    target_close_price REAL CHECK (target_close_price IS NULL OR target_close_price > 0.0),
                    resolved_at_utc TEXT NOT NULL CHECK (length(trim(resolved_at_utc)) > 0),
                    resolved_seq INTEGER,
                    revision INTEGER NOT NULL DEFAULT 1 CHECK (revision >= 1),
                    reason TEXT,
                    FOREIGN KEY (prediction_id) REFERENCES predictions_log(prediction_id),
                    CHECK (
                        (
                            status = 'RESOLVED'
                            AND realized_return IS NOT NULL
                            AND y_dir IS NOT NULL
                            AND reference_price_used IS NOT NULL
                            AND target_event_time IS NOT NULL
                            AND target_known_at IS NOT NULL
                            AND target_close_price IS NOT NULL
                        )
                        OR
                        (
                            status != 'RESOLVED'
                            AND realized_return IS NULL
                            AND y_dir IS NULL
                            AND target_close_price IS NULL
                        )
                    )
                );

                CREATE TRIGGER IF NOT EXISTS trg_prediction_outcomes_no_update
                BEFORE UPDATE ON prediction_outcomes
                BEGIN
                    SELECT RAISE(ABORT, 'prediction_outcomes is immutable: use prediction_outcome_revisions for corrections');
                END;

                CREATE TRIGGER IF NOT EXISTS trg_prediction_outcomes_no_delete
                BEFORE DELETE ON prediction_outcomes
                BEGIN
                    SELECT RAISE(ABORT, 'prediction_outcomes is immutable: DELETE forbidden');
                END;

                CREATE TABLE IF NOT EXISTS prediction_outcome_revisions (
                    revision_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prediction_id TEXT NOT NULL,
                    prior_status TEXT NOT NULL CHECK (prior_status IN ({out_status_sql})),
                    new_status TEXT NOT NULL CHECK (new_status IN ({out_status_sql})),
                    prior_realized_return REAL,
                    new_realized_return REAL,
                    prior_y_dir INTEGER CHECK (prior_y_dir IS NULL OR prior_y_dir IN (-1, 0, 1)),
                    new_y_dir INTEGER CHECK (new_y_dir IS NULL OR new_y_dir IN (-1, 0, 1)),
                    target_event_time TEXT,
                    target_known_at TEXT,
                    reference_price_used REAL CHECK (reference_price_used IS NULL OR reference_price_used > 0.0),
                    target_close_price REAL CHECK (target_close_price IS NULL OR target_close_price > 0.0),
                    correction_reason TEXT NOT NULL CHECK (length(trim(correction_reason)) > 0),
                    revised_at_utc TEXT NOT NULL CHECK (length(trim(revised_at_utc)) > 0),
                    FOREIGN KEY (prediction_id) REFERENCES prediction_outcomes(prediction_id)
                );

                CREATE TRIGGER IF NOT EXISTS trg_outcome_revisions_no_update
                BEFORE UPDATE ON prediction_outcome_revisions
                BEGIN
                    SELECT RAISE(ABORT, 'prediction_outcome_revisions is append-only: UPDATE forbidden');
                END;

                CREATE TRIGGER IF NOT EXISTS trg_outcome_revisions_no_delete
                BEFORE DELETE ON prediction_outcome_revisions
                BEGIN
                    SELECT RAISE(ABORT, 'prediction_outcome_revisions is append-only: DELETE forbidden');
                END;

                CREATE TABLE IF NOT EXISTS live_oos_checkpoint_results (
                    model_identity_fingerprint TEXT NOT NULL,
                    checkpoint_n INTEGER NOT NULL CHECK (checkpoint_n > 0),
                    horizon TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    artifact_checksum TEXT NOT NULL,
                    feature_schema_version TEXT NOT NULL,
                    data_manifest_hash TEXT NOT NULL,
                    evaluation_protocol_version TEXT NOT NULL,
                    data_provenance TEXT NOT NULL,
                    prefix_prediction_ids_sha256 TEXT NOT NULL,
                    n_prefix INTEGER NOT NULL,
                    n_eff REAL NOT NULL,
                    alpha_sequential REAL NOT NULL,
                    n_boot_used INTEGER NOT NULL,
                    bss REAL NOT NULL,
                    bss_ci_low REAL NOT NULL,
                    bss_ci_high REAL NOT NULL,
                    passed INTEGER NOT NULL CHECK (passed IN (0, 1)),
                    evaluated_at_utc TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    PRIMARY KEY (model_identity_fingerprint, checkpoint_n)
                );

                CREATE TRIGGER IF NOT EXISTS trg_cp_results_no_update
                BEFORE UPDATE ON live_oos_checkpoint_results
                BEGIN
                    SELECT RAISE(ABORT, 'live_oos_checkpoint_results is append-only: UPDATE forbidden');
                END;

                CREATE TRIGGER IF NOT EXISTS trg_cp_results_no_delete
                BEFORE DELETE ON live_oos_checkpoint_results
                BEGIN
                    SELECT RAISE(ABORT, 'live_oos_checkpoint_results is append-only: DELETE forbidden');
                END;

                CREATE TABLE IF NOT EXISTS prefix_integrity_alert (
                    alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_identity_fingerprint TEXT NOT NULL,
                    checkpoint_n INTEGER NOT NULL,
                    expected_prefix_sha256 TEXT NOT NULL,
                    observed_prefix_sha256 TEXT NOT NULL,
                    detected_at_utc TEXT NOT NULL,
                    note TEXT NOT NULL
                );

                CREATE TRIGGER IF NOT EXISTS trg_prefix_alert_no_update
                BEFORE UPDATE ON prefix_integrity_alert
                BEGIN
                    SELECT RAISE(ABORT, 'prefix_integrity_alert is append-only: UPDATE forbidden');
                END;

                CREATE TRIGGER IF NOT EXISTS trg_prefix_alert_no_delete
                BEFORE DELETE ON prefix_integrity_alert
                BEGIN
                    SELECT RAISE(ABORT, 'prefix_integrity_alert is append-only: DELETE forbidden');
                END;

                CREATE TABLE IF NOT EXISTS live_oos_revocations (
                    revocation_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_identity_fingerprint TEXT NOT NULL,
                    artifact_checksum TEXT NOT NULL,
                    horizon TEXT NOT NULL,
                    after_checkpoint_n INTEGER NOT NULL,
                    rolling_n INTEGER NOT NULL,
                    rolling_bss REAL NOT NULL,
                    rolling_bss_ci_high REAL NOT NULL,
                    reason TEXT NOT NULL,
                    revoked_at_utc TEXT NOT NULL
                );

                CREATE TRIGGER IF NOT EXISTS trg_revocations_no_update
                BEFORE UPDATE ON live_oos_revocations
                BEGIN
                    SELECT RAISE(ABORT, 'live_oos_revocations is append-only: UPDATE forbidden');
                END;

                CREATE TRIGGER IF NOT EXISTS trg_revocations_no_delete
                BEFORE DELETE ON live_oos_revocations
                BEGIN
                    SELECT RAISE(ABORT, 'live_oos_revocations is append-only: DELETE forbidden');
                END;

                CREATE TABLE IF NOT EXISTS prediction_ops_log (
                    op_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    op_type TEXT NOT NULL CHECK (op_type IN ('COLLECT', 'RESOLVE')),
                    started_at_utc TEXT NOT NULL CHECK (length(trim(started_at_utc)) > 0),
                    finished_at_utc TEXT NOT NULL CHECK (length(trim(finished_at_utc)) > 0),
                    status TEXT NOT NULL CHECK (status IN ('OK', 'PARTIAL', 'ERROR')),
                    counts_json TEXT NOT NULL,
                    error_message TEXT
                );

                CREATE TRIGGER IF NOT EXISTS trg_ops_log_no_update
                BEFORE UPDATE ON prediction_ops_log
                BEGIN
                    SELECT RAISE(ABORT, 'prediction_ops_log is append-only: UPDATE forbidden');
                END;

                CREATE TRIGGER IF NOT EXISTS trg_ops_log_no_delete
                BEFORE DELETE ON prediction_ops_log
                BEGIN
                    SELECT RAISE(ABORT, 'prediction_ops_log is append-only: DELETE forbidden');
                END;

                CREATE TABLE IF NOT EXISTS schema_migrations (
                    migration_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    from_version INTEGER NOT NULL,
                    to_version INTEGER NOT NULL,
                    backup_path TEXT,
                    applied_at_utc TEXT NOT NULL,
                    note TEXT NOT NULL
                );
                """
            )

            # Phase 27: Versioned v1 -> v2 migration adding resolved_seq backfilled strictly in rowid (insertion) order.
            out_cols_now = {r["name"] for r in conn.execute("PRAGMA table_info(prediction_outcomes)").fetchall()}
            did_backfill = False
            if "resolved_seq" not in out_cols_now:
                conn.execute("ALTER TABLE prediction_outcomes ADD COLUMN resolved_seq INTEGER")
                did_backfill = True
            null_rows = conn.execute(
                "SELECT rowid, prediction_id FROM prediction_outcomes WHERE resolved_seq IS NULL ORDER BY rowid ASC"
            ).fetchall()
            if null_rows:
                next_seq = int(
                    conn.execute("SELECT COALESCE(MAX(resolved_seq), 0) + 1 FROM prediction_outcomes").fetchone()[0]
                )
                conn.execute("DROP TRIGGER IF EXISTS trg_prediction_outcomes_no_update")
                try:
                    for offset, r in enumerate(null_rows):
                        conn.execute(
                            "UPDATE prediction_outcomes SET resolved_seq = ? WHERE rowid = ?",
                            (next_seq + offset, int(r["rowid"])),
                        )
                finally:
                    conn.execute(
                        """
                        CREATE TRIGGER IF NOT EXISTS trg_prediction_outcomes_no_update
                        BEFORE UPDATE ON prediction_outcomes
                        BEGIN
                            SELECT RAISE(ABORT, 'prediction_outcomes is immutable: use prediction_outcome_revisions for corrections');
                        END
                        """
                    )
                did_backfill = True

            current_user_ver = int(conn.execute("PRAGMA user_version").fetchone()[0])
            if needs_v2_migration or did_backfill or current_user_ver < CURRENT_SCHEMA_VERSION:
                conn.execute(f"PRAGMA user_version = {CURRENT_SCHEMA_VERSION}")
                note = (
                    "Initial v2 schema creation."
                    if is_new_db
                    else f"Migrated schema v{from_version} -> v{CURRENT_SCHEMA_VERSION}; backfilled {len(null_rows)} resolved_seq rows in insertion order."
                )
                conn.execute(
                    """
                    INSERT INTO schema_migrations (from_version, to_version, backup_path, applied_at_utc, note)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        int(from_version),
                        int(CURRENT_SCHEMA_VERSION),
                        backup_path_str,
                        datetime.now(tz=timezone.utc).isoformat(),
                        note,
                    ),
                )

    def record_op(
        self,
        *,
        op_type: str,
        status: str,
        counts: dict[str, Any],
        started_at_utc: str,
        error_message: Optional[str] = None,
    ) -> None:
        finished_at_utc = datetime.now(tz=timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO prediction_ops_log (
                    op_type, started_at_utc, finished_at_utc, status, counts_json, error_message
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    op_type,
                    started_at_utc,
                    finished_at_utc,
                    status,
                    json.dumps(counts, sort_keys=True),
                    error_message,
                ),
            )

    def log_prediction(self, rec: PredictionLogRecord) -> str:
        """
        Validate and idempotently insert a prediction record.
        Returns 'INSERTED' or 'DUPLICATE_IDEMPOTENT'.
        Raises PredictionConflictError if prediction_id exists with differing forecast contents.
        """
        validate_prediction_record(rec)
        canon = _canonical_record_tuple(rec)
        now_utc = datetime.now(tz=timezone.utc).isoformat()

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM predictions_log WHERE prediction_id = ?",
                (canon["prediction_id"],),
            ).fetchone()
            if existing is not None:
                diffs = _diff_canonical(existing, canon)
                if diffs:
                    raise PredictionConflictError(
                        f"ID_PAYLOAD_CONFLICT: prediction_id '{canon['prediction_id']}' already exists with differing fields: {diffs}."
                    )
                return "DUPLICATE_IDEMPOTENT"

            conn.execute(
                """
                INSERT INTO predictions_log (
                    prediction_id, horizon, decision_time, reference_event_time, reference_known_at,
                    model_version, artifact_checksum, feature_schema_version, feature_hash,
                    prob_down, prob_sideways, prob_up, spot, flat_threshold_return,
                    train_clim_down, train_clim_sideways, train_clim_up,
                    evaluation_protocol_version, data_manifest_hash,
                    data_provenance, provider, source_observation_time, data_quality_status,
                    skill_verdict, holding_interval, resolves_at, logged_at_utc
                ) VALUES (
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?
                )
                """,
                (
                    canon["prediction_id"],
                    canon["horizon"],
                    canon["decision_time"],
                    canon["reference_event_time"],
                    canon["reference_known_at"],
                    canon["model_version"],
                    canon["artifact_checksum"],
                    canon["feature_schema_version"],
                    canon["feature_hash"],
                    canon["prob_down"],
                    canon["prob_sideways"],
                    canon["prob_up"],
                    canon["spot"],
                    canon["flat_threshold_return"],
                    canon["train_clim_down"],
                    canon["train_clim_sideways"],
                    canon["train_clim_up"],
                    canon["evaluation_protocol_version"],
                    canon["data_manifest_hash"],
                    canon["data_provenance"],
                    canon["provider"],
                    canon["source_observation_time"],
                    canon["data_quality_status"],
                    canon["skill_verdict"],
                    canon["holding_interval"],
                    canon["resolves_at"],
                    now_utc,
                ),
            )
            return "INSERTED"

    def record_outcome_revision(
        self,
        *,
        prediction_id: str,
        new_status: str,
        correction_reason: str,
        new_realized_return: Optional[float] = None,
        new_y_dir: Optional[int] = None,
        target_event_time: Optional[datetime] = None,
        target_known_at: Optional[datetime] = None,
        reference_price_used: Optional[float] = None,
        target_close_price: Optional[float] = None,
    ) -> None:
        """Append an auditable correction record without mutating the original outcome row."""
        if new_status not in VALID_OUTCOME_STATUSES:
            raise PredictionValidationError(f"Invalid outcome status '{new_status}'.")
        reason = _require_non_placeholder("correction_reason", correction_reason)
        now_utc = datetime.now(tz=timezone.utc).isoformat()
        with self._connect() as conn:
            prior = conn.execute(
                "SELECT * FROM prediction_outcomes WHERE prediction_id = ?",
                (prediction_id,),
            ).fetchone()
            if prior is None:
                raise KeyError(f"No original outcome exists for prediction_id='{prediction_id}'.")
            conn.execute(
                """
                INSERT INTO prediction_outcome_revisions (
                    prediction_id, prior_status, new_status, prior_realized_return, new_realized_return,
                    prior_y_dir, new_y_dir, target_event_time, target_known_at,
                    reference_price_used, target_close_price, correction_reason, revised_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    prediction_id,
                    prior["status"],
                    new_status,
                    prior["realized_return"],
                    new_realized_return,
                    prior["y_dir"],
                    new_y_dir,
                    ensure_ist(target_event_time).isoformat() if target_event_time else None,
                    ensure_ist(target_known_at).isoformat() if target_known_at else None,
                    reference_price_used,
                    target_close_price,
                    reason,
                    now_utc,
                ),
            )

    def list_predictions(self, horizon: Optional[str] = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if horizon:
                rows = conn.execute(
                    "SELECT * FROM predictions_log WHERE horizon = ? ORDER BY decision_time ASC",
                    (horizon,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM predictions_log ORDER BY decision_time ASC").fetchall()
            return [dict(r) for r in rows]

    def _prepare_bar_frame(self, df: pd.DataFrame) -> tuple[pd.DataFrame, set[pd.Timestamp], bool]:
        required = {"event_time", "known_at", "open", "high", "low", "close"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Bar frame missing required columns for outcome resolution: {sorted(missing)}")
        work = df.copy()
        work["_ev_ist"] = _normalize_ts_series(work["event_time"])
        work["_kn_ist"] = _normalize_ts_series(work["known_at"])
        bad_ts = work["_ev_ist"].isna() | work["_kn_ist"].isna()
        if bad_ts.any():
            work = work.loc[~bad_ts].copy()
        if work.empty:
            return work, set(), False

        dup_mask = work["_ev_ist"].duplicated(keep=False)
        dup_timestamps = set(work.loc[dup_mask, "_ev_ist"].tolist())
        was_out_of_order = bool(not work["_ev_ist"].is_monotonic_increasing)
        work = work.sort_values("_ev_ist", kind="mergesort").reset_index(drop=True)
        work["_valid_ohlc"] = [_row_has_valid_ohlc(work.iloc[i]) for i in range(len(work))]
        return work, dup_timestamps, was_out_of_order

    def _insert_outcome(
        self,
        conn: sqlite3.Connection,
        *,
        prediction_id: str,
        status: str,
        now_utc: str,
        realized_return: Optional[float] = None,
        y_dir: Optional[int] = None,
        reference_price_used: Optional[float] = None,
        target_event_time: Optional[datetime] = None,
        target_known_at: Optional[datetime] = None,
        target_close_price: Optional[float] = None,
        reason: Optional[str] = None,
    ) -> None:
        next_seq_row = conn.execute("SELECT COALESCE(MAX(resolved_seq), 0) + 1 FROM prediction_outcomes").fetchone()
        next_seq = int(next_seq_row[0]) if next_seq_row is not None else 1
        conn.execute(
            """
            INSERT INTO prediction_outcomes (
                prediction_id, status, realized_return, y_dir, reference_price_used,
                target_event_time, target_known_at, target_close_price,
                resolved_at_utc, resolved_seq, revision, reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
            """,
            (
                prediction_id,
                status,
                round(float(realized_return), 8) if realized_return is not None else None,
                int(y_dir) if y_dir is not None else None,
                float(reference_price_used) if reference_price_used is not None else None,
                ensure_ist(target_event_time).isoformat() if target_event_time is not None else None,
                ensure_ist(target_known_at).isoformat() if target_known_at is not None else None,
                float(target_close_price) if target_close_price is not None else None,
                now_utc,
                next_seq,
                reason,
            ),
        )

    def resolve_outcomes(
        self,
        bars_by_interval: dict[str, pd.DataFrame],
        *,
        as_of: Optional[datetime] = None,
        calendar: Optional["NSEExpiryCalendar"] = None,
    ) -> dict[str, Any]:
        """
        Idempotently resolve matured predictions using strict PIT & exact alignment semantics:
        - Exact `reference_event_time` match only (no 60s nearest-timestamp fallback).
        - Rejects duplicate timestamps, invalid OHLC, and delayed `reference_known_at > decision_time`.
        - Never resolves targets whose `event_time` or `known_at` exceeds `as_of`.
        - Daily horizons (`1d`, `3d`, `7d`) resolve strictly by `NSEExpiryCalendar` trading sessions.
        - Preserves stored prediction reference `spot` when computing forward returns.
        """
        started_utc = datetime.now(tz=timezone.utc).isoformat()
        cutoff = ensure_ist(as_of) if as_of is not None else datetime.now(tz=IST)
        counts: dict[str, Any] = {
            "resolved": 0,
            "skipped_session_boundary": 0,
            "skipped_ambiguous": 0,
            "skipped_missing_reference": 0,
            "skipped_incomplete_window": 0,
            "skipped_delayed_known_at": 0,
            "skipped_invalid_data": 0,
            "skipped_already_resolved": 0,
            "pending": 0,
        }

        try:
            prepared: dict[str, tuple[pd.DataFrame, set[pd.Timestamp], bool]] = {}
            for iv, df in bars_by_interval.items():
                if df is not None and not df.empty:
                    prepared[iv] = self._prepare_bar_frame(df)

            with self._connect() as conn:
                existing_ids = {
                    r["prediction_id"]
                    for r in conn.execute("SELECT prediction_id FROM prediction_outcomes").fetchall()
                }
                preds = conn.execute("SELECT * FROM predictions_log ORDER BY decision_time ASC").fetchall()
                now_utc = datetime.now(tz=timezone.utc).isoformat()

                for p in preds:
                    pid = str(p["prediction_id"])
                    if pid in existing_ids:
                        counts["skipped_already_resolved"] += 1
                        continue

                    res_dt = ensure_ist(datetime.fromisoformat(p["resolves_at"]))
                    if res_dt > cutoff:
                        counts["pending"] += 1
                        continue

                    h = str(p["horizon"])
                    spec = HORIZON_CONFIGS[h]
                    pack = prepared.get(spec.bar_interval)
                    if pack is None or pack[0].empty:
                        counts["pending"] += 1
                        continue
                    work, dup_ts, _ = pack

                    dec_dt = ensure_ist(datetime.fromisoformat(p["decision_time"]))
                    ref_ev = ensure_ist(datetime.fromisoformat(p["reference_event_time"]))
                    ref_ts_pd = pd.Timestamp(ref_ev)
                    max_ev = work["_ev_ist"].iloc[-1].to_pydatetime()

                    ref_matches = work.loc[work["_ev_ist"] == ref_ts_pd]
                    if len(ref_matches) > 1 or ref_ts_pd in dup_ts:
                        self._insert_outcome(
                            conn,
                            prediction_id=pid,
                            status="SKIPPED_AMBIGUOUS",
                            now_utc=now_utc,
                            reference_price_used=float(p["spot"]),
                            reason=f"Multiple duplicate candles at reference_event_time={ref_ev.isoformat()}.",
                        )
                        counts["skipped_ambiguous"] += 1
                        continue
                    if ref_matches.empty:
                        if max_ev > res_dt:
                            self._insert_outcome(
                                conn,
                                prediction_id=pid,
                                status="SKIPPED_MISSING_REFERENCE",
                                now_utc=now_utc,
                                reference_price_used=float(p["spot"]),
                                reason=f"Exact reference_event_time={ref_ev.isoformat()} missing from {spec.bar_interval} bars.",
                            )
                            counts["skipped_missing_reference"] += 1
                        else:
                            counts["pending"] += 1
                        continue

                    ref_idx = int(ref_matches.index[0])
                    ref_row = ref_matches.iloc[0]
                    if not bool(ref_row["_valid_ohlc"]):
                        self._insert_outcome(
                            conn,
                            prediction_id=pid,
                            status="SKIPPED_INVALID_DATA",
                            now_utc=now_utc,
                            reference_price_used=float(p["spot"]),
                            reason="Reference candle failed OHLC validity checks.",
                        )
                        counts["skipped_invalid_data"] += 1
                        continue

                    ref_kn_obs = ref_row["_kn_ist"].to_pydatetime()
                    if ref_kn_obs > dec_dt:
                        self._insert_outcome(
                            conn,
                            prediction_id=pid,
                            status="SKIPPED_DELAYED_KNOWN_AT",
                            now_utc=now_utc,
                            reference_price_used=float(p["spot"]),
                            reason=(
                                f"Reference candle known_at={ref_kn_obs.isoformat()} exceeded "
                                f"decision_time={dec_dt.isoformat()}."
                            ),
                        )
                        counts["skipped_delayed_known_at"] += 1
                        continue

                    if spec.is_intraday:
                        target_idx = ref_idx + spec.bars_ahead
                        available_after = work.iloc[ref_idx + 1 : min(len(work), target_idx + 1)]
                        if not available_after.empty:
                            ref_date = ref_ev.date()
                            crossed = any(ts.to_pydatetime().date() != ref_date for ts in available_after["_ev_ist"])
                            if crossed:
                                self._insert_outcome(
                                    conn,
                                    prediction_id=pid,
                                    status="SKIPPED_SESSION_BOUNDARY",
                                    now_utc=now_utc,
                                    reference_price_used=float(p["spot"]),
                                    reason="Intraday target window crosses IST session boundary.",
                                )
                                counts["skipped_session_boundary"] += 1
                                continue

                        if target_idx >= len(work):
                            counts["pending"] += 1
                            continue

                        window_slice = work.iloc[ref_idx : target_idx + 1]
                        if any(ts in dup_ts for ts in window_slice["_ev_ist"]):
                            self._insert_outcome(
                                conn,
                                prediction_id=pid,
                                status="SKIPPED_AMBIGUOUS",
                                now_utc=now_utc,
                                reference_price_used=float(p["spot"]),
                                reason="Duplicate candle timestamps inside intraday target window.",
                            )
                            counts["skipped_ambiguous"] += 1
                            continue
                        if not bool(window_slice["_valid_ohlc"].all()):
                            self._insert_outcome(
                                conn,
                                prediction_id=pid,
                                status="SKIPPED_INVALID_DATA",
                                now_utc=now_utc,
                                reference_price_used=float(p["spot"]),
                                reason="Invalid OHLC row encountered inside intraday target window.",
                            )
                            counts["skipped_invalid_data"] += 1
                            continue

                        target_row = work.iloc[target_idx]
                        target_ev = target_row["_ev_ist"].to_pydatetime()
                        target_kn = target_row["_kn_ist"].to_pydatetime()

                        # Verify bar spacing matches canonical horizon duration (catches missing intermediate bars)
                        expected_elapsed_min = float(spec.minutes)
                        actual_elapsed_min = (target_ev - ref_ev).total_seconds() / 60.0
                        if abs(actual_elapsed_min - expected_elapsed_min) > 1e-6:
                            self._insert_outcome(
                                conn,
                                prediction_id=pid,
                                status="SKIPPED_INCOMPLETE_WINDOW",
                                now_utc=now_utc,
                                reference_price_used=float(p["spot"]),
                                target_event_time=target_ev,
                                target_known_at=target_kn,
                                reason=(
                                    f"Irregular intraday spacing: expected {expected_elapsed_min:.1f}m, "
                                    f"got {actual_elapsed_min:.1f}m (missing intermediate candle)."
                                ),
                            )
                            counts["skipped_incomplete_window"] += 1
                            continue
                    else:
                        if calendar is None:
                            raise ValueError(
                                f"NSEExpiryCalendar is required to resolve daily horizon '{h}' (prediction_id={pid})."
                            )
                        expected_target_date = calendar.add_trading_days(ref_ev.date(), spec.bars_ahead)
                        day_matches = work.loc[
                            (work["_ev_ist"].dt.date == expected_target_date) & (work["_ev_ist"] > ref_ts_pd)
                        ]
                        if len(day_matches) > 1:
                            self._insert_outcome(
                                conn,
                                prediction_id=pid,
                                status="SKIPPED_AMBIGUOUS",
                                now_utc=now_utc,
                                reference_price_used=float(p["spot"]),
                                reason=f"Multiple daily bars found on target trading session {expected_target_date.isoformat()}.",
                            )
                            counts["skipped_ambiguous"] += 1
                            continue
                        if day_matches.empty:
                            if max_ev.date() > expected_target_date:
                                self._insert_outcome(
                                    conn,
                                    prediction_id=pid,
                                    status="SKIPPED_INCOMPLETE_WINDOW",
                                    now_utc=now_utc,
                                    reference_price_used=float(p["spot"]),
                                    reason=f"Target trading session {expected_target_date.isoformat()} missing from daily bars.",
                                )
                                counts["skipped_incomplete_window"] += 1
                            else:
                                counts["pending"] += 1
                            continue
                        target_row = day_matches.iloc[0]
                        target_ev = target_row["_ev_ist"].to_pydatetime()
                        target_kn = target_row["_kn_ist"].to_pydatetime()
                        if pd.Timestamp(target_ev) in dup_ts:
                            self._insert_outcome(
                                conn,
                                prediction_id=pid,
                                status="SKIPPED_AMBIGUOUS",
                                now_utc=now_utc,
                                reference_price_used=float(p["spot"]),
                                reason=f"Duplicate daily bar timestamp {target_ev.isoformat()}.",
                            )
                            counts["skipped_ambiguous"] += 1
                            continue
                        if not bool(target_row["_valid_ohlc"]):
                            self._insert_outcome(
                                conn,
                                prediction_id=pid,
                                status="SKIPPED_INVALID_DATA",
                                now_utc=now_utc,
                                reference_price_used=float(p["spot"]),
                                reason=f"Target daily bar {expected_target_date.isoformat()} failed OHLC validation.",
                            )
                            counts["skipped_invalid_data"] += 1
                            continue

                    # Target observation must actually be available at or before `as_of`
                    if target_ev > cutoff or target_kn > cutoff:
                        counts["pending"] += 1
                        continue

                    ref_spot = float(p["spot"])
                    target_close = float(target_row["close"])
                    if not (math.isfinite(ref_spot) and ref_spot > 0.0 and math.isfinite(target_close) and target_close > 0.0):
                        self._insert_outcome(
                            conn,
                            prediction_id=pid,
                            status="SKIPPED_INVALID_DATA",
                            now_utc=now_utc,
                            reference_price_used=ref_spot if ref_spot > 0 else None,
                            reason="Non-finite or non-positive reference spot or target close.",
                        )
                        counts["skipped_invalid_data"] += 1
                        continue

                    fwd_ret = (target_close / ref_spot) - 1.0
                    thr = float(p["flat_threshold_return"])
                    y_dir = 1 if fwd_ret > thr else (-1 if fwd_ret < -thr else 0)
                    self._insert_outcome(
                        conn,
                        prediction_id=pid,
                        status="RESOLVED",
                        realized_return=fwd_ret,
                        y_dir=y_dir,
                        reference_price_used=ref_spot,
                        target_event_time=target_ev,
                        target_known_at=target_kn,
                        target_close_price=target_close,
                        now_utc=now_utc,
                        reason=None,
                    )
                    counts["resolved"] += 1

            self.record_op(op_type="RESOLVE", status="OK", counts=counts, started_at_utc=started_utc)
            return counts
        except Exception as exc:
            self.record_op(
                op_type="RESOLVE",
                status="ERROR",
                counts=counts,
                started_at_utc=started_utc,
                error_message=str(exc),
            )
            raise

    def compute_live_oos(
        self,
        identity: ModelIdentity,
        *,
        protocol: Optional[EvalProtocol] = None,
        as_of: Optional[datetime] = None,
        rolling_window_days: int = DEFAULT_ROLLING_WINDOW_DAYS,
        max_staleness_hours: float = DEFAULT_MAX_STALENESS_HOURS,
        min_live_samples: int = LIVE_OOS_MIN_SAMPLES,
        min_eff_samples: int = DEFAULT_LIVE_OOS_MIN_EFF_SAMPLES,
        n_candidates_tried: Optional[int] = None,
        sequential_checkpoints: tuple[int, ...] = LIVE_OOS_CHECKPOINTS,
        n_boot_override: Optional[int] = None,
    ) -> dict[str, Any]:
        """
        Compute isolated rolling live OOS BSS strictly for the exact `ModelIdentity` under Protocol v1.2.0:
        - Excludes `SYNTHETIC_DEMO` from production eligibility unconditionally.
        - Isolates `REPLAY` and `AUTHORIZED_HISTORICAL` into non-production scopes (`live_oos_eligible=False`).
        - Uses only observations strictly before `as_of` (`decision_time < as_of` and `target_known_at <= as_of`).
        - Applies registry-corrected Bonferroni alpha divided by `len(sequential_checkpoints)` and
          resolution-scaled draws `min(100k, max(1000, ceil(20/alpha_seq)))`.
        - Only exact checkpoint evaluations (`n_live in {250, 500, 1000}`) may set `live_oos_eligible=True`;
          between checkpoints reports `status='PROVISIONAL'` and `provisional=True`.
        """
        ident = validate_model_identity(identity)
        proto = protocol or load_eval_protocol()
        cutoff = ensure_ist(as_of) if as_of is not None else datetime.now(tz=IST)
        window_start = cutoff - timedelta(days=int(rolling_window_days))
        req_live = max(LIVE_OOS_MIN_SAMPLES, int(min_live_samples))
        req_eff = max(1, int(min_eff_samples))
        n_cand = max(1, int(n_candidates_tried)) if n_candidates_tried is not None else 1
        checkpoints = tuple(sorted({int(c) for c in sequential_checkpoints if int(c) > 0})) or LIVE_OOS_CHECKPOINTS
        alpha_bonf = proto.alpha_family / n_cand
        alpha_seq = alpha_bonf / len(checkpoints)

        if ident.data_provenance == "LIVE":
            eval_scope = "PRODUCTION_LIVE"
        elif ident.data_provenance == "REPLAY":
            eval_scope = "RESEARCH_REPLAY"
        elif ident.data_provenance == "AUTHORIZED_HISTORICAL":
            eval_scope = "HISTORICAL_EVAL"
        else:
            eval_scope = "SYNTHETIC_DEMO_EXCLUDED"

        excluded_breakdown = {
            "identity_mismatch": 0,
            "provenance_excluded": 0,
            "outside_rolling_window": 0,
            "unresolved_or_skipped": 0,
            "non_causal_cutoff": 0,
        }
        eligible_rows: list[sqlite3.Row] = []
        all_resolved_rows: list[sqlite3.Row] = []

        with self._connect() as conn:
            all_rows = conn.execute(
                """
                SELECT p.*,
                       o.status AS outcome_status,
                       o.realized_return,
                       o.y_dir,
                       o.target_event_time,
                       o.target_known_at, o.resolved_seq
                FROM predictions_log p
                LEFT JOIN prediction_outcomes o ON p.prediction_id = o.prediction_id
                WHERE p.horizon = ?
                ORDER BY p.decision_time ASC
                """,
                (ident.horizon,),
            ).fetchall()

        for r in all_rows:
            if (
                r["model_version"] != ident.model_version
                or r["artifact_checksum"] != ident.artifact_checksum
                or r["feature_schema_version"] != ident.feature_schema_version
                or r["data_manifest_hash"] != ident.data_manifest_hash
                or r["evaluation_protocol_version"] != ident.evaluation_protocol_version
            ):
                excluded_breakdown["identity_mismatch"] += 1
                continue
            if r["data_provenance"] != ident.data_provenance:
                excluded_breakdown["provenance_excluded"] += 1
                continue
            if r["outcome_status"] != "RESOLVED" or r["y_dir"] is None or r["target_event_time"] is None or r["target_known_at"] is None:
                excluded_breakdown["unresolved_or_skipped"] += 1
                continue

            dec_dt = ensure_ist(datetime.fromisoformat(str(r["decision_time"])))
            t_ev = ensure_ist(datetime.fromisoformat(str(r["target_event_time"])))
            t_kn = ensure_ist(datetime.fromisoformat(str(r["target_known_at"])))

            # Strictly exclude current prediction and any observation not yet known at `cutoff`.
            if dec_dt >= cutoff or t_ev > cutoff or t_kn > cutoff:
                excluded_breakdown["non_causal_cutoff"] += 1
                continue
            all_resolved_rows.append(r)
            if dec_dt < window_start:
                excluded_breakdown["outside_rolling_window"] += 1
                continue
            eligible_rows.append(r)

        excluded_count = sum(excluded_breakdown.values())
        base_out: dict[str, Any] = {
            "status": "INSUFFICIENT_DATA",
            "evaluation_scope": eval_scope,
            "live_oos_eligible": False,
            "model_identity": ident.to_dict(),
            "model_identity_fingerprint": ident.fingerprint(),
            "protocol_version": proto.protocol_version,
            "rolling_window_days": int(rolling_window_days),
            "as_of_ist": cutoff.isoformat(),
            "n_live": len(eligible_rows),
            "n_eff": 0.0,
            "overlap_factor": 1.0,
            "median_spacing_minutes": None,
            "min_required": req_live,
            "min_eff_required": req_eff,
            "excluded_count": excluded_count,
            "excluded_breakdown": excluded_breakdown,
            "first_decision_time": None,
            "last_decision_time": None,
            "last_resolved_target_time": None,
            "rolling_bss": None,
            "bss_ci_low": None,
            "bss_ci_high": None,
            "bss_ci_by_block_len": {},
            "block_len": None,
            "n_candidates_tried": n_cand,
            "alpha_bonferroni": round(alpha_bonf, 8),
            "alpha_sequential": round(alpha_seq, 8),
            "n_boot_used": 0,
            "sequential_checkpoints": list(checkpoints),
            "checkpoint_hit": False,
            "provisional": True,
            "next_checkpoint": next((c for c in checkpoints if c > len(eligible_rows)), None),
            "reason": "",
        }

        if ident.data_provenance == "SYNTHETIC_DEMO":
            base_out["status"] = "INELIGIBLE"
            base_out["reason"] = "SYNTHETIC_DEMO observations are strictly excluded from production live OOS eligibility."
            return base_out

        n_live = len(eligible_rows)
        if n_live == 0:
            base_out["status"] = "INSUFFICIENT_DATA"
            base_out["reason"] = "Zero resolved observations matching exact model identity within rolling window."
            return base_out

        # Validate every probability & climatology vector strictly (no silent renormalization!)
        try:
            p_mod_list = [
                _validate_prob_triple("Stored forecast", r["prob_down"], r["prob_sideways"], r["prob_up"])
                for r in eligible_rows
            ]
            p_clm_list = [
                _validate_prob_triple(
                    "Stored climatology",
                    r["train_clim_down"],
                    r["train_clim_sideways"],
                    r["train_clim_up"],
                )
                for r in eligible_rows
            ]
        except PredictionValidationError as exc:
            base_out["status"] = "INVALID_DATA"
            base_out["reason"] = f"Corrupted probability or baseline record detected: {exc}"
            return base_out

        decision_times = [ensure_ist(datetime.fromisoformat(str(r["decision_time"]))) for r in eligible_rows]
        target_times = [ensure_ist(datetime.fromisoformat(str(r["target_event_time"]))) for r in eligible_rows]
        first_dec = decision_times[0]
        last_dec = decision_times[-1]
        last_target = max(target_times)

        n_eff, overlap_factor, med_spacing = _compute_overlap_metrics(decision_times, horizon=ident.horizon)
        base_out["first_decision_time"] = first_dec.isoformat()
        base_out["last_decision_time"] = last_dec.isoformat()
        base_out["last_resolved_target_time"] = last_target.isoformat()
        base_out["n_eff"] = n_eff
        base_out["overlap_factor"] = overlap_factor
        base_out["median_spacing_minutes"] = med_spacing

        y_dir = np.array([int(r["y_dir"]) for r in eligible_rows], dtype=int)
        p_mod = np.array(p_mod_list, dtype=float)
        p_clm = np.array(p_clm_list, dtype=float)
        lm = multiclass_brier_vector(y_dir, p_mod)
        lc = multiclass_brier_vector(y_dir, p_clm)
        diff = lm - lc

        bars_ahead = HORIZON_CONFIGS[ident.horizon].bars_ahead
        min_b = max(proto.min_block_length, int(math.ceil(overlap_factor)), bars_ahead)
        eff_b = compute_adaptive_block_length(
            diff,
            bars_ahead=bars_ahead,
            min_block_length=min_b,
            cap_frac=proto.block_len_cap_frac,
            use_acf=proto.use_acf_block_length,
            use_session_median=False,
        )
        n_boot = (
            int(n_boot_override)
            if n_boot_override is not None
            else compute_required_bootstrap_draws(alpha_seq, proto)
        )
        base_out["n_boot_used"] = int(n_boot)

        bs_primary = moving_block_bootstrap_bss(
            lm,
            lc,
            bars_ahead=bars_ahead,
            block_len=eff_b,
            alpha=alpha_seq,
            n_boot=n_boot,
            seed=proto.bootstrap_seed,
        )
        ci_by_block: dict[str, dict[str, float]] = {
            f"b={eff_b}": {
                "bss_ci_low": float(bs_primary["bss_ci_low"]),
                "bss_ci_high": float(bs_primary["bss_ci_high"]),
            }
        }
        ci_lows = [float(bs_primary["bss_ci_low"])]
        for mult in proto.block_len_multipliers:
            if mult <= 1:
                continue
            bm = eff_b * int(mult)
            if n_live >= 2 * bm:
                bs_m = moving_block_bootstrap_bss(
                    lm,
                    lc,
                    bars_ahead=bars_ahead,
                    block_len=bm,
                    alpha=alpha_seq,
                    n_boot=n_boot,
                    seed=proto.bootstrap_seed + int(mult),
                )
                ci_by_block[f"{mult}b={bm}"] = {
                    "bss_ci_low": float(bs_m["bss_ci_low"]),
                    "bss_ci_high": float(bs_m["bss_ci_high"]),
                }
                ci_lows.append(float(bs_m["bss_ci_low"]))

        conservative_ci_low = min(ci_lows)
        base_out["rolling_bss"] = float(bs_primary["bss"])
        base_out["bss_ci_low"] = conservative_ci_low
        base_out["bss_ci_high"] = float(bs_primary["bss_ci_high"])
        base_out["bss_ci_by_block_len"] = ci_by_block
        base_out["block_len"] = int(eff_b)
        checkpoint_hit = n_live in checkpoints
        base_out["checkpoint_hit"] = checkpoint_hit
        base_out["next_checkpoint"] = next((c for c in checkpoints if c > n_live), None)

        age_hours = (cutoff - last_target).total_seconds() / 3600.0
        is_stale = age_hours > float(max_staleness_hours)

        if ident.data_provenance != "LIVE":
            base_out["status"] = "INELIGIBLE"
            base_out["provisional"] = True
            base_out["reason"] = (
                f"Provenance '{ident.data_provenance}' is isolated to '{eval_scope}' and cannot qualify for production live signals."
            )
            return base_out

        # Phase 22 (G7): Prefix checkpoint evaluation ordered deterministically by monotonic `resolved_seq`.
        all_resolved_rows.sort(
            key=lambda rr: (
                int(rr["resolved_seq"]) if rr["resolved_seq"] is not None else 0,
                ensure_ist(datetime.fromisoformat(str(rr["target_known_at"]))),
                ensure_ist(datetime.fromisoformat(str(rr["decision_time"]))),
                str(rr["prediction_id"]),
            )
        )
        n_total_resolved = len(all_resolved_rows)
        fp = ident.fingerprint()
        crossed = [c for c in checkpoints if c <= n_total_resolved]
        latest_cp_row: Optional[dict[str, Any]] = None

        with self._connect() as conn:
            for cp_n in crossed:
                prefix = all_resolved_rows[:cp_n]
                prefix_sha = hashlib.sha256(
                    json.dumps([str(x["prediction_id"]) for x in prefix], separators=(",", ":")).encode("utf-8")
                ).hexdigest()
                existing_cp = conn.execute(
                    "SELECT * FROM live_oos_checkpoint_results WHERE model_identity_fingerprint = ? AND checkpoint_n = ?",
                    (fp, int(cp_n)),
                ).fetchone()
                if existing_cp is not None:
                    if str(existing_cp["prefix_prediction_ids_sha256"]) != prefix_sha:
                        conn.execute(
                            """
                            INSERT INTO prefix_integrity_alert (
                                model_identity_fingerprint, checkpoint_n, expected_prefix_sha256,
                                observed_prefix_sha256, detected_at_utc, note
                            ) VALUES (?, ?, ?, ?, ?, ?)
                            """,
                            (
                                fp,
                                int(cp_n),
                                str(existing_cp["prefix_prediction_ids_sha256"]),
                                prefix_sha,
                                datetime.now(tz=timezone.utc).isoformat(),
                                "Prefix hash mismatch detected; preserving stored checkpoint result.",
                            ),
                        )
                    latest_cp_row = dict(existing_cp)
                    continue

                # Evaluate strictly on the FIRST `cp_n` resolved observations
                try:
                    pm_p = np.array(
                        [_validate_prob_triple("Stored forecast", rr["prob_down"], rr["prob_sideways"], rr["prob_up"]) for rr in prefix],
                        dtype=float,
                    )
                    pc_p = np.array(
                        [_validate_prob_triple("Stored climatology", rr["train_clim_down"], rr["train_clim_sideways"], rr["train_clim_up"]) for rr in prefix],
                        dtype=float,
                    )
                except PredictionValidationError as exc:
                    base_out["status"] = "INVALID_DATA"
                    base_out["reason"] = f"Corrupted prefix record at checkpoint {cp_n}: {exc}"
                    return base_out
                yd_p = np.array([int(rr["y_dir"]) for rr in prefix], dtype=int)
                dt_p = [ensure_ist(datetime.fromisoformat(str(rr["decision_time"]))) for rr in prefix]
                neff_p, ovf_p, _ = _compute_overlap_metrics(dt_p, horizon=ident.horizon)
                lm_p = multiclass_brier_vector(yd_p, pm_p)
                lc_p = multiclass_brier_vector(yd_p, pc_p)
                min_bp = max(proto.min_block_length, int(math.ceil(ovf_p)), bars_ahead)
                eff_bp = compute_adaptive_block_length(
                    lm_p - lc_p,
                    bars_ahead=bars_ahead,
                    min_block_length=min_bp,
                    cap_frac=proto.block_len_cap_frac,
                    use_acf=proto.use_acf_block_length,
                    use_session_median=False,
                )
                bs_p = moving_block_bootstrap_bss(
                    lm_p, lc_p, bars_ahead=bars_ahead, block_len=eff_bp, alpha=alpha_seq, n_boot=n_boot, seed=proto.bootstrap_seed
                )
                ci_lows_p = [float(bs_p["bss_ci_low"])]
                for mult in proto.block_len_multipliers:
                    if mult <= 1:
                        continue
                    bm_p = eff_bp * int(mult)
                    if cp_n >= 2 * bm_p:
                        bs_mp = moving_block_bootstrap_bss(
                            lm_p, lc_p, bars_ahead=bars_ahead, block_len=bm_p, alpha=alpha_seq, n_boot=n_boot, seed=proto.bootstrap_seed + int(mult)
                        )
                        ci_lows_p.append(float(bs_mp["bss_ci_low"]))
                cons_lo_p = min(ci_lows_p)
                passed_p = 1 if (neff_p >= req_eff and cp_n >= 2 * eff_bp and cons_lo_p > 0.0) else 0
                eval_utc = datetime.now(tz=timezone.utc).isoformat()
                cp_reason = (
                    f"Checkpoint {cp_n} {'PASSED' if passed_p else 'FAILED'} "
                    f"(n_eff={neff_p:.1f}, alpha_seq={alpha_seq:.6f}, bss={float(bs_p['bss']):.6f}, ci_low={cons_lo_p:.6f})."
                )
                conn.execute(
                    """
                    INSERT INTO live_oos_checkpoint_results (
                        model_identity_fingerprint, checkpoint_n, horizon, model_version, artifact_checksum,
                        feature_schema_version, data_manifest_hash, evaluation_protocol_version, data_provenance,
                        prefix_prediction_ids_sha256, n_prefix, n_eff, alpha_sequential, n_boot_used,
                        bss, bss_ci_low, bss_ci_high, passed, evaluated_at_utc, reason
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        fp, int(cp_n), ident.horizon, ident.model_version, ident.artifact_checksum,
                        ident.feature_schema_version, ident.data_manifest_hash, ident.evaluation_protocol_version,
                        ident.data_provenance, prefix_sha, int(cp_n), float(neff_p), float(alpha_seq), int(n_boot),
                        float(bs_p["bss"]), float(cons_lo_p), float(bs_p["bss_ci_high"]), passed_p, eval_utc, cp_reason,
                    ),
                )
                latest_cp_row = {
                    "checkpoint_n": int(cp_n),
                    "n_prefix": int(cp_n),
                    "n_eff": float(neff_p),
                    "bss": float(bs_p["bss"]),
                    "bss_ci_low": float(cons_lo_p),
                    "bss_ci_high": float(bs_p["bss_ci_high"]),
                    "passed": passed_p,
                    "evaluated_at_utc": eval_utc,
                    "reason": cp_reason,
                }

            rev_row = conn.execute(
                "SELECT * FROM live_oos_revocations WHERE model_identity_fingerprint = ? ORDER BY revocation_id DESC LIMIT 1",
                (fp,),
            ).fetchone()

        # Rolling-window degradation monitor: may revoke at ANY time when n_live >= 50
        latest_cp_n = int(latest_cp_row["checkpoint_n"]) if latest_cp_row is not None else 0
        sticky_revoked = rev_row is not None and int(rev_row["after_checkpoint_n"]) >= latest_cp_n
        newly_revoked = False
        if (
            latest_cp_row is not None
            and int(latest_cp_row["passed"]) == 1
            and not sticky_revoked
            and n_live >= 50
            and (float(bs_primary["bss"]) < 0.0 or float(bs_primary["bss_ci_high"]) < 0.0)
        ):
            newly_revoked = True
            rev_reason = (
                f"Rolling {rolling_window_days}d degradation revoked eligibility after checkpoint {latest_cp_n}: "
                f"n_live={n_live}, rolling_bss={float(bs_primary['bss']):.6f}, ci_high={float(bs_primary['bss_ci_high']):.6f}."
            )
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO live_oos_revocations (
                        model_identity_fingerprint, artifact_checksum, horizon, after_checkpoint_n,
                        rolling_n, rolling_bss, rolling_bss_ci_high, reason, revoked_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        fp, ident.artifact_checksum, ident.horizon, latest_cp_n,
                        int(n_live), float(bs_primary["bss"]), float(bs_primary["bss_ci_high"]),
                        rev_reason, datetime.now(tz=timezone.utc).isoformat(),
                    ),
                )

        base_out["latest_evaluated_checkpoint"] = latest_cp_n if latest_cp_row is not None else None
        base_out["checkpoint_n_prefix"] = int(latest_cp_row["n_prefix"]) if latest_cp_row is not None else None
        base_out["next_checkpoint"] = next((c for c in checkpoints if c > n_total_resolved), None)
        base_out["checkpoint_hit"] = latest_cp_row is not None
        base_out["revoked"] = bool(sticky_revoked or newly_revoked)

        if is_stale:
            base_out["status"] = "STALE"
            base_out["provisional"] = True
            base_out["reason"] = (
                f"Latest resolved observation ({last_target.isoformat()}) is {age_hours:.1f}h old (> {max_staleness_hours:.1f}h limit)."
            )
            return base_out
        if latest_cp_row is None:
            if n_total_resolved < req_live:
                base_out["status"] = "EVALUATING"
                base_out["provisional"] = True
                base_out["reason"] = f"Accumulating live resolved observations: {n_total_resolved}/{req_live} required."
            else:
                base_out["status"] = "PROVISIONAL"
                base_out["provisional"] = True
                base_out["reason"] = f"PROVISIONAL: no checkpoint reached in {list(checkpoints)}."
            return base_out
        if sticky_revoked or newly_revoked:
            base_out["status"] = "REVOKED"
            base_out["provisional"] = False
            base_out["live_oos_eligible"] = False
            base_out["reason"] = f"Eligibility REVOKED by rolling degradation monitor (after checkpoint {latest_cp_n})."
            return base_out
        if int(latest_cp_row["passed"]) == 0:
            if float(latest_cp_row["n_eff"]) < req_eff:
                base_out["status"] = "INSUFFICIENT_EFFECTIVE_SAMPLE"
            else:
                base_out["status"] = "INELIGIBLE"
            base_out["provisional"] = False
            base_out["live_oos_eligible"] = False
            base_out["reason"] = str(latest_cp_row["reason"])
            return base_out

        base_out["status"] = "ELIGIBLE"
        base_out["provisional"] = False
        base_out["live_oos_eligible"] = True
        base_out["reason"] = (
            f"ELIGIBLE (persisted from checkpoint {latest_cp_n}, no active revocation): "
            f"cp_bss={float(latest_cp_row['bss']):.6f}, cp_ci_low={float(latest_cp_row['bss_ci_low']):.6f}, "
            f"rolling_bss={base_out['rolling_bss']:.6f}."
        )
        return base_out

    def get_ops_status(self, horizon: Optional[str] = None) -> dict[str, Any]:
        """Expose operational telemetry: canonical DB path, last collection/resolution timestamps & unresolved reasons."""
        with self._connect() as conn:
            last_col = conn.execute(
                "SELECT * FROM prediction_ops_log WHERE op_type = 'COLLECT' AND status IN ('OK', 'PARTIAL') ORDER BY op_id DESC LIMIT 1"
            ).fetchone()
            last_res = conn.execute(
                "SELECT * FROM prediction_ops_log WHERE op_type = 'RESOLVE' AND status IN ('OK', 'PARTIAL') ORDER BY op_id DESC LIMIT 1"
            ).fetchone()
            last_col_any = conn.execute(
                "SELECT * FROM prediction_ops_log WHERE op_type = 'COLLECT' ORDER BY op_id DESC LIMIT 1"
            ).fetchone()
            last_res_any = conn.execute(
                "SELECT * FROM prediction_ops_log WHERE op_type = 'RESOLVE' ORDER BY op_id DESC LIMIT 1"
            ).fetchone()

            if horizon:
                pending_n = int(
                    conn.execute(
                        """
                        SELECT COUNT(*) FROM predictions_log p
                        LEFT JOIN prediction_outcomes o ON p.prediction_id = o.prediction_id
                        WHERE p.horizon = ? AND o.prediction_id IS NULL
                        """,
                        (horizon,),
                    ).fetchone()[0]
                )
                skip_rows = conn.execute(
                    """
                    SELECT o.status, COUNT(*) AS cnt FROM predictions_log p
                    JOIN prediction_outcomes o ON p.prediction_id = o.prediction_id
                    WHERE p.horizon = ? AND o.status != 'RESOLVED'
                    GROUP BY o.status
                    """,
                    (horizon,),
                ).fetchall()
            else:
                pending_n = int(
                    conn.execute(
                        """
                        SELECT COUNT(*) FROM predictions_log p
                        LEFT JOIN prediction_outcomes o ON p.prediction_id = o.prediction_id
                        WHERE o.prediction_id IS NULL
                        """
                    ).fetchone()[0]
                )
                skip_rows = conn.execute(
                    """
                    SELECT status, COUNT(*) AS cnt FROM prediction_outcomes
                    WHERE status != 'RESOLVED'
                    GROUP BY status
                    """
                ).fetchall()

        unresolved_by_reason = {str(r["status"]): int(r["cnt"]) for r in skip_rows}
        if pending_n > 0:
            unresolved_by_reason["PENDING_UNRESOLVED"] = pending_n

        return {
            "db_path": str(self.db_path),
            "last_successful_collection_utc": str(last_col["finished_at_utc"]) if last_col else None,
            "last_successful_resolution_utc": str(last_res["finished_at_utc"]) if last_res else None,
            "last_collection_status": str(last_col_any["status"]) if last_col_any else None,
            "last_resolution_status": str(last_res_any["status"]) if last_res_any else None,
            "last_collection_error": str(last_col_any["error_message"]) if last_col_any and last_col_any["error_message"] else None,
            "last_resolution_error": str(last_res_any["error_message"]) if last_res_any and last_res_any["error_message"] else None,
            "unresolved_count": pending_n + sum(int(r["cnt"]) for r in skip_rows),
            "unresolved_by_reason": unresolved_by_reason,
        }
