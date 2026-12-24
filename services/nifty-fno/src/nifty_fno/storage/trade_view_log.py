"""Phase 32: Append-only SQLite store for paper-trade views and resolved outcomes.

Enforces immutability with BEFORE UPDATE and BEFORE DELETE triggers raising ABORT
on both `trade_views_log` and `trade_view_outcomes`.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any, Iterator, Optional

from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.signals.costs_calculator import compute_fno_charges


def _deterministic_random_lean(view_id: str, seed: int = 42) -> str:
    digest = hashlib.sha256(f"{seed}|{view_id}".encode("utf-8")).digest()
    return "CE" if (digest[0] % 2 == 0) else "PE"


class TradeViewLogStore:
    """Append-only paper-trade view log & outcome resolver."""

    def __init__(
        self,
        db_path: Path,
        *,
        rules: DatedRuleResolver,
        random_lean_seed: int = 42,
        slippage_bps_per_side: float = 100.0,
    ) -> None:
        self.db_path = Path(db_path).expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.rules = rules
        self.random_lean_seed = random_lean_seed
        self.slippage_bps_per_side = slippage_bps_per_side
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS trade_views_log (
                    view_id TEXT PRIMARY KEY,
                    horizon TEXT NOT NULL,
                    as_of_ist TEXT NOT NULL,
                    spot REAL NOT NULL,
                    reliability_label TEXT NOT NULL,
                    lean TEXT NOT NULL,
                    upside_level REAL,
                    downside_level REAL,
                    touch_up_prob REAL,
                    touch_down_prob REAL,
                    strike REAL,
                    lot_size INTEGER,
                    lots INTEGER,
                    premium REAL,
                    breakeven REAL,
                    max_loss_inr REAL,
                    exit_level REAL,
                    exit_time_ist TEXT,
                    slippage_label TEXT NOT NULL,
                    data_provenance TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    logged_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS trade_view_outcomes (
                    view_id TEXT PRIMARY KEY,
                    horizon TEXT NOT NULL,
                    lean TEXT NOT NULL,
                    level_up_touched INTEGER NOT NULL,
                    level_down_touched INTEGER NOT NULL,
                    lean_hit INTEGER,
                    option_exit_bid REAL,
                    option_net_pnl_inr REAL,
                    no_trade_pnl_inr REAL NOT NULL,
                    random_lean TEXT NOT NULL,
                    random_lean_hit INTEGER NOT NULL,
                    random_lean_pnl_inr REAL,
                    resolved_at_utc TEXT NOT NULL,
                    FOREIGN KEY (view_id) REFERENCES trade_views_log(view_id)
                );

                CREATE TRIGGER IF NOT EXISTS trg_trade_views_no_update
                BEFORE UPDATE ON trade_views_log
                BEGIN
                    SELECT RAISE(ABORT, 'trade_views_log is append-only');
                END;

                CREATE TRIGGER IF NOT EXISTS trg_trade_views_no_delete
                BEFORE DELETE ON trade_views_log
                BEGIN
                    SELECT RAISE(ABORT, 'trade_views_log is append-only');
                END;

                CREATE TRIGGER IF NOT EXISTS trg_trade_view_outcomes_no_update
                BEFORE UPDATE ON trade_view_outcomes
                BEGIN
                    SELECT RAISE(ABORT, 'trade_view_outcomes is append-only');
                END;

                CREATE TRIGGER IF NOT EXISTS trg_trade_view_outcomes_no_delete
                BEFORE DELETE ON trade_view_outcomes
                BEGIN
                    SELECT RAISE(ABORT, 'trade_view_outcomes is append-only');
                END;
                """
            )

    def log_view(self, card: dict[str, Any]) -> str:
        """Insert a paper-trade view card idempotently (never overwrites)."""
        view_id = str(card["view_id"])
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT view_id FROM trade_views_log WHERE view_id = ?",
                (view_id,),
            ).fetchone()
            if existing is not None:
                return "DUPLICATE_IDEMPOTENT"
            conn.execute(
                """
                INSERT INTO trade_views_log (
                    view_id, horizon, as_of_ist, spot, reliability_label, lean,
                    upside_level, downside_level, touch_up_prob, touch_down_prob,
                    strike, lot_size, lots, premium, breakeven, max_loss_inr,
                    exit_level, exit_time_ist, slippage_label, data_provenance,
                    payload_json, logged_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    view_id,
                    str(card["horizon"]),
                    str(card["as_of_ist"]),
                    float(card["spot"]),
                    str(card["reliability_label"]),
                    str(card["lean"]),
                    card.get("upside_level"),
                    card.get("downside_level"),
                    card.get("touch_up_prob"),
                    card.get("touch_down_prob"),
                    card.get("strike"),
                    card.get("lot_size"),
                    card.get("lots"),
                    card.get("premium"),
                    card.get("breakeven"),
                    card.get("max_loss_inr"),
                    card.get("exit_level"),
                    card.get("exit_time_ist"),
                    str(card.get("slippage_label", "ASSUMED")),
                    str(card.get("data_provenance", "UNKNOWN")),
                    json.dumps(card, sort_keys=True),
                    datetime.now(tz=timezone.utc).isoformat(),
                ),
            )
        return "INSERTED"

    def resolve_view(
        self,
        *,
        view_id: str,
        high_fwd: float,
        low_fwd: float,
        option_exit_bid: Optional[float] = None,
        random_option_exit_bid: Optional[float] = None,
    ) -> dict[str, Any]:
        """Append immutable outcome comparing model lean vs no_trade and deterministic random CE/PE."""
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM trade_view_outcomes WHERE view_id = ?",
                (view_id,),
            ).fetchone()
            if existing is not None:
                return dict(existing)

            row = conn.execute(
                "SELECT * FROM trade_views_log WHERE view_id = ?",
                (view_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown view_id: {view_id}")

            up_lvl = row["upside_level"]
            dn_lvl = row["downside_level"]
            up_hit = int(up_lvl is not None and float(high_fwd) >= float(up_lvl))
            dn_hit = int(dn_lvl is not None and float(low_fwd) <= float(dn_lvl))
            lean = str(row["lean"])
            lean_hit: Optional[int] = (
                up_hit if lean == "CE" else (dn_hit if lean == "PE" else None)
            )

            opt_net_pnl: Optional[float] = None
            if (
                lean in ("CE", "PE")
                and row["premium"] is not None
                and row["lot_size"] is not None
                and option_exit_bid is not None
            ):
                as_of_d = datetime.fromisoformat(str(row["as_of_ist"])).date()
                lots = int(row["lots"] or 1)
                lot_size = int(row["lot_size"])
                entry_px = float(row["premium"])
                exit_px = float(option_exit_bid)
                chg = compute_fno_charges(
                    as_of_date=as_of_d,
                    rules=self.rules,
                    instrument_kind="OPTIDX",
                    lots=lots,
                    entry_price=entry_px,
                    exit_price=exit_px,
                    slippage_bps_per_side=self.slippage_bps_per_side,
                    lot_size_override=lot_size,
                )
                opt_net_pnl = round((exit_px - entry_px) * (lots * lot_size) - chg.total_charges_and_slippage_inr, 2)

            rand_lean = _deterministic_random_lean(view_id, seed=self.random_lean_seed)
            rand_hit = up_hit if rand_lean == "CE" else dn_hit
            rand_pnl: Optional[float] = None
            if (
                row["premium"] is not None
                and row["lot_size"] is not None
                and random_option_exit_bid is not None
            ):
                as_of_d = datetime.fromisoformat(str(row["as_of_ist"])).date()
                lots = int(row["lots"] or 1)
                lot_size = int(row["lot_size"])
                entry_px = float(row["premium"])
                exit_px = float(random_option_exit_bid)
                chg_r = compute_fno_charges(
                    as_of_date=as_of_d,
                    rules=self.rules,
                    instrument_kind="OPTIDX",
                    lots=lots,
                    entry_price=entry_px,
                    exit_price=exit_px,
                    slippage_bps_per_side=self.slippage_bps_per_side,
                    lot_size_override=lot_size,
                )
                rand_pnl = round((exit_px - entry_px) * (lots * lot_size) - chg_r.total_charges_and_slippage_inr, 2)

            now_utc = datetime.now(tz=timezone.utc).isoformat()
            conn.execute(
                """
                INSERT INTO trade_view_outcomes (
                    view_id, horizon, lean, level_up_touched, level_down_touched,
                    lean_hit, option_exit_bid, option_net_pnl_inr, no_trade_pnl_inr,
                    random_lean, random_lean_hit, random_lean_pnl_inr, resolved_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    view_id,
                    str(row["horizon"]),
                    lean,
                    up_hit,
                    dn_hit,
                    lean_hit,
                    option_exit_bid,
                    opt_net_pnl,
                    0.0,
                    rand_lean,
                    rand_hit,
                    rand_pnl,
                    now_utc,
                ),
            )
            return {
                "view_id": view_id,
                "horizon": str(row["horizon"]),
                "lean": lean,
                "level_up_touched": bool(up_hit),
                "level_down_touched": bool(dn_hit),
                "lean_hit": bool(lean_hit) if lean_hit is not None else None,
                "option_net_pnl_inr": opt_net_pnl,
                "no_trade_pnl_inr": 0.0,
                "random_lean": rand_lean,
                "random_lean_hit": bool(rand_hit),
                "random_lean_pnl_inr": rand_pnl,
            }

    def summarize_outcomes(self, horizon: Optional[str] = None) -> dict[str, Any]:
        """Compute exact measured hit rate, sample size, and delta vs no_trade & random CE/PE."""
        with self._connect() as conn:
            if horizon:
                rows = conn.execute(
                    "SELECT * FROM trade_view_outcomes WHERE horizon = ?",
                    (horizon,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM trade_view_outcomes").fetchall()

        hits = [int(r["lean_hit"]) for r in rows if r["lean_hit"] is not None]
        rand_hits = [int(r["random_lean_hit"]) for r in rows]
        pnls = [float(r["option_net_pnl_inr"]) for r in rows if r["option_net_pnl_inr"] is not None]
        rand_pnls = [float(r["random_lean_pnl_inr"]) for r in rows if r["random_lean_pnl_inr"] is not None]
        mean_pnl = round(sum(pnls) / len(pnls), 2) if pnls else None
        mean_rand_pnl = round(sum(rand_pnls) / len(rand_pnls), 2) if rand_pnls else None
        return {
            "horizon": horizon or "ALL",
            "sample_size": len(hits),
            "total_resolved_views": len(rows),
            "measured_hit_rate": round(sum(hits) / len(hits), 4) if hits else None,
            "random_ce_pe_hit_rate": round(sum(rand_hits) / len(rand_hits), 4) if rand_hits else None,
            "mean_option_net_pnl_inr": mean_pnl,
            "no_trade_pnl_inr": 0.0,
            "vs_no_trade_delta_inr": mean_pnl,
            "mean_random_ce_pe_pnl_inr": mean_rand_pnl,
            "vs_random_ce_pe_delta_inr": (
                round(mean_pnl - mean_rand_pnl, 2)
                if (mean_pnl is not None and mean_rand_pnl is not None)
                else None
            ),
        }

    def list_recent(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT v.view_id, v.horizon, v.as_of_ist, v.spot, v.reliability_label,
                       v.lean, v.upside_level, v.downside_level, v.strike, v.premium,
                       v.breakeven, v.max_loss_inr, v.slippage_label, v.data_provenance,
                       o.level_up_touched, o.level_down_touched, o.lean_hit,
                       o.option_net_pnl_inr, o.no_trade_pnl_inr, o.random_lean,
                       o.random_lean_hit, o.random_lean_pnl_inr
                FROM trade_views_log v
                LEFT JOIN trade_view_outcomes o ON v.view_id = o.view_id
                ORDER BY v.logged_at_utc DESC
                LIMIT ?
                """,
                (max(1, min(200, int(limit))),),
            ).fetchall()
        return [dict(r) for r in rows]
