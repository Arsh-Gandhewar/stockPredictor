"""1-minute NIFTY option chain recorder with duplicate capture audit & zero survivorship bias."""

from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
import json
import time
from typing import Callable, Optional
from sqlalchemy import select
from sqlalchemy.orm import Session

from nifty_fno.adapters.base import MarketDataAdapter
from nifty_fno.adapters.replay_adapter import ReplayAdapter
from nifty_fno.calendar_rules import NSEExpiryCalendar
from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.db.schema import (
    ContractMasterRow,
    FuturesTickRow,
    IngestionAuditRow,
    OptionChain1mRow,
)
from nifty_fno.models.market_records import DuplicateRecordDetail, OptionChainMinuteRecord
from nifty_fno.models.time_contracts import IST, combine_ist, ensure_ist
from nifty_fno.storage.parquet_store import ParquetArchiveStore


@dataclass
class CaptureBatchSummary:
    bucket_time_ist: datetime
    expiry_date: date
    raw_option_rows: int
    inserted_option_rows: int
    duplicate_option_rows: int
    stale_option_rows: int
    futures_inserted: int
    duplicate_details: list[DuplicateRecordDetail] = field(default_factory=list)


def _floor_minute_ist(dt: datetime) -> datetime:
    ist_dt = ensure_ist(dt)
    return ist_dt.replace(second=0, microsecond=0)


class OptionChainRecorder:
    """Captures 1-minute NIFTY option chain snapshots and futures ticks into TimescaleDB/SQLite."""

    def __init__(
        self,
        *,
        adapter: MarketDataAdapter,
        rules: DatedRuleResolver,
        calendar: NSEExpiryCalendar,
        session: Session,
        stale_threshold_sec: int = 120,
    ) -> None:
        self.adapter = adapter
        self.rules = rules
        self.calendar = calendar
        self.session = session
        self.stale_threshold_sec = stale_threshold_sec

    def _upsert_contract_master(
        self,
        *,
        contract_id: str,
        underlying: str,
        instrument_type: str,
        expiry_date: date,
        strike: Optional[float],
        option_type: Optional[str],
        lot_size: int,
        seen_at: datetime,
        source: str,
    ) -> None:
        existing = self.session.get(ContractMasterRow, contract_id)
        if existing is None:
            self.session.add(
                ContractMasterRow(
                    contract_id=contract_id,
                    underlying=underlying,
                    instrument_type=instrument_type,
                    expiry_date=expiry_date,
                    strike=strike,
                    option_type=option_type,
                    lot_size=lot_size,
                    first_seen_at=seen_at,
                    last_seen_at=seen_at,
                    expired_at=None,
                    is_expired=False,
                    source=source,
                )
            )
            return
        if seen_at > existing.last_seen_at:
            existing.last_seen_at = seen_at

    def mark_expired_contracts(self, current_time_ist: datetime) -> int:
        """Archive contracts past expiry session close without ever deleting historical rows."""
        now_ist = ensure_ist(current_time_ist)
        rows = self.session.scalars(
            select(ContractMasterRow).where(ContractMasterRow.is_expired.is_(False))
        ).all()
        updated = 0
        for row in rows:
            sess = self.rules.get_session_rule(row.expiry_date)
            expiry_cutoff = combine_ist(row.expiry_date, sess.expiring_index_close_ist)
            if now_ist >= expiry_cutoff:
                row.is_expired = True
                row.expired_at = expiry_cutoff
                updated += 1
        self.session.flush()
        return updated

    def ingest_option_records(
        self,
        records: list[OptionChainMinuteRecord],
        *,
        run_at: Optional[datetime] = None,
    ) -> CaptureBatchSummary:
        """Normalize records to 1-minute buckets, detect duplicates/staleness, and persist safely."""
        run_ist = ensure_ist(run_at) if run_at else datetime.now(tz=IST)
        if not records:
            self.session.add(
                IngestionAuditRow(
                    run_at=run_ist,
                    dataset="option_chain_1m",
                    raw_rows_seen=0,
                    inserted_rows=0,
                    duplicate_rows_detected=0,
                    stale_rows_detected=0,
                    duplicate_details_json="[]",
                    notes="Empty poll",
                )
            )
            self.session.flush()
            return CaptureBatchSummary(
                bucket_time_ist=_floor_minute_ist(run_ist),
                expiry_date=run_ist.date(),
                raw_option_rows=0,
                inserted_option_rows=0,
                duplicate_option_rows=0,
                stale_option_rows=0,
                futures_inserted=0,
            )

        bucket_times = {_floor_minute_ist(r.event_time) for r in records}
        min_bucket = min(bucket_times)
        max_bucket = max(bucket_times)
        existing_keys = set(
            self.session.execute(
                select(
                    OptionChain1mRow.event_time,
                    OptionChain1mRow.underlying,
                    OptionChain1mRow.expiry_date,
                    OptionChain1mRow.strike,
                    OptionChain1mRow.option_type,
                ).where(
                    OptionChain1mRow.event_time >= min_bucket,
                    OptionChain1mRow.event_time <= max_bucket,
                )
            ).all()
        )

        seen_batch_counts: Counter[tuple[datetime, str, date, float, str]] = Counter()
        dup_keys_detected: Counter[tuple[datetime, str, date, float, str]] = Counter()
        inserted = 0
        stale_count = 0
        lookahead_rejected = 0

        for rec in records:
            bucket_ev = _floor_minute_ist(rec.event_time)
            kn = ensure_ist(rec.known_at)
            if kn < rec.event_time:
                lookahead_rejected += 1
                continue
            if (kn - rec.event_time).total_seconds() > self.stale_threshold_sec:
                stale_count += 1

            key = (bucket_ev, rec.underlying, rec.expiry_date, rec.strike, rec.option_type)
            seen_batch_counts[key] += 1

            if key in existing_keys:
                dup_keys_detected[key] += 1
                continue

            existing_keys.add(key)
            self.session.add(
                OptionChain1mRow(
                    event_time=bucket_ev,
                    known_at=kn,
                    underlying=rec.underlying,
                    expiry_date=rec.expiry_date,
                    strike=rec.strike,
                    option_type=rec.option_type,
                    ltp=rec.ltp,
                    bid=rec.bid,
                    ask=rec.ask,
                    volume=rec.volume,
                    open_interest=rec.open_interest,
                    oi_change=rec.oi_change,
                    iv=rec.iv,
                    delta=rec.delta,
                    gamma=rec.gamma,
                    theta=rec.theta,
                    vega=rec.vega,
                    spot_price=rec.spot_price,
                    futures_price=rec.futures_price,
                    lot_size=rec.lot_size,
                    source=rec.source,
                )
            )
            contract_id = f"{rec.underlying}-{rec.expiry_date.isoformat()}-{int(rec.strike)}-{rec.option_type}"
            self._upsert_contract_master(
                contract_id=contract_id,
                underlying=rec.underlying,
                instrument_type="OPTIDX",
                expiry_date=rec.expiry_date,
                strike=rec.strike,
                option_type=rec.option_type,
                lot_size=rec.lot_size,
                seen_at=kn,
                source=rec.source,
            )
            inserted += 1

        duplicate_details: list[DuplicateRecordDetail] = []
        total_dups = 0
        for key, extra_count in dup_keys_detected.items():
            total_dups += extra_count
            occ = seen_batch_counts[key] if seen_batch_counts[key] > 1 else extra_count + 1
            duplicate_details.append(
                DuplicateRecordDetail(
                    event_time_ist=key[0],
                    expiry_date=key[2],
                    strike=key[3],
                    option_type=key[4],
                    occurrence_count=occ,
                )
            )

        self.session.add(
            IngestionAuditRow(
                run_at=run_ist,
                dataset="option_chain_1m",
                raw_rows_seen=len(records),
                inserted_rows=inserted,
                duplicate_rows_detected=total_dups,
                stale_rows_detected=stale_count,
                lookahead_rejected=lookahead_rejected,
                duplicate_details_json=json.dumps(
                    [d.model_dump(mode="json") for d in duplicate_details[:100]]
                ),
            )
        )
        self.session.flush()
        return CaptureBatchSummary(
            bucket_time_ist=max_bucket,
            expiry_date=records[0].expiry_date,
            raw_option_rows=len(records),
            inserted_option_rows=inserted,
            duplicate_option_rows=total_dups,
            stale_option_rows=stale_count,
            futures_inserted=0,
            duplicate_details=duplicate_details,
        )

    def capture_once(
        self,
        expiry_date: date,
        *,
        as_of: Optional[datetime] = None,
    ) -> CaptureBatchSummary:
        """Fetch one option chain + futures tick from adapter and store atomically."""
        chain_rows = self.adapter.fetch_option_chain(expiry_date, as_of=as_of)
        summary = self.ingest_option_records(chain_rows, run_at=as_of)

        try:
            fut = self.adapter.fetch_futures_quote(expiry_date, as_of=as_of)
            fut_bucket = _floor_minute_ist(fut.event_time)
            exists = self.session.scalar(
                select(FuturesTickRow.id).where(
                    FuturesTickRow.event_time == fut_bucket,
                    FuturesTickRow.trading_symbol == fut.trading_symbol,
                )
            )
            if exists is None:
                self.session.add(
                    FuturesTickRow(
                        event_time=fut_bucket,
                        known_at=fut.known_at,
                        underlying=fut.underlying,
                        trading_symbol=fut.trading_symbol,
                        expiry_date=fut.expiry_date,
                        ltp=fut.ltp,
                        open=fut.open,
                        high=fut.high,
                        low=fut.low,
                        close=fut.close,
                        volume=fut.volume,
                        open_interest=fut.open_interest,
                        spot_price=fut.spot_price,
                        india_vix=fut.india_vix,
                        source=fut.source,
                    )
                )
                lot_rule = self.rules.get_lot_size_rule(fut.expiry_date)
                self._upsert_contract_master(
                    contract_id=fut.trading_symbol,
                    underlying=fut.underlying,
                    instrument_type="FUTIDX",
                    expiry_date=fut.expiry_date,
                    strike=None,
                    option_type=None,
                    lot_size=lot_rule.lot_size,
                    seen_at=fut.known_at,
                    source=fut.source,
                )
                summary.futures_inserted = 1
                self.session.flush()
        except Exception:
            summary.futures_inserted = 0

        return summary

    def record_replay_sequence(
        self,
        expiry_date: date,
        *,
        timestamps: Optional[list[datetime]] = None,
    ) -> list[CaptureBatchSummary]:
        """Step through available replay timestamps sequentially and record 1m snapshots."""
        if timestamps is None and isinstance(self.adapter, ReplayAdapter):
            timestamps = self.adapter.list_available_chain_poll_times(expiry_date=expiry_date)
        if not timestamps:
            return []
        summaries: list[CaptureBatchSummary] = []
        for ts in timestamps:
            summaries.append(self.capture_once(expiry_date, as_of=ts))
        return summaries

    def is_within_recording_window(self, now_ist: datetime, expiry_date: date) -> bool:
        """True if `now_ist` lies within active NSE session hours for the target contract."""
        dt = ensure_ist(now_ist)
        if not self.calendar.is_trading_day(dt.date()):
            return False
        kind = "expiring_index" if expiry_date == dt.date() else "non_expiring_fno"
        start_dt, end_dt = self.calendar.get_session_window(dt.date(), contract_kind=kind)
        return start_dt <= dt < end_dt

    def run_live_loop(
        self,
        expiry_date: date,
        *,
        max_polls: int = 375,
        poll_interval_sec: float = 60.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], datetime] = lambda: datetime.now(tz=IST),
    ) -> list[CaptureBatchSummary]:
        """Run bounded 1-minute live polling loop during active NSE trading window."""
        results: list[CaptureBatchSummary] = []
        for idx in range(max_polls):
            now_ist = ensure_ist(clock_fn())
            if self.is_within_recording_window(now_ist, expiry_date):
                results.append(self.capture_once(expiry_date, as_of=now_ist))
            self.mark_expired_contracts(now_ist)
            if idx + 1 < max_polls:
                sleep_fn(poll_interval_sec)
        return results

    def persist_snapshot_to_parquet(
        self,
        *,
        parquet_store: ParquetArchiveStore,
        partition_date: date,
        option_records: list[OptionChainMinuteRecord],
        futures_record: Optional[object] = None,
    ) -> dict[str, Optional[str]]:
        """Persist option-chain snapshots and near-month futures candles (with OI & known_at) to Parquet."""
        opt_path: Optional[str] = None
        fut_path: Optional[str] = None
        if option_records:
            rows = [r.model_dump(mode="python") for r in option_records]
            opt_path = str(parquet_store.write_partition("option_chain_1m", partition_date, rows))
        if futures_record is not None:
            f_row = (
                futures_record.model_dump(mode="python")
                if hasattr(futures_record, "model_dump")
                else dict(futures_record)  # type: ignore[arg-type]
            )
            fut_path = str(parquet_store.write_partition("futures_1m", partition_date, [f_row]))
        return {"option_chain_path": opt_path, "futures_path": fut_path}

    @staticmethod
    def get_recorded_session_stats(
        parquet_store: ParquetArchiveStore,
        *,
        dataset: str = "option_chain_1m",
        min_sessions_for_training: int = 250,
    ) -> dict[str, object]:
        """Count distinct recorded IST sessions and enforce the >=250-session gate for intraday F&O training."""
        ds_dir = parquet_store.base_dir / dataset
        dates: list[date] = []
        if ds_dir.exists():
            for part_dir in sorted(ds_dir.glob("date=*")):
                if (part_dir / "data.parquet").exists():
                    try:
                        dates.append(date.fromisoformat(part_dir.name.split("=", 1)[1]))
                    except ValueError:
                        continue
        count = len(set(dates))
        trainable = count >= min_sessions_for_training
        return {
            "recorded_sessions": count,
            "first_recorded_date": min(dates).isoformat() if dates else None,
            "last_recorded_date": max(dates).isoformat() if dates else None,
            "intraday_fno_features_trainable": trainable,
            "intraday_feature_set": "price_plus_intraday_fno" if trainable else "price_only",
            "min_sessions_required": min_sessions_for_training,
        }

    def ingest_futures_candles_if_configured(
        self,
        *,
        expiry_date: date,
        as_of: datetime,
        parquet_store: ParquetArchiveStore,
        credentials_configured: bool,
    ) -> dict[str, object]:
        """Credential-gated near-month futures snapshot/candle ingestion (skips cleanly without credentials)."""
        if not credentials_configured:
            return {"status": "SKIPPED_NO_CREDENTIALS", "rows_written": 0}
        fut = self.adapter.fetch_futures_quote(expiry_date, as_of=as_of)
        paths = self.persist_snapshot_to_parquet(
            parquet_store=parquet_store,
            partition_date=ensure_ist(as_of).date(),
            option_records=[],
            futures_record=fut,
        )
        return {"status": "INGESTED", "rows_written": 1, "futures_path": paths["futures_path"]}
