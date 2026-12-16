"""Database repository with duplicate tracking and ingestion audit trails."""

from dataclasses import dataclass, field
from datetime import datetime
import json
from typing import Any, Callable, Sequence, TypeVar
from sqlalchemy import select
from sqlalchemy.orm import Session

from nifty_fno.db.schema import (
    CashBhavcopyRow,
    ConstituentWeightRow,
    FiiDiiFlowRow,
    FoBhavcopyRow,
    GlobalCueRow,
    IndiaVixRow,
    IngestionAuditRow,
    MacroEventRow,
    ParticipantOiRow,
)
from nifty_fno.models.market_records import (
    CashBhavcopyRecord,
    ConstituentWeightRecord,
    FiiDiiFlowRecord,
    FoBhavcopyRecord,
    GlobalCueRecord,
    IndiaVixRecord,
    MacroEventRecord,
    ParticipantOiRecord,
)
from nifty_fno.models.time_contracts import IST, TemporalRecord


R = TypeVar("R", bound=TemporalRecord)


@dataclass
class BatchIngestResult:
    dataset: str
    raw_rows_seen: int
    inserted_rows: int
    duplicate_rows_detected: int
    duplicate_keys: list[str] = field(default_factory=list)


class Phase1Repository:
    """Idempotent persistence layer recording duplicate and gap audit evidence."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def _ingest_unique_batch(
        self,
        *,
        dataset: str,
        records: Sequence[R],
        key_fn: Callable[[R], tuple[Any, ...]],
        existing_keys: set[tuple[Any, ...]],
        row_factory: Callable[[R], Any],
    ) -> BatchIngestResult:
        seen_in_batch: set[tuple[Any, ...]] = set()
        dup_keys: list[str] = []
        inserted = 0

        for rec in records:
            key = key_fn(rec)
            if key in seen_in_batch or key in existing_keys:
                dup_keys.append(str(key))
                continue
            seen_in_batch.add(key)
            existing_keys.add(key)
            self.session.add(row_factory(rec))
            inserted += 1

        dup_count = len(dup_keys)
        self.session.add(
            IngestionAuditRow(
                run_at=datetime.now(tz=IST),
                dataset=dataset,
                raw_rows_seen=len(records),
                inserted_rows=inserted,
                duplicate_rows_detected=dup_count,
                duplicate_details_json=json.dumps(dup_keys[:50]),
            )
        )
        self.session.flush()
        return BatchIngestResult(
            dataset=dataset,
            raw_rows_seen=len(records),
            inserted_rows=inserted,
            duplicate_rows_detected=dup_count,
            duplicate_keys=dup_keys,
        )

    def save_cash_bhavcopy(self, records: Sequence[CashBhavcopyRecord]) -> BatchIngestResult:
        existing = set(
            self.session.execute(
                select(CashBhavcopyRow.trade_date, CashBhavcopyRow.symbol, CashBhavcopyRow.series)
            ).all()
        )
        return self._ingest_unique_batch(
            dataset="cash_bhavcopy",
            records=records,
            key_fn=lambda r: (r.trade_date, r.symbol, r.series),
            existing_keys=existing,
            row_factory=lambda r: CashBhavcopyRow(**r.model_dump()),
        )

    def save_fo_bhavcopy(self, records: Sequence[FoBhavcopyRecord]) -> BatchIngestResult:
        existing = set(
            self.session.execute(
                select(
                    FoBhavcopyRow.trade_date,
                    FoBhavcopyRow.instrument_type,
                    FoBhavcopyRow.symbol,
                    FoBhavcopyRow.expiry_date,
                    FoBhavcopyRow.strike,
                    FoBhavcopyRow.option_type,
                )
            ).all()
        )
        return self._ingest_unique_batch(
            dataset="fo_bhavcopy",
            records=records,
            key_fn=lambda r: (
                r.trade_date,
                r.instrument_type,
                r.symbol,
                r.expiry_date,
                r.strike,
                r.option_type,
            ),
            existing_keys=existing,
            row_factory=lambda r: FoBhavcopyRow(**r.model_dump()),
        )

    def save_india_vix(self, records: Sequence[IndiaVixRecord]) -> BatchIngestResult:
        existing = {(row[0],) for row in self.session.execute(select(IndiaVixRow.trade_date)).all()}
        return self._ingest_unique_batch(
            dataset="india_vix",
            records=records,
            key_fn=lambda r: (r.trade_date,),
            existing_keys=existing,
            row_factory=lambda r: IndiaVixRow(**r.model_dump()),
        )

    def save_constituent_weights(self, records: Sequence[ConstituentWeightRecord]) -> BatchIngestResult:
        existing = set(
            self.session.execute(
                select(
                    ConstituentWeightRow.as_of_date,
                    ConstituentWeightRow.index_name,
                    ConstituentWeightRow.symbol,
                )
            ).all()
        )
        return self._ingest_unique_batch(
            dataset="constituent_weights",
            records=records,
            key_fn=lambda r: (r.as_of_date, r.index_name, r.symbol),
            existing_keys=existing,
            row_factory=lambda r: ConstituentWeightRow(**r.model_dump()),
        )

    def save_fii_dii_flows(self, records: Sequence[FiiDiiFlowRecord]) -> BatchIngestResult:
        existing = set(
            self.session.execute(select(FiiDiiFlowRow.trade_date, FiiDiiFlowRow.category)).all()
        )
        return self._ingest_unique_batch(
            dataset="fii_dii_flows",
            records=records,
            key_fn=lambda r: (r.trade_date, r.category),
            existing_keys=existing,
            row_factory=lambda r: FiiDiiFlowRow(**r.model_dump()),
        )

    def save_participant_oi(self, records: Sequence[ParticipantOiRecord]) -> BatchIngestResult:
        existing = set(
            self.session.execute(select(ParticipantOiRow.trade_date, ParticipantOiRow.client_type)).all()
        )
        return self._ingest_unique_batch(
            dataset="participant_oi",
            records=records,
            key_fn=lambda r: (r.trade_date, r.client_type),
            existing_keys=existing,
            row_factory=lambda r: ParticipantOiRow(**r.model_dump()),
        )

    def save_global_cues(self, records: Sequence[GlobalCueRecord]) -> BatchIngestResult:
        existing = set(
            self.session.execute(
                select(GlobalCueRow.event_time, GlobalCueRow.symbol, GlobalCueRow.source)
            ).all()
        )
        return self._ingest_unique_batch(
            dataset="global_cues",
            records=records,
            key_fn=lambda r: (r.event_time, r.symbol, r.source),
            existing_keys=existing,
            row_factory=lambda r: GlobalCueRow(**r.model_dump()),
        )

    def save_macro_events(self, records: Sequence[MacroEventRecord]) -> BatchIngestResult:
        existing = {(row[0],) for row in self.session.execute(select(MacroEventRow.event_id)).all()}
        return self._ingest_unique_batch(
            dataset="macro_events",
            records=records,
            key_fn=lambda r: (r.event_id,),
            existing_keys=existing,
            row_factory=lambda r: MacroEventRow(**r.model_dump()),
        )
