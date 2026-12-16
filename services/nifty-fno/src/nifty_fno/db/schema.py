"""SQLAlchemy 2.0 ORM schema with strict event_time, known_at, and zero survivorship bias."""

from datetime import date, datetime
from typing import Optional
from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    Float,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    TypeDecorator,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from nifty_fno.models.time_contracts import IST, UTC, ensure_ist


class TZDateTime(TypeDecorator):
    """Stores timezone-aware UTC timestamps and always returns IST-aware datetimes."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value: Optional[datetime], dialect) -> Optional[datetime]:
        if value is None:
            return None
        return ensure_ist(value).astimezone(UTC)

    def process_result_value(self, value: Optional[datetime], dialect) -> Optional[datetime]:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC).astimezone(IST)
        return value.astimezone(IST)


class Base(DeclarativeBase):
    pass


class ContractMasterRow(Base):
    """Preserves active and expired derivative contracts permanently (zero survivorship bias)."""

    __tablename__ = "contract_master"

    contract_id: Mapped[str] = mapped_column(String(80), primary_key=True)
    underlying: Mapped[str] = mapped_column(String(24), nullable=False, index=True)
    instrument_type: Mapped[str] = mapped_column(String(12), nullable=False)
    expiry_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    strike: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    option_type: Mapped[Optional[str]] = mapped_column(String(4), nullable=True)
    lot_size: Mapped[int] = mapped_column(Integer, nullable=False)
    first_seen_at: Mapped[datetime] = mapped_column(TZDateTime, nullable=False)
    last_seen_at: Mapped[datetime] = mapped_column(TZDateTime, nullable=False)
    expired_at: Mapped[Optional[datetime]] = mapped_column(TZDateTime, nullable=True)
    is_expired: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    source: Mapped[str] = mapped_column(String(40), nullable=False)


class OptionChain1mRow(Base):
    """1-minute point-in-time NIFTY option chain snapshots (TimescaleDB hypertable target)."""

    __tablename__ = "option_chain_1m"
    __table_args__ = (
        UniqueConstraint(
            "event_time",
            "underlying",
            "expiry_date",
            "strike",
            "option_type",
            name="uq_option_chain_1m_point",
        ),
        Index("ix_option_chain_1m_known_at", "known_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_time: Mapped[datetime] = mapped_column(TZDateTime, nullable=False, index=True)
    known_at: Mapped[datetime] = mapped_column(TZDateTime, nullable=False)
    underlying: Mapped[str] = mapped_column(String(24), nullable=False, default="NIFTY")
    expiry_date: Mapped[date] = mapped_column(Date, nullable=False)
    strike: Mapped[float] = mapped_column(Float, nullable=False)
    option_type: Mapped[str] = mapped_column(String(4), nullable=False)
    ltp: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    bid: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    ask: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    volume: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    open_interest: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    oi_change: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    iv: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    delta: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    gamma: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    theta: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    vega: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    spot_price: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    futures_price: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    lot_size: Mapped[int] = mapped_column(Integer, nullable=False)
    source: Mapped[str] = mapped_column(String(40), nullable=False)


class FuturesTickRow(Base):
    """1-minute NIFTY futures and spot snapshots."""

    __tablename__ = "futures_ticks_1m"
    __table_args__ = (
        UniqueConstraint("event_time", "trading_symbol", name="uq_futures_ticks_1m"),
        Index("ix_futures_ticks_1m_known_at", "known_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_time: Mapped[datetime] = mapped_column(TZDateTime, nullable=False, index=True)
    known_at: Mapped[datetime] = mapped_column(TZDateTime, nullable=False)
    underlying: Mapped[str] = mapped_column(String(24), nullable=False)
    trading_symbol: Mapped[str] = mapped_column(String(64), nullable=False)
    expiry_date: Mapped[date] = mapped_column(Date, nullable=False)
    ltp: Mapped[float] = mapped_column(Float, nullable=False)
    open: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    high: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    low: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    close: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    volume: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    open_interest: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    spot_price: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    india_vix: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    source: Mapped[str] = mapped_column(String(40), nullable=False)


class CashBhavcopyRow(Base):
    __tablename__ = "cash_bhavcopy"
    __table_args__ = (
        UniqueConstraint("trade_date", "symbol", "series", name="uq_cash_bhavcopy"),
        Index("ix_cash_bhavcopy_known_at", "known_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_time: Mapped[datetime] = mapped_column(TZDateTime, nullable=False, index=True)
    known_at: Mapped[datetime] = mapped_column(TZDateTime, nullable=False)
    trade_date: Mapped[date] = mapped_column(Date, nullable=False)
    symbol: Mapped[str] = mapped_column(String(32), nullable=False)
    isin: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    series: Mapped[str] = mapped_column(String(12), nullable=False)
    open: Mapped[float] = mapped_column(Float, nullable=False)
    high: Mapped[float] = mapped_column(Float, nullable=False)
    low: Mapped[float] = mapped_column(Float, nullable=False)
    close: Mapped[float] = mapped_column(Float, nullable=False)
    last: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    prev_close: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    volume: Mapped[int] = mapped_column(Integer, nullable=False)
    turnover_inr: Mapped[float] = mapped_column(Float, nullable=False)
    trades_count: Mapped[int] = mapped_column(Integer, nullable=False)
    source: Mapped[str] = mapped_column(String(40), nullable=False)


class FoBhavcopyRow(Base):
    __tablename__ = "fo_bhavcopy"
    __table_args__ = (
        UniqueConstraint(
            "trade_date",
            "instrument_type",
            "symbol",
            "expiry_date",
            "strike",
            "option_type",
            name="uq_fo_bhavcopy",
        ),
        Index("ix_fo_bhavcopy_known_at", "known_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_time: Mapped[datetime] = mapped_column(TZDateTime, nullable=False, index=True)
    known_at: Mapped[datetime] = mapped_column(TZDateTime, nullable=False)
    trade_date: Mapped[date] = mapped_column(Date, nullable=False)
    instrument_type: Mapped[str] = mapped_column(String(12), nullable=False)
    symbol: Mapped[str] = mapped_column(String(32), nullable=False)
    expiry_date: Mapped[date] = mapped_column(Date, nullable=False)
    strike: Mapped[float] = mapped_column(Float, nullable=False)
    option_type: Mapped[str] = mapped_column(String(4), nullable=False)
    open: Mapped[float] = mapped_column(Float, nullable=False)
    high: Mapped[float] = mapped_column(Float, nullable=False)
    low: Mapped[float] = mapped_column(Float, nullable=False)
    close: Mapped[float] = mapped_column(Float, nullable=False)
    settlement_price: Mapped[float] = mapped_column(Float, nullable=False)
    prev_close: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    contracts_traded: Mapped[int] = mapped_column(Integer, nullable=False)
    turnover_inr: Mapped[float] = mapped_column(Float, nullable=False)
    open_interest: Mapped[int] = mapped_column(Integer, nullable=False)
    change_in_oi: Mapped[int] = mapped_column(Integer, nullable=False)
    source: Mapped[str] = mapped_column(String(40), nullable=False)


class IndiaVixRow(Base):
    __tablename__ = "india_vix"
    __table_args__ = (UniqueConstraint("trade_date", name="uq_india_vix_date"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_time: Mapped[datetime] = mapped_column(TZDateTime, nullable=False, index=True)
    known_at: Mapped[datetime] = mapped_column(TZDateTime, nullable=False, index=True)
    trade_date: Mapped[date] = mapped_column(Date, nullable=False)
    open: Mapped[float] = mapped_column(Float, nullable=False)
    high: Mapped[float] = mapped_column(Float, nullable=False)
    low: Mapped[float] = mapped_column(Float, nullable=False)
    close: Mapped[float] = mapped_column(Float, nullable=False)
    prev_close: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    source: Mapped[str] = mapped_column(String(40), nullable=False)


class ConstituentWeightRow(Base):
    __tablename__ = "constituent_weights"
    __table_args__ = (
        UniqueConstraint("as_of_date", "index_name", "symbol", name="uq_constituent_weight"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_time: Mapped[datetime] = mapped_column(TZDateTime, nullable=False)
    known_at: Mapped[datetime] = mapped_column(TZDateTime, nullable=False, index=True)
    as_of_date: Mapped[date] = mapped_column(Date, nullable=False)
    index_name: Mapped[str] = mapped_column(String(32), nullable=False)
    symbol: Mapped[str] = mapped_column(String(32), nullable=False)
    company_name: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    weight_pct: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    sector: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    source: Mapped[str] = mapped_column(String(40), nullable=False)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)


class FiiDiiFlowRow(Base):
    __tablename__ = "fii_dii_flows"
    __table_args__ = (UniqueConstraint("trade_date", "category", name="uq_fii_dii_flow"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_time: Mapped[datetime] = mapped_column(TZDateTime, nullable=False)
    known_at: Mapped[datetime] = mapped_column(TZDateTime, nullable=False, index=True)
    trade_date: Mapped[date] = mapped_column(Date, nullable=False)
    category: Mapped[str] = mapped_column(String(12), nullable=False)
    buy_value_cr: Mapped[float] = mapped_column(Float, nullable=False)
    sell_value_cr: Mapped[float] = mapped_column(Float, nullable=False)
    net_value_cr: Mapped[float] = mapped_column(Float, nullable=False)
    source: Mapped[str] = mapped_column(String(40), nullable=False)


class ParticipantOiRow(Base):
    __tablename__ = "participant_oi"
    __table_args__ = (UniqueConstraint("trade_date", "client_type", name="uq_participant_oi"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_time: Mapped[datetime] = mapped_column(TZDateTime, nullable=False)
    known_at: Mapped[datetime] = mapped_column(TZDateTime, nullable=False, index=True)
    trade_date: Mapped[date] = mapped_column(Date, nullable=False)
    client_type: Mapped[str] = mapped_column(String(20), nullable=False)
    fut_idx_long: Mapped[int] = mapped_column(Integer, nullable=False)
    fut_idx_short: Mapped[int] = mapped_column(Integer, nullable=False)
    fut_stk_long: Mapped[int] = mapped_column(Integer, nullable=False)
    fut_stk_short: Mapped[int] = mapped_column(Integer, nullable=False)
    opt_idx_call_long: Mapped[int] = mapped_column(Integer, nullable=False)
    opt_idx_put_long: Mapped[int] = mapped_column(Integer, nullable=False)
    opt_idx_call_short: Mapped[int] = mapped_column(Integer, nullable=False)
    opt_idx_put_short: Mapped[int] = mapped_column(Integer, nullable=False)
    total_long: Mapped[int] = mapped_column(Integer, nullable=False)
    total_short: Mapped[int] = mapped_column(Integer, nullable=False)
    source: Mapped[str] = mapped_column(String(40), nullable=False)


class GlobalCueRow(Base):
    __tablename__ = "global_cues"
    __table_args__ = (UniqueConstraint("event_time", "symbol", "source", name="uq_global_cues"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_time: Mapped[datetime] = mapped_column(TZDateTime, nullable=False, index=True)
    known_at: Mapped[datetime] = mapped_column(TZDateTime, nullable=False, index=True)
    symbol: Mapped[str] = mapped_column(String(32), nullable=False)
    asset_class: Mapped[str] = mapped_column(String(24), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    open: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    high: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    low: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    close: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    prev_close: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    source: Mapped[str] = mapped_column(String(40), nullable=False)
    unavailable_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)


class MacroEventRow(Base):
    __tablename__ = "macro_events"

    event_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    event_time: Mapped[datetime] = mapped_column(TZDateTime, nullable=False, index=True)
    known_at: Mapped[datetime] = mapped_column(TZDateTime, nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    category: Mapped[str] = mapped_column(String(40), nullable=False)
    country: Mapped[str] = mapped_column(String(16), nullable=False)
    source: Mapped[str] = mapped_column(String(64), nullable=False)
    impact: Mapped[str] = mapped_column(String(16), nullable=False)


class IngestionAuditRow(Base):
    """Logs raw ingest counts, duplicates detected, and stale rows per batch for Phase 1 quality reports."""

    __tablename__ = "ingestion_audits"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_at: Mapped[datetime] = mapped_column(TZDateTime, nullable=False, index=True)
    dataset: Mapped[str] = mapped_column(String(48), nullable=False, index=True)
    raw_rows_seen: Mapped[int] = mapped_column(Integer, nullable=False)
    inserted_rows: Mapped[int] = mapped_column(Integer, nullable=False)
    duplicate_rows_detected: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    stale_rows_detected: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    lookahead_rejected: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    duplicate_details_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
