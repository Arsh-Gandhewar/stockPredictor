"""Pydantic v2 contracts for all Phase 1 market, macro, and quality-audit records."""

from datetime import date, datetime
from typing import Literal, Optional
from pydantic import BaseModel, Field

from nifty_fno.models.time_contracts import PointInTimeRecord, ScheduledEventBase


class CashBhavcopyRecord(PointInTimeRecord):
    trade_date: date
    symbol: str
    isin: Optional[str] = None
    series: str = "EQ"
    open: float
    high: float
    low: float
    close: float
    last: Optional[float] = None
    prev_close: Optional[float] = None
    volume: int = 0
    turnover_inr: float = 0.0
    trades_count: int = 0
    source: str = "nse_udiff_cm"


class FoBhavcopyRecord(PointInTimeRecord):
    trade_date: date
    instrument_type: Literal["FUTIDX", "FUTSTK", "OPTIDX", "OPTSTK"]
    symbol: str
    expiry_date: date
    strike: float = 0.0
    option_type: Literal["XX", "CE", "PE"] = "XX"
    open: float
    high: float
    low: float
    close: float
    settlement_price: float
    prev_close: Optional[float] = None
    contracts_traded: int = 0
    turnover_inr: float = 0.0
    open_interest: int = 0
    change_in_oi: int = 0
    source: str = "nse_udiff_fo"


class IndiaVixRecord(PointInTimeRecord):
    trade_date: date
    open: float
    high: float
    low: float
    close: float
    prev_close: Optional[float] = None
    source: str = "nse_vix"


class ConstituentWeightRecord(PointInTimeRecord):
    as_of_date: date
    index_name: str = "NIFTY 50"
    symbol: str
    company_name: Optional[str] = None
    weight_pct: Optional[float] = None
    sector: Optional[str] = None
    source: str = "niftyindices"
    notes: Optional[str] = None


class FiiDiiFlowRecord(PointInTimeRecord):
    trade_date: date
    category: Literal["FII", "DII"]
    buy_value_cr: float
    sell_value_cr: float
    net_value_cr: float
    source: str = "nse_fii_dii"


class ParticipantOiRecord(PointInTimeRecord):
    trade_date: date
    client_type: Literal["Client", "DII", "FII", "Pro"]
    fut_idx_long: int
    fut_idx_short: int
    fut_stk_long: int
    fut_stk_short: int
    opt_idx_call_long: int
    opt_idx_put_long: int
    opt_idx_call_short: int
    opt_idx_put_short: int
    total_long: int
    total_short: int
    source: str = "nse_participant_oi"


class GlobalCueRecord(PointInTimeRecord):
    symbol: str
    asset_class: Literal["us_index", "commodity", "fx", "gift_nifty"]
    status: Literal["AVAILABLE", "UNAVAILABLE", "DEGRADED"] = "AVAILABLE"
    open: Optional[float] = None
    high: Optional[float] = None
    low: Optional[float] = None
    close: Optional[float] = None
    prev_close: Optional[float] = None
    source: str
    unavailable_reason: Optional[str] = None


class MacroEventRecord(ScheduledEventBase):
    event_id: str
    title: str
    category: str
    country: str
    source: str
    impact: Literal["HIGH", "MEDIUM", "LOW"] = "HIGH"


class ContractMetadataRecord(BaseModel):
    contract_id: str
    underlying: str = "NIFTY"
    instrument_type: Literal["FUTIDX", "OPTIDX"]
    expiry_date: date
    strike: Optional[float] = None
    option_type: Optional[Literal["CE", "PE"]] = None
    lot_size: int
    first_seen_at: datetime
    last_seen_at: datetime
    expired_at: Optional[datetime] = None
    is_expired: bool = False
    source: str = "groww"


class FuturesTickRecord(PointInTimeRecord):
    underlying: str = "NIFTY"
    trading_symbol: str
    expiry_date: date
    ltp: float
    open: Optional[float] = None
    high: Optional[float] = None
    low: Optional[float] = None
    close: Optional[float] = None
    volume: Optional[int] = None
    open_interest: Optional[int] = None
    spot_price: Optional[float] = None
    india_vix: Optional[float] = None
    source: str = "groww"


class OptionChainMinuteRecord(PointInTimeRecord):
    underlying: str = "NIFTY"
    expiry_date: date
    strike: float
    option_type: Literal["CE", "PE"]
    ltp: Optional[float] = None
    bid: Optional[float] = None
    ask: Optional[float] = None
    volume: Optional[int] = None
    open_interest: Optional[int] = None
    oi_change: Optional[int] = None
    iv: Optional[float] = None
    delta: Optional[float] = None
    gamma: Optional[float] = None
    theta: Optional[float] = None
    vega: Optional[float] = None
    spot_price: Optional[float] = None
    futures_price: Optional[float] = None
    lot_size: int
    source: str = "groww"


class DataGapWindow(BaseModel):
    gap_start_ist: datetime
    gap_end_ist: datetime
    missing_minutes: int


class DuplicateRecordDetail(BaseModel):
    event_time_ist: datetime
    expiry_date: date
    strike: float
    option_type: str
    occurrence_count: int


class DataQualityReport(BaseModel):
    generated_at_ist: datetime
    session_start_ist: datetime
    session_end_ist: datetime
    expected_minutes: int
    observed_minutes: int
    missing_minutes_count: int
    gaps: list[DataGapWindow] = Field(default_factory=list)
    total_raw_rows_seen: int = 0
    stored_unique_rows: int = 0
    duplicate_rows_detected: int = 0
    duplicates: list[DuplicateRecordDetail] = Field(default_factory=list)
    stale_rows_count: int = 0
    lookahead_violations_count: int = 0
    source_coverage: dict[str, dict[str, object]] = Field(default_factory=dict)
