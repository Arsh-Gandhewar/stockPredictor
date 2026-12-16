"""SQLAlchemy 2.0 ORM schema covering all 20 required tables with full signal lineage."""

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


# ── 1. market_ticks ──────────────────────────────────────────────────────────
class MarketTickRow(Base):
    __tablename__ = "market_ticks"
    __table_args__ = (
        Index("ix_market_ticks_symbol_time", "symbol", "event_time"),
        Index("ix_market_ticks_known_at", "known_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_time: Mapped[datetime] = mapped_column(TZDateTime, nullable=False, index=True)
    known_at: Mapped[datetime] = mapped_column(TZDateTime, nullable=False)
    symbol: Mapped[str] = mapped_column(String(48), nullable=False)
    segment: Mapped[str] = mapped_column(String(16), nullable=False)
    ltp: Mapped[float] = mapped_column(Float, nullable=False)
    bid: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    ask: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    bid_qty: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    ask_qty: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    volume: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    open_interest: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    source: Mapped[str] = mapped_column(String(40), nullable=False)
    is_demo: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)


# ── 2. ohlc_candles ──────────────────────────────────────────────────────────
class OhlcCandleRow(Base):
    __tablename__ = "ohlc_candles"
    __table_args__ = (
        UniqueConstraint("symbol", "segment", "timeframe", "event_time", name="uq_ohlc_candle"),
        Index("ix_ohlc_candles_known_at", "known_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_time: Mapped[datetime] = mapped_column(TZDateTime, nullable=False, index=True)
    known_at: Mapped[datetime] = mapped_column(TZDateTime, nullable=False)
    symbol: Mapped[str] = mapped_column(String(48), nullable=False)
    segment: Mapped[str] = mapped_column(String(16), nullable=False)
    timeframe: Mapped[str] = mapped_column(String(12), nullable=False)
    open: Mapped[float] = mapped_column(Float, nullable=False)
    high: Mapped[float] = mapped_column(Float, nullable=False)
    low: Mapped[float] = mapped_column(Float, nullable=False)
    close: Mapped[float] = mapped_column(Float, nullable=False)
    volume: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    open_interest: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    source: Mapped[str] = mapped_column(String(40), nullable=False)
    is_demo: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)


# ── 3. option_chain_snapshots ────────────────────────────────────────────────
class OptionChainSnapshotRow(Base):
    """1-minute / snapshot NIFTY option chain table (TimescaleDB hypertable)."""

    __tablename__ = "option_chain_snapshots"
    __table_args__ = (
        UniqueConstraint(
            "event_time",
            "underlying",
            "expiry_date",
            "strike",
            "option_type",
            name="uq_option_chain_snapshot_point",
        ),
        Index("ix_option_chain_snapshots_known_at", "known_at"),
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
    bid_qty: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    ask_qty: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    volume: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    open_interest: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    oi_change: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    iv: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    delta: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    gamma: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    theta: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    vega: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    rho: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    spot_price: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    futures_price: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    lot_size: Mapped[int] = mapped_column(Integer, nullable=False)
    source: Mapped[str] = mapped_column(String(40), nullable=False)
    is_demo: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)


# ── 4. options_contracts ─────────────────────────────────────────────────────
class OptionsContractRow(Base):
    __tablename__ = "options_contracts"

    contract_symbol: Mapped[str] = mapped_column(String(64), primary_key=True)
    underlying: Mapped[str] = mapped_column(String(24), nullable=False, index=True)
    expiry_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    strike: Mapped[float] = mapped_column(Float, nullable=False)
    option_type: Mapped[str] = mapped_column(String(4), nullable=False)
    lot_size: Mapped[int] = mapped_column(Integer, nullable=False)
    tick_size: Mapped[float] = mapped_column(Float, nullable=False, default=0.05)
    exchange: Mapped[str] = mapped_column(String(12), nullable=False, default="NSE")
    is_expired: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    listed_at: Mapped[datetime] = mapped_column(TZDateTime, nullable=False)
    expired_at: Mapped[Optional[datetime]] = mapped_column(TZDateTime, nullable=True)


# ── 5. contract_master ───────────────────────────────────────────────────────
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


# ── 6. futures_data ──────────────────────────────────────────────────────────
class FuturesDataRow(Base):
    __tablename__ = "futures_data"
    __table_args__ = (
        UniqueConstraint("event_time", "trading_symbol", name="uq_futures_data_point"),
        Index("ix_futures_data_known_at", "known_at"),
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
    basis: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    india_vix: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    source: Mapped[str] = mapped_column(String(40), nullable=False)
    is_demo: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)


# ── 7. market_features ───────────────────────────────────────────────────────
class MarketFeatureRow(Base):
    __tablename__ = "market_features"
    __table_args__ = (
        UniqueConstraint("event_time", "horizon", "feature_version", name="uq_market_features"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_time: Mapped[datetime] = mapped_column(TZDateTime, nullable=False, index=True)
    known_at: Mapped[datetime] = mapped_column(TZDateTime, nullable=False, index=True)
    horizon: Mapped[str] = mapped_column(String(16), nullable=False)
    feature_version: Mapped[str] = mapped_column(String(32), nullable=False)
    feature_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    features_json: Mapped[str] = mapped_column(Text, nullable=False)
    missing_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)


# ── 8. technical_indicators ──────────────────────────────────────────────────
class TechnicalIndicatorRow(Base):
    __tablename__ = "technical_indicators"
    __table_args__ = (
        UniqueConstraint("symbol", "timeframe", "event_time", name="uq_technical_indicators"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_time: Mapped[datetime] = mapped_column(TZDateTime, nullable=False, index=True)
    known_at: Mapped[datetime] = mapped_column(TZDateTime, nullable=False, index=True)
    symbol: Mapped[str] = mapped_column(String(32), nullable=False)
    timeframe: Mapped[str] = mapped_column(String(12), nullable=False)
    indicators_json: Mapped[str] = mapped_column(Text, nullable=False)


# ── 9. volatility_features ───────────────────────────────────────────────────
class VolatilityFeatureRow(Base):
    __tablename__ = "volatility_features"
    __table_args__ = (UniqueConstraint("event_time", "underlying", name="uq_volatility_features"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_time: Mapped[datetime] = mapped_column(TZDateTime, nullable=False, index=True)
    known_at: Mapped[datetime] = mapped_column(TZDateTime, nullable=False, index=True)
    underlying: Mapped[str] = mapped_column(String(24), nullable=False, default="NIFTY")
    india_vix: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    atm_iv: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    rv_20: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    parkinson_rv: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    garman_klass_rv: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    iv_minus_rv: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    iv_skew: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    iv_term_slope: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    iv_percentile: Mapped[Optional[float]] = mapped_column(Float, nullable=True)


# ── 10. market_breadth ───────────────────────────────────────────────────────
class MarketBreadthRow(Base):
    __tablename__ = "market_breadth"
    __table_args__ = (UniqueConstraint("event_time", "index_name", name="uq_market_breadth"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_time: Mapped[datetime] = mapped_column(TZDateTime, nullable=False, index=True)
    known_at: Mapped[datetime] = mapped_column(TZDateTime, nullable=False, index=True)
    index_name: Mapped[str] = mapped_column(String(24), nullable=False, default="NIFTY 50")
    advancing: Mapped[int] = mapped_column(Integer, nullable=False)
    declining: Mapped[int] = mapped_column(Integer, nullable=False)
    unchanged: Mapped[int] = mapped_column(Integer, nullable=False)
    ad_ratio: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    pct_above_ema20: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    pct_above_vwap: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    weighted_contrib_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")


# ── 11. news_events ──────────────────────────────────────────────────────────
class NewsEventRow(Base):
    __tablename__ = "news_events"

    news_id: Mapped[str] = mapped_column(String(80), primary_key=True)
    event_time: Mapped[datetime] = mapped_column(TZDateTime, nullable=False, index=True)
    known_at: Mapped[datetime] = mapped_column(TZDateTime, nullable=False, index=True)
    headline: Mapped[str] = mapped_column(Text, nullable=False)
    source: Mapped[str] = mapped_column(String(64), nullable=False)
    category: Mapped[str] = mapped_column(String(40), nullable=False)
    sentiment_label: Mapped[str] = mapped_column(String(16), nullable=False)
    sentiment_score: Mapped[float] = mapped_column(Float, nullable=False)
    importance: Mapped[str] = mapped_column(String(16), nullable=False)
    relevance: Mapped[float] = mapped_column(Float, nullable=False)
    nlp_model: Mapped[str] = mapped_column(String(64), nullable=False)


# ── 12. economic_events ──────────────────────────────────────────────────────
class EconomicEventRow(Base):
    __tablename__ = "economic_events"

    event_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    event_time: Mapped[datetime] = mapped_column(TZDateTime, nullable=False, index=True)
    known_at: Mapped[datetime] = mapped_column(TZDateTime, nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    category: Mapped[str] = mapped_column(String(40), nullable=False)
    country: Mapped[str] = mapped_column(String(16), nullable=False)
    source: Mapped[str] = mapped_column(String(64), nullable=False)
    impact: Mapped[str] = mapped_column(String(16), nullable=False)


# ── 13. model_predictions ────────────────────────────────────────────────────
class ModelPredictionRow(Base):
    __tablename__ = "model_predictions"
    __table_args__ = (Index("ix_model_predictions_horizon_time", "horizon", "decision_time"),)

    prediction_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    decision_time: Mapped[datetime] = mapped_column(TZDateTime, nullable=False, index=True)
    known_at: Mapped[datetime] = mapped_column(TZDateTime, nullable=False)
    horizon: Mapped[str] = mapped_column(String(16), nullable=False)
    model_version: Mapped[str] = mapped_column(String(48), nullable=False)
    feature_version: Mapped[str] = mapped_column(String(32), nullable=False)
    feature_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    prob_up: Mapped[float] = mapped_column(Float, nullable=False)
    prob_down: Mapped[float] = mapped_column(Float, nullable=False)
    prob_sideways: Mapped[float] = mapped_column(Float, nullable=False)
    expected_return: Mapped[float] = mapped_column(Float, nullable=False)
    expected_range_pct: Mapped[float] = mapped_column(Float, nullable=False)
    volatility_forecast: Mapped[float] = mapped_column(Float, nullable=False)
    regime_label: Mapped[str] = mapped_column(String(32), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    raw_outputs_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    is_demo: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)


# ── 14. generated_signals ────────────────────────────────────────────────────
class GeneratedSignalRow(Base):
    __tablename__ = "generated_signals"
    __table_args__ = (Index("ix_generated_signals_horizon_time", "horizon", "decision_time"),)

    signal_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    prediction_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    decision_time: Mapped[datetime] = mapped_column(TZDateTime, nullable=False, index=True)
    expires_at: Mapped[datetime] = mapped_column(TZDateTime, nullable=False)
    horizon: Mapped[str] = mapped_column(String(16), nullable=False)
    action: Mapped[str] = mapped_column(String(16), nullable=False)  # BUY_CE / BUY_PE / NO_TRADE
    underlying_price: Mapped[float] = mapped_column(Float, nullable=False)
    instrument: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    option_type: Mapped[Optional[str]] = mapped_column(String(4), nullable=True)
    strike: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    expiry_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    entry_low: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    entry_high: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    stop_loss: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    target_1: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    target_2: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    holding_period_label: Mapped[str] = mapped_column(String(32), nullable=False)
    prob_target_before_sl: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    expected_gross_return: Mapped[float] = mapped_column(Float, nullable=False)
    expected_net_return: Mapped[float] = mapped_column(Float, nullable=False)
    estimated_costs_inr: Mapped[float] = mapped_column(Float, nullable=False)
    max_capital_exposure_inr: Mapped[float] = mapped_column(Float, nullable=False)
    regime: Mapped[str] = mapped_column(String(32), nullable=False)
    iv_condition: Mapped[str] = mapped_column(String(32), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    reasons_json: Mapped[str] = mapped_column(Text, nullable=False)
    invalidation_json: Mapped[str] = mapped_column(Text, nullable=False)
    model_version: Mapped[str] = mapped_column(String(48), nullable=False)
    feature_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    is_demo: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)


# ── 15. signal_outcomes ──────────────────────────────────────────────────────
class SignalOutcomeRow(Base):
    __tablename__ = "signal_outcomes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    signal_id: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, index=True)
    evaluated_at: Mapped[datetime] = mapped_column(TZDateTime, nullable=False)
    realized_pnl_inr: Mapped[float] = mapped_column(Float, nullable=False)
    realized_return_pct: Mapped[float] = mapped_column(Float, nullable=False)
    hit_target_1: Mapped[bool] = mapped_column(Boolean, nullable=False)
    hit_target_2: Mapped[bool] = mapped_column(Boolean, nullable=False)
    hit_stop_loss: Mapped[bool] = mapped_column(Boolean, nullable=False)
    exit_reason: Mapped[str] = mapped_column(String(40), nullable=False)
    holding_minutes: Mapped[int] = mapped_column(Integer, nullable=False)


# ── 16. paper_trades ─────────────────────────────────────────────────────────
class PaperTradeRow(Base):
    __tablename__ = "paper_trades"

    trade_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    signal_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True)
    opened_at: Mapped[datetime] = mapped_column(TZDateTime, nullable=False, index=True)
    closed_at: Mapped[Optional[datetime]] = mapped_column(TZDateTime, nullable=True)
    instrument: Mapped[str] = mapped_column(String(64), nullable=False)
    option_type: Mapped[str] = mapped_column(String(8), nullable=False)
    lots: Mapped[int] = mapped_column(Integer, nullable=False)
    lot_size: Mapped[int] = mapped_column(Integer, nullable=False)
    entry_price: Mapped[float] = mapped_column(Float, nullable=False)
    exit_price: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    stop_loss: Mapped[float] = mapped_column(Float, nullable=False)
    target_1: Mapped[float] = mapped_column(Float, nullable=False)
    charges_inr: Mapped[float] = mapped_column(Float, nullable=False)
    slippage_inr: Mapped[float] = mapped_column(Float, nullable=False)
    net_pnl_inr: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    risk_notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    is_demo: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)


# ── 17. backtest_results ─────────────────────────────────────────────────────
class BacktestResultRow(Base):
    __tablename__ = "backtest_results"

    run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(TZDateTime, nullable=False, index=True)
    horizon: Mapped[str] = mapped_column(String(16), nullable=False)
    model_version: Mapped[str] = mapped_column(String(48), nullable=False)
    start_date: Mapped[date] = mapped_column(Date, nullable=False)
    end_date: Mapped[date] = mapped_column(Date, nullable=False)
    rule_period: Mapped[str] = mapped_column(String(32), nullable=False)
    trades_count: Mapped[int] = mapped_column(Integer, nullable=False)
    win_rate: Mapped[float] = mapped_column(Float, nullable=False)
    profit_factor: Mapped[float] = mapped_column(Float, nullable=False)
    expectancy_inr: Mapped[float] = mapped_column(Float, nullable=False)
    net_pnl_inr: Mapped[float] = mapped_column(Float, nullable=False)
    max_drawdown_pct: Mapped[float] = mapped_column(Float, nullable=False)
    brier_score: Mapped[float] = mapped_column(Float, nullable=False)
    log_loss: Mapped[float] = mapped_column(Float, nullable=False)
    directional_accuracy: Mapped[float] = mapped_column(Float, nullable=False)
    metrics_json: Mapped[str] = mapped_column(Text, nullable=False)


# ── 18. model_registry ───────────────────────────────────────────────────────
class ModelRegistryRow(Base):
    __tablename__ = "model_registry"

    model_version: Mapped[str] = mapped_column(String(64), primary_key=True)
    horizon: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    model_family: Mapped[str] = mapped_column(String(32), nullable=False)
    created_at: Mapped[datetime] = mapped_column(TZDateTime, nullable=False)
    train_start: Mapped[date] = mapped_column(Date, nullable=False)
    train_end: Mapped[date] = mapped_column(Date, nullable=False)
    val_start: Mapped[date] = mapped_column(Date, nullable=False)
    val_end: Mapped[date] = mapped_column(Date, nullable=False)
    mlflow_run_id: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    artifact_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False)  # CANDIDATE / CHAMPION / REJECTED
    metrics_json: Mapped[str] = mapped_column(Text, nullable=False)


# ── 19. model_performance ────────────────────────────────────────────────────
class ModelPerformanceRow(Base):
    __tablename__ = "model_performance"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    recorded_at: Mapped[datetime] = mapped_column(TZDateTime, nullable=False, index=True)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    horizon: Mapped[str] = mapped_column(String(16), nullable=False)
    window_label: Mapped[str] = mapped_column(String(32), nullable=False)
    brier_score: Mapped[float] = mapped_column(Float, nullable=False)
    log_loss: Mapped[float] = mapped_column(Float, nullable=False)
    ece: Mapped[float] = mapped_column(Float, nullable=False)
    directional_accuracy: Mapped[float] = mapped_column(Float, nullable=False)
    sample_count: Mapped[int] = mapped_column(Integer, nullable=False)
    calibration_degraded: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    details_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")


# ── 20. data_quality_logs ────────────────────────────────────────────────────
class DataQualityLogRow(Base):
    """Logs raw ingest counts, duplicates, gaps, out-of-order, and stale rows per batch."""

    __tablename__ = "data_quality_logs"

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


# ── Retained Archive Tables (NSE EOD & Macro Source Fidelity) ────────────────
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


# Backwards-compatible aliases preserving Phase 1 module imports seamlessly
OptionChain1mRow = OptionChainSnapshotRow
FuturesTickRow = FuturesDataRow
MacroEventRow = EconomicEventRow
IngestionAuditRow = DataQualityLogRow
