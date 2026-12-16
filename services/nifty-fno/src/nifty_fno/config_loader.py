"""Dated YAML rule loader resolving NSE/SEBI parameters strictly by effective date."""

from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Optional
import yaml

from nifty_fno.models.time_contracts import IST, ensure_ist


@dataclass(frozen=True)
class LotSizeRule:
    effective_from: date
    effective_to: Optional[date]
    lot_size: int
    strike_step: int


@dataclass(frozen=True)
class ExpiryScheduleRule:
    effective_from: date
    effective_to: Optional[date]
    weekly_expiry_weekday: int
    monthly_expiry_weekday: int
    holiday_shift: str


@dataclass(frozen=True)
class SessionScheduleRule:
    effective_from: date
    effective_to: Optional[date]
    market_open_ist: str
    cash_close_ist: str
    expiring_index_close_ist: str
    non_expiring_fno_close_ist: str
    expiry_settlement_method: str
    expiry_vwap_start_ist: str
    expiry_vwap_end_ist: str


@dataclass(frozen=True)
class ChargesScheduleRule:
    effective_from: date
    effective_to: Optional[date]
    futures_stt_sell_rate: float
    options_stt_sell_premium_rate: float
    options_stt_exercise_rate: float
    futures_exchange_tx_rate: float
    options_exchange_tx_rate: float
    sebi_turnover_rate: float
    futures_stamp_duty_buy_rate: float
    options_stamp_duty_buy_rate: float
    gst_rate: float
    brokerage_flat_per_order_inr: float
    default_slippage_bps_per_side: float


@dataclass(frozen=True)
class MacroEventConfig:
    event_id: str
    title: str
    category: str
    country: str
    event_time: datetime
    known_at: datetime
    source: str


def _parse_date(val: Any) -> Optional[date]:
    if val is None:
        return None
    if isinstance(val, date) and not isinstance(val, datetime):
        return val
    return date.fromisoformat(str(val)[:10])


def _normalize_as_of(as_of: date | datetime) -> date:
    if isinstance(as_of, datetime):
        return ensure_ist(as_of).date()
    return as_of


def _select_effective_block(blocks: list[dict[str, Any]], as_of: date, label: str) -> dict[str, Any]:
    for block in blocks:
        start = _parse_date(block["effective_from"])
        end = _parse_date(block.get("effective_to"))
        if start is None:
            continue
        if start <= as_of and (end is None or as_of <= end):
            return block
    raise ValueError(f"No effective {label} config found for date {as_of.isoformat()}")


class DatedRuleResolver:
    """Loads dated YAML configs and resolves parameters point-in-time by date."""

    def __init__(self, rules_dir: Path) -> None:
        self.rules_dir = Path(rules_dir)
        self._lot_cfg = self._load_yaml("market_lot_sizes.yaml")
        self._exp_cfg = self._load_yaml("expiry_and_sessions.yaml")
        self._hol_cfg = self._load_yaml("nse_holidays.yaml")
        self._chg_cfg = self._load_yaml("charges_schedule.yaml")
        self._evt_cfg = self._load_yaml("macro_events.yaml")
        self._src_cfg = self._load_yaml("sources_registry.yaml")
        self._cit_cfg = self._load_yaml("citations.yaml")

        self._holidays: dict[date, dict[str, Any]] = {
            _parse_date(h["date"]): h  # type: ignore[misc]
            for h in self._hol_cfg.get("holidays", [])
            if _parse_date(h["date"]) is not None
        }

    def _load_yaml(self, filename: str) -> dict[str, Any]:
        path = self.rules_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing dated config file: {path}")
        with path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        if not isinstance(data, dict):
            raise ValueError(f"Invalid YAML root mapping in {path}")
        return data

    @property
    def forecast_decision_time_ist(self) -> str:
        return str(self._exp_cfg["forecast_decision_time_ist"])

    @property
    def simulated_entry_time_ist(self) -> str:
        return str(self._exp_cfg["simulated_entry_time_ist"])

    @property
    def holidays(self) -> dict[date, dict[str, Any]]:
        return self._holidays

    def get_lot_size_rule(self, as_of: date | datetime) -> LotSizeRule:
        d = _normalize_as_of(as_of)
        blk = _select_effective_block(self._lot_cfg["schedules"], d, "lot_size")
        return LotSizeRule(
            effective_from=_parse_date(blk["effective_from"]),  # type: ignore[arg-type]
            effective_to=_parse_date(blk.get("effective_to")),
            lot_size=int(blk["lot_size"]),
            strike_step=int(self._lot_cfg["strike_step"]),
        )

    def get_expiry_rule(self, as_of: date | datetime) -> ExpiryScheduleRule:
        d = _normalize_as_of(as_of)
        blk = _select_effective_block(self._exp_cfg["expiry_schedules"], d, "expiry_schedule")
        return ExpiryScheduleRule(
            effective_from=_parse_date(blk["effective_from"]),  # type: ignore[arg-type]
            effective_to=_parse_date(blk.get("effective_to")),
            weekly_expiry_weekday=int(blk["weekly_expiry_weekday"]),
            monthly_expiry_weekday=int(blk["monthly_expiry_weekday"]),
            holiday_shift=str(blk["holiday_shift"]),
        )

    def get_session_rule(self, as_of: date | datetime) -> SessionScheduleRule:
        d = _normalize_as_of(as_of)
        blk = _select_effective_block(self._exp_cfg["session_schedules"], d, "session_schedule")
        return SessionScheduleRule(
            effective_from=_parse_date(blk["effective_from"]),  # type: ignore[arg-type]
            effective_to=_parse_date(blk.get("effective_to")),
            market_open_ist=str(blk["market_open_ist"]),
            cash_close_ist=str(blk["cash_close_ist"]),
            expiring_index_close_ist=str(blk["expiring_index_close_ist"]),
            non_expiring_fno_close_ist=str(blk["non_expiring_fno_close_ist"]),
            expiry_settlement_method=str(blk["expiry_settlement_method"]),
            expiry_vwap_start_ist=str(blk["expiry_vwap_start_ist"]),
            expiry_vwap_end_ist=str(blk["expiry_vwap_end_ist"]),
        )

    def get_charges_rule(self, as_of: date | datetime) -> ChargesScheduleRule:
        d = _normalize_as_of(as_of)
        blk = _select_effective_block(self._chg_cfg["schedules"], d, "charges_schedule")
        return ChargesScheduleRule(
            effective_from=_parse_date(blk["effective_from"]),  # type: ignore[arg-type]
            effective_to=_parse_date(blk.get("effective_to")),
            futures_stt_sell_rate=float(blk["futures_stt_sell_rate"]),
            options_stt_sell_premium_rate=float(blk["options_stt_sell_premium_rate"]),
            options_stt_exercise_rate=float(blk["options_stt_exercise_rate"]),
            futures_exchange_tx_rate=float(blk["futures_exchange_tx_rate"]),
            options_exchange_tx_rate=float(blk["options_exchange_tx_rate"]),
            sebi_turnover_rate=float(blk["sebi_turnover_rate"]),
            futures_stamp_duty_buy_rate=float(blk["futures_stamp_duty_buy_rate"]),
            options_stamp_duty_buy_rate=float(blk["options_stamp_duty_buy_rate"]),
            gst_rate=float(blk["gst_rate"]),
            brokerage_flat_per_order_inr=float(blk["brokerage_flat_per_order_inr"]),
            default_slippage_bps_per_side=float(blk["default_slippage_bps_per_side"]),
        )

    def get_macro_events(self, decision_time: Optional[datetime] = None) -> list[MacroEventConfig]:
        events: list[MacroEventConfig] = []
        dt_ist = ensure_ist(decision_time) if decision_time else None
        for row in self._evt_cfg.get("events", []):
            ev_dt = ensure_ist(datetime.fromisoformat(row["event_time"]))
            kn_dt = ensure_ist(datetime.fromisoformat(row["known_at"]))
            if dt_ist is not None and kn_dt > dt_ist:
                continue
            events.append(
                MacroEventConfig(
                    event_id=str(row["event_id"]),
                    title=str(row["title"]),
                    category=str(row["category"]),
                    country=str(row["country"]),
                    event_time=ev_dt,
                    known_at=kn_dt,
                    source=str(row["source"]),
                )
            )
        return events

    def get_sources_registry(self) -> dict[str, Any]:
        return self._src_cfg

    def get_citations(self) -> dict[str, Any]:
        return self._cit_cfg
