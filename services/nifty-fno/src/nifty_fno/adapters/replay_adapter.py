"""Credential-free ReplayAdapter enforcing strict known_at <= as_of filtering."""

from datetime import date, datetime
from pathlib import Path
from typing import Optional
import pandas as pd

from nifty_fno.adapters.base import AdapterError, MarketDataAdapter
from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.models.market_records import (
    FuturesTickRecord,
    GlobalCueRecord,
    IndiaVixRecord,
    OptionChainMinuteRecord,
)
from nifty_fno.models.time_contracts import ensure_ist, filter_known_at


def _optional_float(val: object) -> Optional[float]:
    if val is None or pd.isna(val):
        return None
    return float(val)  # type: ignore[arg-type]


def _optional_int(val: object) -> Optional[int]:
    if val is None or pd.isna(val):
        return None
    return int(float(val))  # type: ignore[arg-type]


class ReplayAdapter(MarketDataAdapter):
    """Replays stored CSV fixtures strictly by known_at <= decision_time with zero credentials."""

    def __init__(self, data_dir: Path, rules: DatedRuleResolver) -> None:
        self.data_dir = Path(data_dir)
        self.rules = rules
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Replay data directory not found: {self.data_dir}")

        self._futures_records = self._load_futures()
        self._option_records = self._load_option_chain()
        self._vix_records = self._load_vix()
        self._global_records = self._load_global_cues()

    @property
    def adapter_name(self) -> str:
        return "replay"

    def _load_futures(self) -> list[FuturesTickRecord]:
        path = self.data_dir / "futures_ticks_1m.csv"
        if not path.exists():
            return []
        df = pd.read_csv(path)
        out: list[FuturesTickRecord] = []
        for _, row in df.iterrows():
            out.append(
                FuturesTickRecord(
                    event_time=datetime.fromisoformat(str(row["event_time"])),
                    known_at=datetime.fromisoformat(str(row["known_at"])),
                    underlying=str(row.get("underlying", "NIFTY")),
                    trading_symbol=str(row["trading_symbol"]),
                    expiry_date=date.fromisoformat(str(row["expiry_date"])),
                    ltp=float(row["ltp"]),
                    open=_optional_float(row.get("open")),
                    high=_optional_float(row.get("high")),
                    low=_optional_float(row.get("low")),
                    close=_optional_float(row.get("close")),
                    volume=_optional_int(row.get("volume")),
                    open_interest=_optional_int(row.get("open_interest")),
                    spot_price=_optional_float(row.get("spot_price")),
                    india_vix=_optional_float(row.get("india_vix")),
                    source=str(row.get("source", "replay")),
                )
            )
        return sorted(out, key=lambda r: (r.known_at, r.event_time))

    def _load_option_chain(self) -> list[OptionChainMinuteRecord]:
        path = self.data_dir / "option_chain_1m.csv"
        if not path.exists():
            return []
        df = pd.read_csv(path)
        out: list[OptionChainMinuteRecord] = []
        for _, row in df.iterrows():
            ev = ensure_ist(datetime.fromisoformat(str(row["event_time"])))
            lot_rule = self.rules.get_lot_size_rule(ev)
            out.append(
                OptionChainMinuteRecord(
                    event_time=ev,
                    known_at=ensure_ist(datetime.fromisoformat(str(row["known_at"]))),
                    underlying=str(row.get("underlying", "NIFTY")),
                    expiry_date=date.fromisoformat(str(row["expiry_date"])),
                    strike=float(row["strike"]),
                    option_type=str(row["option_type"]),  # type: ignore[arg-type]
                    ltp=_optional_float(row.get("ltp")),
                    bid=_optional_float(row.get("bid")),
                    ask=_optional_float(row.get("ask")),
                    volume=_optional_int(row.get("volume")),
                    open_interest=_optional_int(row.get("open_interest")),
                    oi_change=_optional_int(row.get("oi_change")),
                    iv=_optional_float(row.get("iv")),
                    delta=_optional_float(row.get("delta")),
                    gamma=_optional_float(row.get("gamma")),
                    theta=_optional_float(row.get("theta")),
                    vega=_optional_float(row.get("vega")),
                    spot_price=_optional_float(row.get("spot_price")),
                    futures_price=_optional_float(row.get("futures_price")),
                    lot_size=int(row["lot_size"]) if pd.notna(row.get("lot_size")) else lot_rule.lot_size,
                    source=str(row.get("source", "replay")),
                )
            )
        return out

    def _load_vix(self) -> list[IndiaVixRecord]:
        path = self.data_dir / "india_vix.csv"
        if not path.exists():
            return []
        df = pd.read_csv(path)
        out: list[IndiaVixRecord] = []
        for _, row in df.iterrows():
            out.append(
                IndiaVixRecord(
                    event_time=datetime.fromisoformat(str(row["event_time"])),
                    known_at=datetime.fromisoformat(str(row["known_at"])),
                    trade_date=date.fromisoformat(str(row["trade_date"])),
                    open=float(row["open"]),
                    high=float(row["high"]),
                    low=float(row["low"]),
                    close=float(row["close"]),
                    prev_close=_optional_float(row.get("prev_close")),
                    source=str(row.get("source", "replay")),
                )
            )
        return sorted(out, key=lambda r: (r.known_at, r.event_time))

    def _load_global_cues(self) -> list[GlobalCueRecord]:
        path = self.data_dir / "global_cues.csv"
        if not path.exists():
            return []
        df = pd.read_csv(path)
        out: list[GlobalCueRecord] = []
        for _, row in df.iterrows():
            out.append(
                GlobalCueRecord(
                    event_time=datetime.fromisoformat(str(row["event_time"])),
                    known_at=datetime.fromisoformat(str(row["known_at"])),
                    symbol=str(row["symbol"]),
                    asset_class=str(row["asset_class"]),  # type: ignore[arg-type]
                    status=str(row.get("status", "AVAILABLE")),  # type: ignore[arg-type]
                    open=_optional_float(row.get("open")),
                    high=_optional_float(row.get("high")),
                    low=_optional_float(row.get("low")),
                    close=_optional_float(row.get("close")),
                    prev_close=_optional_float(row.get("prev_close")),
                    source=str(row.get("source", "replay")),
                    unavailable_reason=(
                        str(row["unavailable_reason"])
                        if pd.notna(row.get("unavailable_reason"))
                        else None
                    ),
                )
            )
        return sorted(out, key=lambda r: (r.known_at, r.event_time))

    def list_available_chain_timestamps(self, expiry_date: Optional[date] = None) -> list[datetime]:
        """Return ordered unique event_time buckets present in the replay option chain."""
        rows = self._option_records
        if expiry_date is not None:
            rows = [r for r in rows if r.expiry_date == expiry_date]
        return sorted({r.event_time for r in rows})

    def list_available_chain_poll_times(self, expiry_date: Optional[date] = None) -> list[datetime]:
        """Return the earliest known_at timestamp at which each complete event_time bucket became observable."""
        rows = self._option_records
        if expiry_date is not None:
            rows = [r for r in rows if r.expiry_date == expiry_date]
        by_event: dict[datetime, datetime] = {}
        for r in rows:
            prev = by_event.get(r.event_time)
            if prev is None or r.known_at > prev:
                by_event[r.event_time] = r.known_at
        return [by_event[ev] for ev in sorted(by_event)]

    def fetch_futures_quote(
        self,
        expiry_date: date,
        as_of: Optional[datetime] = None,
    ) -> FuturesTickRecord:
        candidates = [r for r in self._futures_records if r.expiry_date == expiry_date]
        if as_of is not None:
            candidates = filter_known_at(candidates, as_of)
        if not candidates:
            raise AdapterError(f"No futures replay snapshot found for expiry={expiry_date} as_of={as_of}")
        return candidates[-1]

    def fetch_option_chain(
        self,
        expiry_date: date,
        as_of: Optional[datetime] = None,
    ) -> list[OptionChainMinuteRecord]:
        candidates = [r for r in self._option_records if r.expiry_date == expiry_date]
        if as_of is not None:
            candidates = filter_known_at(candidates, as_of)
        if not candidates:
            return []
        latest_event_time = max(r.event_time for r in candidates)
        return [r for r in candidates if r.event_time == latest_event_time]

    def fetch_vix(self, as_of: Optional[datetime] = None) -> Optional[IndiaVixRecord]:
        candidates = self._vix_records
        if as_of is not None:
            candidates = filter_known_at(candidates, as_of)
        return candidates[-1] if candidates else None

    def check_gift_nifty(self, as_of: Optional[datetime] = None) -> GlobalCueRecord:
        candidates = [r for r in self._global_records if r.asset_class == "gift_nifty"]
        if as_of is not None:
            candidates = filter_known_at(candidates, as_of)
        if candidates:
            return candidates[-1]
        ref = ensure_ist(as_of) if as_of else datetime.now(tz=ensure_ist(datetime.now().astimezone()).tzinfo)
        return GlobalCueRecord(
            event_time=ref,
            known_at=ref,
            symbol="GIFTNIFTY",
            asset_class="gift_nifty",
            status="UNAVAILABLE",
            source="replay",
            unavailable_reason="GIFT Nifty absent in replay archive",
        )
