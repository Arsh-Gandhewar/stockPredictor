"""Strict read-only MarketDataAdapter interface (zero order-execution surface)."""

from abc import ABC, abstractmethod
from datetime import date, datetime
from typing import Optional

from nifty_fno.models.market_records import (
    FuturesTickRecord,
    GlobalCueRecord,
    IndiaVixRecord,
    OptionChainMinuteRecord,
)


class AdapterError(RuntimeError):
    """Raised when a market data adapter fails to fetch or validate upstream payloads."""


class MarketDataAdapter(ABC):
    """Read-only market data boundary. Never exposes order placement/modify/cancel."""

    @property
    @abstractmethod
    def adapter_name(self) -> str:
        """Identifier of this adapter (e.g. 'replay', 'groww_readonly')."""

    @abstractmethod
    def fetch_futures_quote(
        self,
        expiry_date: date,
        as_of: Optional[datetime] = None,
    ) -> FuturesTickRecord:
        """Fetch latest NIFTY futures snapshot known at or before `as_of`."""

    @abstractmethod
    def fetch_option_chain(
        self,
        expiry_date: date,
        as_of: Optional[datetime] = None,
    ) -> list[OptionChainMinuteRecord]:
        """Fetch NIFTY option chain rows for `expiry_date` known at or before `as_of`."""

    @abstractmethod
    def fetch_vix(self, as_of: Optional[datetime] = None) -> Optional[IndiaVixRecord]:
        """Fetch India VIX reading known at or before `as_of`, or None if unavailable."""

    @abstractmethod
    def check_gift_nifty(self, as_of: Optional[datetime] = None) -> GlobalCueRecord:
        """Fetch GIFT Nifty quote if legitimately available, else return explicit UNAVAILABLE status."""
