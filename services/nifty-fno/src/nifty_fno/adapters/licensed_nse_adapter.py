"""Licensed NSE commercial data feed adapter interface (fails closed without vendor contract)."""

from datetime import date, datetime
from typing import Optional
import httpx

from nifty_fno.adapters.base import AdapterError, MarketDataAdapter
from nifty_fno.models.market_records import (
    FuturesTickRecord,
    GlobalCueRecord,
    IndiaVixRecord,
    OptionChainMinuteRecord,
)
from nifty_fno.models.time_contracts import IST, ensure_ist
from nifty_fno.settings import AppSettings


class LicensedNseFeedAdapter(MarketDataAdapter):
    """Fail-closed interface for paid NSE Data & Analytics vendor feeds."""

    def __init__(self, settings: AppSettings, client: Optional[httpx.Client] = None) -> None:
        self.settings = settings
        self._client = client

    @property
    def adapter_name(self) -> str:
        return "licensed_nse"

    def _require_license(self) -> None:
        if (
            not self.settings.nse_licensed_feed_url
            or not self.settings.nse_licensed_api_key
            or not self.settings.nse_licensed_api_key.get_secret_value()
        ):
            raise AdapterError(
                "LICENSED_NSE_FEED_UNAVAILABLE: Requires paid NSE Data & Analytics subscription "
                "(set NSE_LICENSED_FEED_URL and NSE_LICENSED_API_KEY in .env)."
            )

    def fetch_futures_quote(self, expiry_date: date, as_of: Optional[datetime] = None) -> FuturesTickRecord:
        self._require_license()
        raise AdapterError("Licensed NSE feed parser requires vendor-specific schema binding.")

    def fetch_option_chain(
        self,
        expiry_date: date,
        as_of: Optional[datetime] = None,
    ) -> list[OptionChainMinuteRecord]:
        self._require_license()
        raise AdapterError("Licensed NSE option feed requires vendor-specific schema binding.")

    def fetch_vix(self, as_of: Optional[datetime] = None) -> Optional[IndiaVixRecord]:
        self._require_license()
        return None

    def check_gift_nifty(self, as_of: Optional[datetime] = None) -> GlobalCueRecord:
        ref = ensure_ist(as_of) if as_of else datetime.now(tz=IST)
        return GlobalCueRecord(
            event_time=ref,
            known_at=ref,
            symbol="GIFTNIFTY",
            asset_class="gift_nifty",
            status="UNAVAILABLE",
            source="licensed_nse",
            unavailable_reason="NSE IX feed requires commercial license configuration.",
        )
