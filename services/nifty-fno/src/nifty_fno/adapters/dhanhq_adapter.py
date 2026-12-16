"""Read-only DhanHQ API v2 adapter enforcing 3-second option-chain cooldown (https://dhanhq.co/docs/v2/)."""

from datetime import date, datetime
import time
from typing import Any, Callable, Optional
import httpx

from nifty_fno.adapters.base import AdapterError, MarketDataAdapter
from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.models.market_records import (
    FuturesTickRecord,
    GlobalCueRecord,
    IndiaVixRecord,
    OptionChainMinuteRecord,
)
from nifty_fno.models.time_contracts import IST, ensure_ist
from nifty_fno.settings import AppSettings


class DhanHQReadOnlyAdapter(MarketDataAdapter):
    """Read-only DhanHQ v2 adapter with strict >= 3.0s `/v2/optionchain` rate gate."""

    NIFTY_SECURITY_ID = 13

    def __init__(
        self,
        settings: AppSettings,
        rules: DatedRuleResolver,
        client: Optional[httpx.Client] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.settings = settings
        self.rules = rules
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=10.0)
        self._clock = clock
        self._last_chain_call_t: Optional[float] = None
        self._cached_chain: dict[date, list[OptionChainMinuteRecord]] = {}

    @property
    def adapter_name(self) -> str:
        return "dhanhq_readonly"

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _headers(self) -> dict[str, str]:
        tok = self.settings.dhan_access_token
        cid = self.settings.dhan_client_id
        if not tok or not tok.get_secret_value() or not cid or not cid.get_secret_value():
            raise AdapterError("DhanHQ credentials missing in .env (DHAN_CLIENT_ID, DHAN_ACCESS_TOKEN).")
        return {
            "access-token": tok.get_secret_value(),
            "client-id": cid.get_secret_value(),
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    def fetch_option_chain(
        self,
        expiry_date: date,
        as_of: Optional[datetime] = None,
    ) -> list[OptionChainMinuteRecord]:
        now_ist = ensure_ist(as_of) if as_of else datetime.now(tz=IST)
        now_mono = self._clock()
        min_gap = max(3.0, self.settings.dhan_chain_min_interval_sec)

        if (
            self._last_chain_call_t is not None
            and (now_mono - self._last_chain_call_t) < min_gap
            and expiry_date in self._cached_chain
        ):
            return self._cached_chain[expiry_date]

        url = f"{self.settings.dhan_api_base_url.rstrip('/')}/optionchain"
        resp = self._client.post(
            url,
            headers=self._headers(),
            json={
                "UnderlyingScrip": self.NIFTY_SECURITY_ID,
                "UnderlyingSeg": "IDX_I",
                "Expiry": expiry_date.isoformat(),
            },
        )
        self._last_chain_call_t = now_mono
        if resp.status_code == 429:
            raise AdapterError("DhanHQ /v2/optionchain rate limit exceeded (HTTP 429)")
        if resp.status_code >= 400:
            raise AdapterError(f"DhanHQ /v2/optionchain failed with HTTP {resp.status_code}")

        body = resp.json()
        data = body.get("data") or {}
        spot_px = float(data["last_price"]) if data.get("last_price") is not None else None
        oc_map = data.get("oc") or {}
        lot_rule = self.rules.get_lot_size_rule(expiry_date)

        records: list[OptionChainMinuteRecord] = []
        for strike_str, sides in oc_map.items():
            if not isinstance(sides, dict):
                continue
            strike_px = float(strike_str)
            for side_key, opt_type in (("ce", "CE"), ("pe", "PE")):
                leg = sides.get(side_key)
                if not isinstance(leg, dict):
                    continue
                greeks = leg.get("greeks") or {}
                iv_val = leg.get("implied_volatility")
                if iv_val is not None and float(iv_val) > 2.0:
                    iv_val = float(iv_val) / 100.0
                records.append(
                    OptionChainMinuteRecord(
                        event_time=now_ist,
                        known_at=now_ist,
                        underlying="NIFTY",
                        expiry_date=expiry_date,
                        strike=strike_px,
                        option_type=opt_type,  # type: ignore[arg-type]
                        ltp=float(leg["last_price"]) if leg.get("last_price") is not None else None,
                        bid=float(leg["top_bid_price"]) if leg.get("top_bid_price") is not None else None,
                        ask=float(leg["top_ask_price"]) if leg.get("top_ask_price") is not None else None,
                        volume=int(leg["volume"]) if leg.get("volume") is not None else None,
                        open_interest=int(leg["oi"]) if leg.get("oi") is not None else None,
                        oi_change=(
                            int(leg["oi"]) - int(leg["previous_oi"])
                            if leg.get("oi") is not None and leg.get("previous_oi") is not None
                            else None
                        ),
                        iv=float(iv_val) if iv_val is not None else None,
                        delta=float(greeks["delta"]) if greeks.get("delta") is not None else None,
                        gamma=float(greeks["gamma"]) if greeks.get("gamma") is not None else None,
                        theta=float(greeks["theta"]) if greeks.get("theta") is not None else None,
                        vega=float(greeks["vega"]) if greeks.get("vega") is not None else None,
                        spot_price=spot_px,
                        lot_size=lot_rule.lot_size,
                        source="dhanhq_live",
                    )
                )
        self._cached_chain[expiry_date] = records
        return records

    def fetch_rolling_expired_options(
        self,
        *,
        from_date: date,
        to_date: date,
        interval: int = 1,
        option_type: str = "CALL",
        strike_selector: str = "ATM",
    ) -> dict[str, Any]:
        """Query verified DhanHQ `/v2/charts/rollingoption` (requires paid Dhan Data subscription)."""
        url = f"{self.settings.dhan_api_base_url.rstrip('/')}/charts/rollingoption"
        resp = self._client.post(
            url,
            headers=self._headers(),
            json={
                "exchangeSegment": "NSE_FNO",
                "interval": str(interval),
                "securityId": self.NIFTY_SECURITY_ID,
                "instrument": "OPTIDX",
                "expiryFlag": "WEEK",
                "expiryCode": 1,
                "strike": strike_selector,
                "drvOptionType": option_type,
                "requiredData": ["open", "high", "low", "close", "iv", "volume", "oi", "spot"],
                "fromDate": from_date.isoformat(),
                "toDate": to_date.isoformat(),
            },
        )
        if resp.status_code >= 400:
            raise AdapterError(f"DhanHQ /v2/charts/rollingoption failed with HTTP {resp.status_code}")
        return resp.json()

    def fetch_futures_quote(self, expiry_date: date, as_of: Optional[datetime] = None) -> FuturesTickRecord:
        now_ist = ensure_ist(as_of) if as_of else datetime.now(tz=IST)
        url = f"{self.settings.dhan_api_base_url.rstrip('/')}/marketfeed/ltp"
        resp = self._client.post(url, headers=self._headers(), json={"IDX_I": [self.NIFTY_SECURITY_ID]})
        if resp.status_code >= 400:
            raise AdapterError(f"DhanHQ /v2/marketfeed/ltp failed with HTTP {resp.status_code}")
        body = resp.json()
        idx_map = (body.get("data") or {}).get("IDX_I") or {}
        entry = idx_map.get(str(self.NIFTY_SECURITY_ID)) or {}
        ltp = entry.get("last_price")
        if ltp is None:
            raise AdapterError("DhanHQ NIFTY index LTP missing")
        return FuturesTickRecord(
            event_time=now_ist,
            known_at=now_ist,
            underlying="NIFTY",
            trading_symbol=f"NIFTY-{expiry_date.isoformat()}-FUT",
            expiry_date=expiry_date,
            ltp=float(ltp),
            spot_price=float(ltp),
            source="dhanhq_live",
        )

    def fetch_vix(self, as_of: Optional[datetime] = None) -> Optional[IndiaVixRecord]:
        return None

    def check_gift_nifty(self, as_of: Optional[datetime] = None) -> GlobalCueRecord:
        ref = ensure_ist(as_of) if as_of else datetime.now(tz=IST)
        return GlobalCueRecord(
            event_time=ref,
            known_at=ref,
            symbol="GIFTNIFTY",
            asset_class="gift_nifty",
            status="UNAVAILABLE",
            source="dhanhq_readonly",
            unavailable_reason="DhanHQ API does not expose NSE IX GIFT Nifty feed",
        )
