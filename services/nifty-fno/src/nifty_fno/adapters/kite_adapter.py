"""Read-only Zerodha Kite Connect v3 adapter (https://kite.trade/docs/connect/v3/)."""

import csv
from datetime import date, datetime
import io
from typing import Any, Optional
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


class KiteReadOnlyAdapter(MarketDataAdapter):
    """Read-only Zerodha Kite Connect v3 adapter (quotes, instruments CSV, historical candles)."""

    def __init__(
        self,
        settings: AppSettings,
        rules: DatedRuleResolver,
        client: Optional[httpx.Client] = None,
    ) -> None:
        self.settings = settings
        self.rules = rules
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=10.0)
        self._instruments_cache: Optional[list[dict[str, str]]] = None

    @property
    def adapter_name(self) -> str:
        return "kite_readonly"

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _headers(self) -> dict[str, str]:
        api_key = self.settings.kite_api_key
        tok = self.settings.kite_access_token
        if not api_key or not api_key.get_secret_value() or not tok or not tok.get_secret_value():
            raise AdapterError("Kite Connect credentials missing in .env (KITE_API_KEY, KITE_ACCESS_TOKEN).")
        return {
            "X-Kite-Version": "3",
            "Authorization": f"token {api_key.get_secret_value()}:{tok.get_secret_value()}",
        }

    def fetch_instruments(self, force_refresh: bool = False) -> list[dict[str, str]]:
        if self._instruments_cache is not None and not force_refresh:
            return self._instruments_cache
        url = f"{self.settings.kite_api_base_url.rstrip('/')}/instruments"
        resp = self._client.get(url, headers=self._headers())
        if resp.status_code >= 400:
            raise AdapterError(f"Kite GET /instruments failed with HTTP {resp.status_code}")
        self._instruments_cache = [dict(r) for r in csv.DictReader(io.StringIO(resp.text))]
        return self._instruments_cache

    def fetch_option_chain(
        self,
        expiry_date: date,
        as_of: Optional[datetime] = None,
    ) -> list[OptionChainMinuteRecord]:
        """Assemble NIFTY option chain for `expiry_date` from `/instruments` + `/quote`."""
        now_ist = ensure_ist(as_of) if as_of else datetime.now(tz=IST)
        instruments = self.fetch_instruments()
        exp_str = expiry_date.isoformat()
        target_contracts = [
            row
            for row in instruments
            if row.get("name") == "NIFTY"
            and row.get("segment") == "NFO-OPT"
            and row.get("expiry") == exp_str
            and row.get("instrument_type") in ("CE", "PE")
        ]
        if not target_contracts:
            return []

        keys = [f"NFO:{c['tradingsymbol']}" for c in target_contracts[:100]]
        url = f"{self.settings.kite_api_base_url.rstrip('/')}/quote"
        resp = self._client.get(url, headers=self._headers(), params=[("i", k) for k in keys])
        if resp.status_code >= 400:
            raise AdapterError(f"Kite GET /quote failed with HTTP {resp.status_code}")
        quotes = (resp.json().get("data") or {}) if isinstance(resp.json(), dict) else {}
        lot_rule = self.rules.get_lot_size_rule(expiry_date)

        records: list[OptionChainMinuteRecord] = []
        for contract in target_contracts[:100]:
            q = quotes.get(f"NFO:{contract['tradingsymbol']}")
            if not isinstance(q, dict):
                continue
            depth = q.get("depth") or {}
            buy_depth = (depth.get("buy") or [{}])[0]
            sell_depth = (depth.get("sell") or [{}])[0]
            records.append(
                OptionChainMinuteRecord(
                    event_time=now_ist,
                    known_at=now_ist,
                    underlying="NIFTY",
                    expiry_date=expiry_date,
                    strike=float(contract["strike"]),
                    option_type=contract["instrument_type"],  # type: ignore[arg-type]
                    ltp=float(q["last_price"]) if q.get("last_price") is not None else None,
                    bid=float(buy_depth["price"]) if buy_depth.get("price") is not None else None,
                    ask=float(sell_depth["price"]) if sell_depth.get("price") is not None else None,
                    volume=int(q["volume"]) if q.get("volume") is not None else None,
                    open_interest=int(q["oi"]) if q.get("oi") is not None else None,
                    lot_size=lot_rule.lot_size,
                    source="kite_live",
                )
            )
        return records

    def fetch_historical_candles(
        self,
        *,
        instrument_token: str,
        interval: str,
        from_dt: datetime,
        to_dt: datetime,
    ) -> list[dict[str, Any]]:
        url = f"{self.settings.kite_api_base_url.rstrip('/')}/instruments/historical/{instrument_token}/{interval}"
        resp = self._client.get(
            url,
            headers=self._headers(),
            params={
                "from": ensure_ist(from_dt).strftime("%Y-%m-%d %H:%M:%S"),
                "to": ensure_ist(to_dt).strftime("%Y-%m-%d %H:%M:%S"),
                "oi": "1",
            },
        )
        if resp.status_code >= 400:
            raise AdapterError(f"Kite historical candles failed with HTTP {resp.status_code}")
        candles = ((resp.json().get("data") or {}).get("candles")) or []
        now_ist = datetime.now(tz=IST)
        return [
            {
                "event_time": ensure_ist(datetime.fromisoformat(str(row[0]))),
                "known_at": max(now_ist, ensure_ist(datetime.fromisoformat(str(row[0])))),
                "open": float(row[1]),
                "high": float(row[2]),
                "low": float(row[3]),
                "close": float(row[4]),
                "volume": int(row[5]),
                "open_interest": int(row[6]) if len(row) > 6 else None,
            }
            for row in candles
            if isinstance(row, list) and len(row) >= 6
        ]

    def fetch_futures_quote(self, expiry_date: date, as_of: Optional[datetime] = None) -> FuturesTickRecord:
        now_ist = ensure_ist(as_of) if as_of else datetime.now(tz=IST)
        url = f"{self.settings.kite_api_base_url.rstrip('/')}/quote"
        resp = self._client.get(url, headers=self._headers(), params={"i": "NSE:NIFTY 50"})
        if resp.status_code >= 400:
            raise AdapterError(f"Kite GET /quote failed with HTTP {resp.status_code}")
        q = (resp.json().get("data") or {}).get("NSE:NIFTY 50") or {}
        if q.get("last_price") is None:
            raise AdapterError("Kite NIFTY 50 quote unavailable")
        ohlc = q.get("ohlc") or {}
        return FuturesTickRecord(
            event_time=now_ist,
            known_at=now_ist,
            underlying="NIFTY",
            trading_symbol=f"NIFTY-{expiry_date.isoformat()}-FUT",
            expiry_date=expiry_date,
            ltp=float(q["last_price"]),
            open=ohlc.get("open"),
            high=ohlc.get("high"),
            low=ohlc.get("low"),
            close=ohlc.get("close"),
            spot_price=float(q["last_price"]),
            source="kite_live",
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
            source="kite_readonly",
            unavailable_reason="GIFT Nifty (NSE IX) unavailable on standard Kite Connect",
        )
