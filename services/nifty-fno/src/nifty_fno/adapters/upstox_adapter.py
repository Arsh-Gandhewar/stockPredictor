"""Read-only Upstox API v2 adapter (https://upstox.com/developer/api-documentation/)."""

from datetime import date, datetime
from typing import Any, Optional
import httpx

from nifty_fno.adapters.base import AdapterError, MarketDataAdapter
from nifty_fno.adapters.groww_adapter import SlidingWindowRateLimiter
from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.models.market_records import (
    FuturesTickRecord,
    GlobalCueRecord,
    IndiaVixRecord,
    OptionChainMinuteRecord,
)
from nifty_fno.models.time_contracts import IST, ensure_ist
from nifty_fno.settings import AppSettings


def _opt_float(v: Any) -> Optional[float]:
    if v is None or v == "":
        return None
    return float(v)


def _opt_int(v: Any) -> Optional[int]:
    if v is None or v == "":
        return None
    return int(float(v))


class UpstoxReadOnlyAdapter(MarketDataAdapter):
    """Strictly read-only Upstox API v2 market data adapter (50 req/s, 500 req/min)."""

    NIFTY_SPOT_KEY = "NSE_INDEX|Nifty 50"
    INDIA_VIX_KEY = "NSE_INDEX|India VIX"

    def __init__(
        self,
        settings: AppSettings,
        rules: DatedRuleResolver,
        client: Optional[httpx.Client] = None,
        rate_limiter: Optional[SlidingWindowRateLimiter] = None,
    ) -> None:
        self.settings = settings
        self.rules = rules
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=10.0)
        self._limiter = rate_limiter or SlidingWindowRateLimiter(max_calls=450, period_seconds=60.0)

    @property
    def adapter_name(self) -> str:
        return "upstox_readonly"

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _headers(self) -> dict[str, str]:
        tok = self.settings.upstox_access_token
        if not tok or not tok.get_secret_value():
            raise AdapterError("Upstox access token missing in .env (UPSTOX_ACCESS_TOKEN).")
        return {
            "Authorization": f"Bearer {tok.get_secret_value()}",
            "Accept": "application/json",
        }

    def _get(self, path: str, params: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        url = f"{self.settings.upstox_api_base_url.rstrip('/')}/{path.lstrip('/')}"
        self._limiter.acquire()
        resp = self._client.get(url, headers=self._headers(), params=params)
        if resp.status_code >= 400:
            raise AdapterError(f"Upstox GET {path} failed with HTTP {resp.status_code}")
        body = resp.json()
        if not isinstance(body, dict) or body.get("status") != "success":
            raise AdapterError(f"Upstox GET {path} returned unsuccessful status")
        return body

    def fetch_option_chain(
        self,
        expiry_date: date,
        as_of: Optional[datetime] = None,
    ) -> list[OptionChainMinuteRecord]:
        now_ist = ensure_ist(as_of) if as_of else datetime.now(tz=IST)
        body = self._get(
            "/option/chain",
            params={"instrument_key": self.NIFTY_SPOT_KEY, "expiry_date": expiry_date.isoformat()},
        )
        lot_rule = self.rules.get_lot_size_rule(expiry_date)
        rows = body.get("data") or []
        out: list[OptionChainMinuteRecord] = []
        for item in rows:
            strike_px = float(item["strike_price"])
            spot_px = _opt_float(item.get("underlying_spot_price"))
            for side_key, opt_type in (("call_options", "CE"), ("put_options", "PE")):
                side = item.get(side_key)
                if not isinstance(side, dict):
                    continue
                md = side.get("market_data") or {}
                gr = side.get("option_greeks") or {}
                iv_raw = _opt_float(gr.get("iv"))
                if iv_raw is not None and iv_raw > 2.0:
                    iv_raw = iv_raw / 100.0
                out.append(
                    OptionChainMinuteRecord(
                        event_time=now_ist,
                        known_at=now_ist,
                        underlying="NIFTY",
                        expiry_date=expiry_date,
                        strike=strike_px,
                        option_type=opt_type,  # type: ignore[arg-type]
                        ltp=_opt_float(md.get("ltp")),
                        bid=_opt_float(md.get("bid_price")),
                        ask=_opt_float(md.get("ask_price")),
                        volume=_opt_int(md.get("volume")),
                        open_interest=_opt_int(md.get("oi")),
                        oi_change=(
                            int(float(md["oi"]) - float(md["prev_oi"]))
                            if md.get("oi") is not None and md.get("prev_oi") is not None
                            else None
                        ),
                        iv=iv_raw,
                        delta=_opt_float(gr.get("delta")),
                        gamma=_opt_float(gr.get("gamma")),
                        theta=_opt_float(gr.get("theta")),
                        vega=_opt_float(gr.get("vega")),
                        spot_price=spot_px,
                        lot_size=lot_rule.lot_size,
                        source="upstox_live",
                    )
                )
        return out

    def fetch_historical_candles(
        self,
        *,
        instrument_key: str,
        interval: str,
        from_date: date,
        to_date: date,
    ) -> list[dict[str, Any]]:
        """Fetch verified Upstox `/v2/historical-candle/{instrument_key}/{interval}/{to_date}/{from_date}`."""
        path = f"/historical-candle/{instrument_key}/{interval}/{to_date.isoformat()}/{from_date.isoformat()}"
        body = self._get(path)
        now_ist = datetime.now(tz=IST)
        candles = (body.get("data") or {}).get("candles") or []
        out: list[dict[str, Any]] = []
        for row in candles:
            if not isinstance(row, list) or len(row) < 6:
                continue
            ev = ensure_ist(datetime.fromisoformat(str(row[0])))
            out.append(
                {
                    "event_time": ev,
                    "known_at": max(now_ist, ev),
                    "open": float(row[1]),
                    "high": float(row[2]),
                    "low": float(row[3]),
                    "close": float(row[4]),
                    "volume": int(float(row[5])),
                    "open_interest": int(float(row[6])) if len(row) > 6 and row[6] is not None else None,
                }
            )
        return out

    def fetch_futures_quote(self, expiry_date: date, as_of: Optional[datetime] = None) -> FuturesTickRecord:
        now_ist = ensure_ist(as_of) if as_of else datetime.now(tz=IST)
        body = self._get("/market-quote/quotes", params={"instrument_key": self.NIFTY_SPOT_KEY})
        data = body.get("data") or {}
        quote = next(iter(data.values()), None) if isinstance(data, dict) else None
        if not isinstance(quote, dict) or quote.get("last_price") is None:
            raise AdapterError("Upstox NIFTY quote unavailable")
        ohlc = quote.get("ohlc") or {}
        return FuturesTickRecord(
            event_time=now_ist,
            known_at=now_ist,
            underlying="NIFTY",
            trading_symbol=f"NIFTY-{expiry_date.isoformat()}-FUT",
            expiry_date=expiry_date,
            ltp=float(quote["last_price"]),
            open=_opt_float(ohlc.get("open")),
            high=_opt_float(ohlc.get("high")),
            low=_opt_float(ohlc.get("low")),
            close=_opt_float(ohlc.get("close")),
            volume=_opt_int(quote.get("volume")),
            open_interest=_opt_int(quote.get("oi")),
            source="upstox_live",
        )

    def fetch_vix(self, as_of: Optional[datetime] = None) -> Optional[IndiaVixRecord]:
        now_ist = ensure_ist(as_of) if as_of else datetime.now(tz=IST)
        try:
            body = self._get("/market-quote/quotes", params={"instrument_key": self.INDIA_VIX_KEY})
        except AdapterError:
            return None
        data = body.get("data") or {}
        quote = next(iter(data.values()), None) if isinstance(data, dict) else None
        if not isinstance(quote, dict) or quote.get("last_price") is None:
            return None
        ohlc = quote.get("ohlc") or {}
        close_px = float(quote["last_price"])
        return IndiaVixRecord(
            event_time=now_ist,
            known_at=now_ist,
            trade_date=now_ist.date(),
            open=_opt_float(ohlc.get("open")) or close_px,
            high=_opt_float(ohlc.get("high")) or close_px,
            low=_opt_float(ohlc.get("low")) or close_px,
            close=close_px,
            prev_close=_opt_float(ohlc.get("close")),
            source="upstox_live",
        )

    def check_gift_nifty(self, as_of: Optional[datetime] = None) -> GlobalCueRecord:
        ref = ensure_ist(as_of) if as_of else datetime.now(tz=IST)
        return GlobalCueRecord(
            event_time=ref,
            known_at=ref,
            symbol="GIFTNIFTY",
            asset_class="gift_nifty",
            status="UNAVAILABLE",
            source="upstox_readonly",
            unavailable_reason="NSE IX segment token not configured for GIFT Nifty",
        )
