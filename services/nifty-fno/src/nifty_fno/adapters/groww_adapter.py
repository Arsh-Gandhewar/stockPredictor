"""Read-only Groww Trade API v1 adapter (market data only — zero order surface)."""

from collections import deque
import csv
from datetime import date, datetime
import io
import time
from typing import Any, Callable, Optional
import uuid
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


class SlidingWindowRateLimiter:
    """Thread/task-friendly sliding window rate limiter respecting broker per-minute caps."""

    def __init__(
        self,
        max_calls: int,
        period_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.max_calls = max_calls
        self.period_seconds = period_seconds
        self._clock = clock
        self._sleeper = sleeper
        self._timestamps: deque[float] = deque()

    def acquire(self) -> None:
        now = self._clock()
        cutoff = now - self.period_seconds
        while self._timestamps and self._timestamps[0] <= cutoff:
            self._timestamps.popleft()
        if len(self._timestamps) >= self.max_calls:
            wait_sec = max(0.0, self._timestamps[0] + self.period_seconds - now)
            if wait_sec > 0:
                self._sleeper(wait_sec)
            now = self._clock()
            cutoff = now - self.period_seconds
            while self._timestamps and self._timestamps[0] <= cutoff:
                self._timestamps.popleft()
        self._timestamps.append(now)


def _epoch_or_iso_to_ist(raw: Any, fallback: datetime) -> datetime:
    if raw is None or raw == "":
        return fallback
    if isinstance(raw, (int, float)):
        sec = float(raw) / 1000.0 if float(raw) > 1e11 else float(raw)
        return datetime.fromtimestamp(sec, tz=IST)
    txt = str(raw).strip()
    if txt.isdigit():
        num = float(txt)
        sec = num / 1000.0 if num > 1e11 else num
        return datetime.fromtimestamp(sec, tz=IST)
    dt = datetime.fromisoformat(txt.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        return dt.replace(tzinfo=IST)
    return dt.astimezone(IST)


def _opt_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _opt_int(val: Any) -> Optional[int]:
    if val is None or val == "":
        return None
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return None


class GrowwReadOnlyAdapter(MarketDataAdapter):
    """Strictly read-only Groww Trade API adapter for NIFTY quotes, futures, chains, and candles."""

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
        self._limiter = rate_limiter or SlidingWindowRateLimiter(
            max_calls=settings.groww_max_req_per_min,
            period_seconds=60.0,
        )
        self._instrument_cache: Optional[list[dict[str, str]]] = None

    @property
    def adapter_name(self) -> str:
        return "groww_readonly"

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _get_token(self) -> str:
        if self.settings.groww_access_token and self.settings.groww_access_token.get_secret_value():
            return self.settings.groww_access_token.get_secret_value()
        if self.settings.groww_api_key and self.settings.groww_api_key.get_secret_value():
            return self.settings.groww_api_key.get_secret_value()
        raise AdapterError(
            "Groww credentials missing in environment (.env). Set GROWW_ACCESS_TOKEN or GROWW_API_KEY."
        )

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._get_token()}",
            "Accept": "application/json",
            "x-request-id": str(uuid.uuid4()),
            "x-api-version": "1.0",
        }

    def _get_json(self, path: str, params: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        url = f"{self.settings.groww_api_base_url.rstrip('/')}/{path.lstrip('/')}"
        for attempt in range(3):
            self._limiter.acquire()
            resp = self._client.get(url, headers=self._headers(), params=params)
            if resp.status_code == 429:
                retry_after = float(resp.headers.get("Retry-After", str(1.0 * (2**attempt))))
                time.sleep(min(retry_after, 10.0))
                continue
            if resp.status_code >= 400:
                raise AdapterError(f"Groww GET {path} failed with HTTP {resp.status_code}")
            payload = resp.json()
            if not isinstance(payload, dict) or payload.get("status") != "SUCCESS":
                raise AdapterError(f"Groww GET {path} returned unsuccessful payload status")
            return payload
        raise AdapterError(f"Groww GET {path} exhausted retries after HTTP 429 rate limits")

    def fetch_instrument_master(self, force_refresh: bool = False) -> list[dict[str, str]]:
        """Download Groww public CSV instrument master (cached in memory)."""
        if self._instrument_cache is not None and not force_refresh:
            return self._instrument_cache
        self._limiter.acquire()
        resp = self._client.get(self.settings.groww_instrument_csv_url)
        if resp.status_code >= 400:
            raise AdapterError(f"Groww instrument master fetch failed with HTTP {resp.status_code}")
        reader = csv.DictReader(io.StringIO(resp.text))
        self._instrument_cache = [dict(row) for row in reader]
        return self._instrument_cache

    def _resolve_futures_symbol(self, expiry_date: date) -> str:
        """Build Groww NIFTY futures symbol `[EXCHANGE]-[TRADING_SYMBOL]-[DDMmmYY]-FUT`."""
        return f"NSE-NIFTY-{expiry_date.strftime('%d%b%y')}-FUT"

    def _fetch_live_quote_raw(self, exchange: str, segment: str, trading_symbol: str) -> dict[str, Any]:
        data = self._get_json(
            "/live-data/quote",
            params={"exchange": exchange, "segment": segment, "trading_symbol": trading_symbol},
        )
        p = data.get("payload")
        if not isinstance(p, dict):
            raise AdapterError(f"Missing payload in Groww live quote for {trading_symbol}")
        return p

    def fetch_spot_quote(self) -> tuple[float, datetime, datetime]:
        now_ist = datetime.now(tz=IST)
        p = self._fetch_live_quote_raw("NSE", "CASH", "NIFTY")
        ltp = _opt_float(p.get("last_price")) or _opt_float((p.get("ohlc") or {}).get("close"))
        if ltp is None:
            raise AdapterError("Groww NIFTY spot quote missing last_price")
        ev = _epoch_or_iso_to_ist(p.get("last_trade_time"), fallback=now_ist)
        known = max(now_ist, ev)
        return ltp, ev, known

    def fetch_futures_quote(
        self,
        expiry_date: date,
        as_of: Optional[datetime] = None,
    ) -> FuturesTickRecord:
        now_ist = ensure_ist(as_of) if as_of else datetime.now(tz=IST)
        symbol = self._resolve_futures_symbol(expiry_date)
        p = self._fetch_live_quote_raw("NSE", "FNO", symbol)
        ltp = _opt_float(p.get("last_price")) or _opt_float((p.get("ohlc") or {}).get("close"))
        if ltp is None:
            raise AdapterError(f"Groww futures quote missing last_price for {symbol}")
        ohlc = p.get("ohlc") if isinstance(p.get("ohlc"), dict) else {}
        ev = _epoch_or_iso_to_ist(p.get("last_trade_time"), fallback=now_ist)
        known = max(now_ist, ev)
        return FuturesTickRecord(
            event_time=ev,
            known_at=known,
            underlying="NIFTY",
            trading_symbol=symbol,
            expiry_date=expiry_date,
            ltp=ltp,
            open=_opt_float(ohlc.get("open")),
            high=_opt_float(ohlc.get("high")),
            low=_opt_float(ohlc.get("low")),
            close=_opt_float(ohlc.get("close")),
            volume=_opt_int(p.get("volume")),
            open_interest=_opt_int(p.get("open_interest")),
            source="groww_live",
        )

    def fetch_option_chain(
        self,
        expiry_date: date,
        as_of: Optional[datetime] = None,
    ) -> list[OptionChainMinuteRecord]:
        now_ist = ensure_ist(as_of) if as_of else datetime.now(tz=IST)
        exp_str = expiry_date.isoformat()
        data = self._get_json(
            "/option-chain/exchange/NSE/underlying/NIFTY",
            params={"expiry_date": exp_str},
        )
        payload = data.get("payload") or {}
        if not isinstance(payload, dict):
            raise AdapterError("Groww option chain payload invalid")

        ev_ts = _epoch_or_iso_to_ist(payload.get("timestamp"), fallback=now_ist)
        known = max(now_ist, ev_ts)
        spot_val = _opt_float(payload.get("underlying_ltp") or payload.get("spot_price"))
        fut_val = _opt_float(payload.get("futures_ltp") or payload.get("futures_price"))
        lot_rule = self.rules.get_lot_size_rule(expiry_date)

        records: list[OptionChainMinuteRecord] = []
        strikes_obj = payload.get("strikes")
        if isinstance(strikes_obj, dict):
            for strike_key, sides in strikes_obj.items():
                if not isinstance(sides, dict):
                    continue
                strike_px = float(strike_key)
                for opt_type in ("CE", "PE"):
                    leg = sides.get(opt_type) or sides.get(opt_type.lower())
                    if isinstance(leg, dict):
                        records.append(
                            self._build_option_row(
                                leg=leg,
                                strike=strike_px,
                                opt_type=opt_type,  # type: ignore[arg-type]
                                expiry_date=expiry_date,
                                ev=ev_ts,
                                known=known,
                                spot=spot_val,
                                fut=fut_val,
                                lot_size=lot_rule.lot_size,
                            )
                        )
        elif isinstance(payload.get("options"), list):
            for leg in payload["options"]:
                if not isinstance(leg, dict):
                    continue
                opt_type = str(leg.get("option_type", "")).upper()
                if opt_type not in ("CE", "PE"):
                    continue
                strike_px = float(leg["strike_price"])
                records.append(
                    self._build_option_row(
                        leg=leg,
                        strike=strike_px,
                        opt_type=opt_type,  # type: ignore[arg-type]
                        expiry_date=expiry_date,
                        ev=ev_ts,
                        known=known,
                        spot=spot_val,
                        fut=fut_val,
                        lot_size=lot_rule.lot_size,
                    )
                )
        return records

    @staticmethod
    def _build_option_row(
        *,
        leg: dict[str, Any],
        strike: float,
        opt_type: str,
        expiry_date: date,
        ev: datetime,
        known: datetime,
        spot: Optional[float],
        fut: Optional[float],
        lot_size: int,
    ) -> OptionChainMinuteRecord:
        greeks = leg.get("greeks") if isinstance(leg.get("greeks"), dict) else {}
        raw_iv = _opt_float(leg.get("implied_volatility") or leg.get("iv") or greeks.get("iv"))
        if raw_iv is not None and raw_iv > 1.5:
            raw_iv = raw_iv / 100.0
        return OptionChainMinuteRecord(
            event_time=ev,
            known_at=known,
            underlying="NIFTY",
            expiry_date=expiry_date,
            strike=strike,
            option_type=opt_type,  # type: ignore[arg-type]
            ltp=_opt_float(leg.get("ltp") or leg.get("last_price")),
            bid=_opt_float(leg.get("bid_price") or leg.get("bid")),
            ask=_opt_float(leg.get("ask_price") or leg.get("ask")),
            volume=_opt_int(leg.get("volume")),
            open_interest=_opt_int(leg.get("open_interest") or leg.get("oi")),
            oi_change=_opt_int(leg.get("oi_change") or leg.get("change_in_oi")),
            iv=raw_iv,
            delta=_opt_float(leg.get("delta") or greeks.get("delta")),
            gamma=_opt_float(leg.get("gamma") or greeks.get("gamma")),
            theta=_opt_float(leg.get("theta") or greeks.get("theta")),
            vega=_opt_float(leg.get("vega") or greeks.get("vega")),
            spot_price=spot,
            futures_price=fut,
            lot_size=lot_size,
            source="groww_live",
        )

    def fetch_vix(self, as_of: Optional[datetime] = None) -> Optional[IndiaVixRecord]:
        now_ist = ensure_ist(as_of) if as_of else datetime.now(tz=IST)
        p = self._fetch_live_quote_raw("NSE", "CASH", "INDIAVIX")
        ltp = _opt_float(p.get("last_price"))
        ohlc = p.get("ohlc") if isinstance(p.get("ohlc"), dict) else {}
        close_px = ltp if ltp is not None else _opt_float(ohlc.get("close"))
        if close_px is None:
            return None
        ev = _epoch_or_iso_to_ist(p.get("last_trade_time"), fallback=now_ist)
        known = max(now_ist, ev)
        return IndiaVixRecord(
            event_time=ev,
            known_at=known,
            trade_date=ev.date(),
            open=_opt_float(ohlc.get("open")) or close_px,
            high=_opt_float(ohlc.get("high")) or close_px,
            low=_opt_float(ohlc.get("low")) or close_px,
            close=close_px,
            prev_close=_opt_float(ohlc.get("close")),
            source="groww_live",
        )

    def fetch_historical_candles(
        self,
        *,
        exchange: str,
        segment: str,
        trading_symbol: str,
        start_time_ist: datetime,
        end_time_ist: datetime,
        interval_in_minutes: int = 1,
    ) -> list[dict[str, Any]]:
        """Fetch historical OHLCV candles from Groww /v1/historical/candle/range with known_at."""
        s_ist = ensure_ist(start_time_ist)
        e_ist = ensure_ist(end_time_ist)
        now_ist = datetime.now(tz=IST)
        data = self._get_json(
            "/historical/candle/range",
            params={
                "exchange": exchange,
                "segment": segment,
                "trading_symbol": trading_symbol,
                "start_time": s_ist.strftime("%Y-%m-%d %H:%M:%S"),
                "end_time": e_ist.strftime("%Y-%m-%d %H:%M:%S"),
                "interval_in_minutes": str(interval_in_minutes),
            },
        )
        candles = (data.get("payload") or {}).get("candles") or []
        out: list[dict[str, Any]] = []
        for item in candles:
            if not isinstance(item, list) or len(item) < 5:
                continue
            ts = _epoch_or_iso_to_ist(item[0], fallback=s_ist)
            out.append(
                {
                    "event_time": ts,
                    "known_at": max(now_ist, ts),
                    "open": float(item[1]),
                    "high": float(item[2]),
                    "low": float(item[3]),
                    "close": float(item[4]),
                    "volume": int(item[5]) if len(item) > 5 and item[5] is not None else 0,
                }
            )
        return out

    def check_gift_nifty(self, as_of: Optional[datetime] = None) -> GlobalCueRecord:
        """Inspect Groww instrument master for NSE IX GIFT Nifty; never invent quotes."""
        ref = ensure_ist(as_of) if as_of else datetime.now(tz=IST)
        try:
            instruments = self.fetch_instrument_master()
        except Exception as exc:
            return GlobalCueRecord(
                event_time=ref,
                known_at=ref,
                symbol="GIFTNIFTY",
                asset_class="gift_nifty",
                status="UNAVAILABLE",
                source="groww_instrument_check",
                unavailable_reason=f"Instrument master unavailable: {type(exc).__name__}",
            )
        has_nse_ix = any(
            "NSEIX" in str(row.get("exchange", "")).upper()
            or "GIFT" in str(row.get("trading_symbol", "")).upper()
            for row in instruments
        )
        if not has_nse_ix:
            return GlobalCueRecord(
                event_time=ref,
                known_at=ref,
                symbol="GIFTNIFTY",
                asset_class="gift_nifty",
                status="UNAVAILABLE",
                source="groww_instrument_check",
                unavailable_reason="GIFT Nifty (NSE IX) is absent from Groww NSE instrument master",
            )
        return GlobalCueRecord(
            event_time=ref,
            known_at=ref,
            symbol="GIFTNIFTY",
            asset_class="gift_nifty",
            status="DEGRADED",
            source="groww_instrument_check",
            unavailable_reason="NSE IX symbol detected; requires direct segment quote call",
        )
