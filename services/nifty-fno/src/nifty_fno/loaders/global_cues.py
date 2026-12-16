"""Global cues loaders (US indices, Brent, USD/INR, GIFT Nifty) with strict IST cutoff."""

from datetime import datetime, time
from typing import Any, Optional
from zoneinfo import ZoneInfo
import pandas as pd

from nifty_fno.models.market_records import GlobalCueRecord
from nifty_fno.models.time_contracts import IST, ensure_ist


NY_TZ = ZoneInfo("America/New_York")


def normalize_us_close_bars(
    symbol: str,
    df: pd.DataFrame,
    *,
    source: str = "yfinance",
) -> list[GlobalCueRecord]:
    """Convert daily US index bars (`16:00 America/New_York` close) into IST `event_time`/`known_at`."""
    if df.empty:
        return []
    out: list[GlobalCueRecord] = []
    for idx, row in df.iterrows():
        bar_date = pd.Timestamp(idx).date()
        close_ny = datetime.combine(bar_date, time(16, 0, 0), tzinfo=NY_TZ)
        ev_ist = close_ny.astimezone(IST)
        out.append(
            GlobalCueRecord(
                event_time=ev_ist,
                known_at=ev_ist,
                symbol=symbol,
                asset_class="us_index",
                status="AVAILABLE",
                open=float(row["Open"]) if pd.notna(row.get("Open")) else None,
                high=float(row["High"]) if pd.notna(row.get("High")) else None,
                low=float(row["Low"]) if pd.notna(row.get("Low")) else None,
                close=float(row["Close"]) if pd.notna(row.get("Close")) else None,
                source=source,
            )
        )
    return out


def normalize_continuous_bars(
    symbol: str,
    asset_class: str,
    df: pd.DataFrame,
    cutoff_ist: datetime,
    *,
    bar_interval_minutes: int = 60,
    source: str = "yfinance",
) -> list[GlobalCueRecord]:
    """
    Convert intraday 24h bars (Brent / USDINR) strictly keeping bars closing <= cutoff_ist.
    Daily EOD continuous bars are unsafe for 08:45 IST morning forecasts and are excluded if bar end > cutoff.
    """
    if df.empty:
        return []
    cut = ensure_ist(cutoff_ist)
    out: list[GlobalCueRecord] = []
    for idx, row in df.iterrows():
        ts = pd.Timestamp(idx).to_pydatetime()
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=IST)
        bar_start_ist = ts.astimezone(IST)
        bar_end_ist = bar_start_ist + pd.Timedelta(minutes=bar_interval_minutes)
        if bar_end_ist > cut:
            continue
        out.append(
            GlobalCueRecord(
                event_time=bar_end_ist,
                known_at=bar_end_ist,
                symbol=symbol,
                asset_class=asset_class,  # type: ignore[arg-type]
                status="AVAILABLE",
                open=float(row["Open"]) if pd.notna(row.get("Open")) else None,
                high=float(row["High"]) if pd.notna(row.get("High")) else None,
                low=float(row["Low"]) if pd.notna(row.get("Low")) else None,
                close=float(row["Close"]) if pd.notna(row.get("Close")) else None,
                source=source,
            )
        )
    return out


def fetch_yfinance_cues(
    cutoff_ist: datetime,
    *,
    yf_module: Optional[Any] = None,
) -> list[GlobalCueRecord]:
    """Fetch US indices (^GSPC, ^IXIC) & pre-08:45 IST intraday Brent/USDINR; never fake missing data."""
    if yf_module is None:
        import yfinance as yf  # noqa: PLC0415

        yf_module = yf

    cut = ensure_ist(cutoff_ist)
    records: list[GlobalCueRecord] = []
    for sym in ("^GSPC", "^IXIC"):
        try:
            hist = yf_module.Ticker(sym).history(period="5d", interval="1d")
            bars = normalize_us_close_bars(sym, hist)
            records.extend([b for b in bars if b.known_at <= cut])
        except Exception as exc:
            records.append(
                GlobalCueRecord(
                    event_time=cut,
                    known_at=cut,
                    symbol=sym,
                    asset_class="us_index",
                    status="UNAVAILABLE",
                    source="yfinance",
                    unavailable_reason=f"Fetch failed: {type(exc).__name__}",
                )
            )

    for sym, a_cls in (("BZ=F", "commodity"), ("USDINR=X", "fx")):
        try:
            hist = yf_module.Ticker(sym).history(period="5d", interval="1h")
            bars = normalize_continuous_bars(sym, a_cls, hist, cutoff_ist=cut, bar_interval_minutes=60)
            records.extend(bars)
        except Exception as exc:
            records.append(
                GlobalCueRecord(
                    event_time=cut,
                    known_at=cut,
                    symbol=sym,
                    asset_class=a_cls,  # type: ignore[arg-type]
                    status="UNAVAILABLE",
                    source="yfinance",
                    unavailable_reason=f"Fetch failed: {type(exc).__name__}",
                )
            )
    return records
