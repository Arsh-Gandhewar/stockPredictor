"""India VIX and point-in-time NIFTY 50 constituent weight loaders."""

from datetime import date, datetime
import io
from typing import Any, Optional
import pandas as pd

from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.models.market_records import ConstituentWeightRecord, IndiaVixRecord
from nifty_fno.models.time_contracts import IST, combine_ist, ensure_ist


def parse_all_indices_vix(
    payload: dict[str, Any],
    *,
    known_at: Optional[datetime] = None,
) -> Optional[IndiaVixRecord]:
    """Extract INDIA VIX OHLC from NSE `/api/allIndices` JSON payload."""
    now_ist = ensure_ist(known_at) if known_at else datetime.now(tz=IST)
    rows = payload.get("data") or []
    for item in rows:
        if str(item.get("index", "")).strip().upper() != "INDIA VIX":
            continue
        raw_ts = payload.get("timestamp")
        ev_dt = now_ist
        if raw_ts:
            try:
                parsed = pd.Timestamp(str(raw_ts)).to_pydatetime()
                ev_dt = parsed.replace(tzinfo=IST) if parsed.tzinfo is None else ensure_ist(parsed)
            except Exception:
                ev_dt = now_ist
        kn_dt = max(now_ist, ev_dt)
        last_val = float(item["last"])
        return IndiaVixRecord(
            event_time=ev_dt,
            known_at=kn_dt,
            trade_date=ev_dt.date(),
            open=float(item.get("open", last_val)),
            high=float(item.get("high", last_val)),
            low=float(item.get("low", last_val)),
            close=last_val,
            prev_close=float(item["previousClose"]) if item.get("previousClose") is not None else None,
            source="nse_all_indices",
        )
    return None


def parse_india_vix_csv(
    csv_text: str,
    rules: DatedRuleResolver,
    *,
    known_at: Optional[datetime] = None,
    source: str = "nse_vix",
) -> list[IndiaVixRecord]:
    """Parse daily India VIX OHLC CSV rows into point-in-time records."""
    df = pd.read_csv(io.StringIO(csv_text))
    if df.empty:
        return []
    df.columns = [str(c).strip() for c in df.columns]

    out: list[IndiaVixRecord] = []
    for _, row in df.iterrows():
        raw_dt = str(row.get("Date") or row.get("trade_date")).strip()
        t_date = pd.Timestamp(raw_dt).date()
        sess = rules.get_session_rule(t_date)
        ev_dt = combine_ist(t_date, sess.cash_close_ist)
        kn_dt = ensure_ist(known_at) if known_at else ev_dt
        if kn_dt < ev_dt:
            kn_dt = ev_dt
        prev_raw = row.get("Prev. Close") or row.get("prev_close")
        out.append(
            IndiaVixRecord(
                event_time=ev_dt,
                known_at=kn_dt,
                trade_date=t_date,
                open=float(row.get("Open") or row.get("open")),
                high=float(row.get("High") or row.get("high")),
                low=float(row.get("Low") or row.get("low")),
                close=float(row.get("Close") or row.get("close")),
                prev_close=float(prev_raw) if pd.notna(prev_raw) else None,
                source=source,
            )
        )
    return out


def parse_constituents_csv(
    csv_text: str,
    as_of_date: date,
    known_at: datetime,
    *,
    weights_map: Optional[dict[str, float]] = None,
    source: str = "niftyindices",
    note_if_unweighted: str = "Historical daily constituent weights unavailable free; weight_pct only populated when explicitly supplied from dated snapshot.",
) -> list[ConstituentWeightRecord]:
    """Parse `ind_nifty50list.csv` and preserve explicit weight availability honesty."""
    df = pd.read_csv(io.StringIO(csv_text))
    if df.empty:
        return []
    df.columns = [str(c).strip() for c in df.columns]

    ev_dt = combine_ist(as_of_date, "15:30:00")
    kn_dt = max(ensure_ist(known_at), ev_dt)
    out: list[ConstituentWeightRecord] = []
    for _, row in df.iterrows():
        sym = str(row.get("Symbol") or row.get("symbol")).strip().upper()
        if not sym:
            continue
        weight = None
        if weights_map and sym in weights_map:
            weight = float(weights_map[sym])
        elif "Weight" in df.columns and pd.notna(row.get("Weight")):
            weight = float(row["Weight"])
        out.append(
            ConstituentWeightRecord(
                event_time=ev_dt,
                known_at=kn_dt,
                as_of_date=as_of_date,
                symbol=sym,
                company_name=str(row.get("Company Name") or row.get("company_name") or "").strip() or None,
                weight_pct=weight,
                sector=str(row.get("Industry") or row.get("sector") or "").strip() or None,
                source=source,
                notes=None if weight is not None else note_if_unweighted,
            )
        )
    return out
