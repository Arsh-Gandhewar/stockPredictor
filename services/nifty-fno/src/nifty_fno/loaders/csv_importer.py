"""Validated CSV historical importer for OHLCV candles and option chain snapshots."""

from datetime import date, datetime
import json
from pathlib import Path
from typing import Optional
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from nifty_fno.db.schema import DataQualityLogRow, OhlcCandleRow, OptionChainSnapshotRow
from nifty_fno.models.time_contracts import IST, ensure_ist


def _parse_ist_dt(val: object) -> datetime:
    ts = pd.Timestamp(str(val)).to_pydatetime()
    if ts.tzinfo is None:
        return ts.replace(tzinfo=IST)
    return ensure_ist(ts)


def import_ohlcv_csv(
    csv_path: Path,
    session: Session,
    *,
    default_symbol: str = "NIFTY",
    default_segment: str = "INDEX",
    default_timeframe: str = "1d",
    source: str = "csv_import",
) -> dict[str, int]:
    """Import historical OHLCV CSV rows into `ohlc_candles` with dedup & quality audit."""
    df = pd.read_csv(csv_path)
    if df.empty:
        return {"raw_rows": 0, "inserted": 0, "duplicates": 0}

    existing = set(
        session.execute(
            select(
                OhlcCandleRow.symbol,
                OhlcCandleRow.segment,
                OhlcCandleRow.timeframe,
                OhlcCandleRow.event_time,
            )
        ).all()
    )
    inserted = 0
    dups = 0
    for _, row in df.iterrows():
        sym = str(row.get("symbol") or default_symbol).strip().upper()
        seg = str(row.get("segment") or default_segment).strip().upper()
        tf = str(row.get("timeframe") or default_timeframe).strip()
        ev = _parse_ist_dt(row.get("event_time") or row.get("timestamp") or row.get("date"))
        kn = _parse_ist_dt(row["known_at"]) if pd.notna(row.get("known_at")) else ev
        if kn < ev:
            kn = ev
        key = (sym, seg, tf, ev)
        if key in existing:
            dups += 1
            continue
        existing.add(key)
        session.add(
            OhlcCandleRow(
                event_time=ev,
                known_at=kn,
                symbol=sym,
                segment=seg,
                timeframe=tf,
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row["close"]),
                volume=int(float(row.get("volume", 0) or 0)),
                open_interest=int(float(row["open_interest"])) if pd.notna(row.get("open_interest")) else None,
                source=str(row.get("source") or source),
                is_demo=bool(row.get("is_demo", False)),
            )
        )
        inserted += 1

    session.add(
        DataQualityLogRow(
            run_at=datetime.now(tz=IST),
            dataset="ohlc_candles_csv",
            raw_rows_seen=len(df),
            inserted_rows=inserted,
            duplicate_rows_detected=dups,
            duplicate_details_json=json.dumps([]),
        )
    )
    session.flush()
    return {"raw_rows": len(df), "inserted": inserted, "duplicates": dups}


def import_option_chain_csv(
    csv_path: Path,
    session: Session,
    *,
    default_lot_size: int = 65,
    source: str = "csv_import",
) -> dict[str, int]:
    """Import historical option chain snapshots CSV cleanly into `option_chain_snapshots`."""
    df = pd.read_csv(csv_path)
    if df.empty:
        return {"raw_rows": 0, "inserted": 0, "duplicates": 0}

    existing = set(
        session.execute(
            select(
                OptionChainSnapshotRow.event_time,
                OptionChainSnapshotRow.underlying,
                OptionChainSnapshotRow.expiry_date,
                OptionChainSnapshotRow.strike,
                OptionChainSnapshotRow.option_type,
            )
        ).all()
    )
    inserted = 0
    dups = 0
    for _, row in df.iterrows():
        ev = _parse_ist_dt(row["event_time"])
        kn = _parse_ist_dt(row["known_at"]) if pd.notna(row.get("known_at")) else ev
        if kn < ev:
            kn = ev
        underlying = str(row.get("underlying", "NIFTY")).strip().upper()
        exp_date = date.fromisoformat(str(row["expiry_date"])[:10])
        strike = float(row["strike"])
        opt_tp = str(row["option_type"]).strip().upper()
        key = (ev, underlying, exp_date, strike, opt_tp)
        if key in existing:
            dups += 1
            continue
        existing.add(key)
        session.add(
            OptionChainSnapshotRow(
                event_time=ev,
                known_at=kn,
                underlying=underlying,
                expiry_date=exp_date,
                strike=strike,
                option_type=opt_tp,
                ltp=float(row["ltp"]) if pd.notna(row.get("ltp")) else None,
                bid=float(row["bid"]) if pd.notna(row.get("bid")) else None,
                ask=float(row["ask"]) if pd.notna(row.get("ask")) else None,
                volume=int(float(row["volume"])) if pd.notna(row.get("volume")) else None,
                open_interest=int(float(row["open_interest"])) if pd.notna(row.get("open_interest")) else None,
                oi_change=int(float(row["oi_change"])) if pd.notna(row.get("oi_change")) else None,
                iv=float(row["iv"]) if pd.notna(row.get("iv")) else None,
                delta=float(row["delta"]) if pd.notna(row.get("delta")) else None,
                gamma=float(row["gamma"]) if pd.notna(row.get("gamma")) else None,
                theta=float(row["theta"]) if pd.notna(row.get("theta")) else None,
                vega=float(row["vega"]) if pd.notna(row.get("vega")) else None,
                spot_price=float(row["spot_price"]) if pd.notna(row.get("spot_price")) else None,
                futures_price=float(row["futures_price"]) if pd.notna(row.get("futures_price")) else None,
                lot_size=int(row.get("lot_size") or default_lot_size),
                source=str(row.get("source") or source),
                is_demo=bool(row.get("is_demo", False)),
            )
        )
        inserted += 1

    session.add(
        DataQualityLogRow(
            run_at=datetime.now(tz=IST),
            dataset="option_chain_csv",
            raw_rows_seen=len(df),
            inserted_rows=inserted,
            duplicate_rows_detected=dups,
        )
    )
    session.flush()
    return {"raw_rows": len(df), "inserted": inserted, "duplicates": dups}
