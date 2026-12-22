"""Phase 21: Timezone-aware APAC/NSE market clock & strict PIT feature alignment (09:00 IST cutoff)."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from typing import Any, Mapping
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from nifty_fno.models.time_contracts import IST

EXCHANGE_TZ: dict[str, str] = {
    "tse_ose": "Asia/Tokyo",
    "krx": "Asia/Seoul",
    "hkex": "Asia/Hong_Kong",
    "sse": "Asia/Shanghai",
    "asx": "Australia/Sydney",
    "nse": "Asia/Kolkata",
}

SYMBOL_TO_EXCHANGE: dict[str, str] = {
    "n225": "tse_ose",
    "ks11": "krx",
    "hsi": "hkex",
    "sse": "sse",
    "axjo": "asx",
}

TSE_EXTENDED_EFFECTIVE = date(2024, 11, 5)


def get_session_times_ist(exchange: str, session_date: date) -> tuple[datetime, datetime]:
    """Return `(regular_open_ist, regular_close_ist)` using `zoneinfo` (DST-aware for ASX).

    TSE/OSE afternoon close switched from 15:00 JST (<= 2024-11-04) to 15:30 JST (>= 2024-11-05)
    under JPX arrowhead 4.0.
    """
    if exchange not in EXCHANGE_TZ:
        raise ValueError(f"Unsupported exchange: {exchange}")
    tz = ZoneInfo(EXCHANGE_TZ[exchange])
    if exchange == "tse_ose":
        op_local = time(9, 0)
        cl_local = time(15, 30) if session_date >= TSE_EXTENDED_EFFECTIVE else time(15, 0)
    elif exchange == "krx":
        op_local, cl_local = time(9, 0), time(15, 30)
    elif exchange == "hkex":
        op_local, cl_local = time(9, 30), time(16, 0)
    elif exchange == "sse":
        op_local, cl_local = time(9, 30), time(15, 0)
    elif exchange == "asx":
        op_local, cl_local = time(10, 0), time(16, 0)
    else:  # nse
        op_local, cl_local = time(9, 15), time(15, 30)

    op_dt = datetime.combine(session_date, op_local, tzinfo=tz).astimezone(IST)
    cl_dt = datetime.combine(session_date, cl_local, tzinfo=tz).astimezone(IST)
    return op_dt, cl_dt


def map_foreign_date_to_nse_day(foreign_date: date, nse_trading_days: list[date]) -> date | None:
    """Map a foreign trading date to the first NSE trading day `>= foreign_date` (roll forward if NSE closed)."""
    for d in nse_trading_days:
        if d >= foreign_date:
            return d
    return None


def assert_asia_features_pit_safe(pit_records: list[dict[str, Any]]) -> None:
    """Fail hard if ANY Asia feature observation has `known_at > decision_time` (09:00 IST)."""
    for rec in pit_records:
        kn = pd.Timestamp(rec["known_at"])
        dt = pd.Timestamp(rec["decision_time"])
        if kn > dt:
            raise ValueError(
                f"PIT violation on {rec.get('feature')} for {rec.get('nse_trade_date')}: "
                f"known_at={kn.isoformat()} > decision_time={dt.isoformat()}"
            )


def build_asia_feature_frame(
    nse_trading_days: list[date],
    foreign_ohlc: Mapping[str, pd.DataFrame],
    *,
    decision_time_ist: time = time(9, 0),
    open_known_offset_minutes: int = 1,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """
    Build strictly causal pre-open Asia features aligned to each NSE trading day (decision = 09:00 IST).
    - Foreign closed days yield NaN + `*_missing = 1.0` (never forward-filled).
    - Open gap `open_D / close_{D-1} - 1` has `known_at = open_D + 1 min`.
    - Prev-close return `close_{D-1} / close_{D-2} - 1` has `known_at = close_{D-1}`.
    - Same-day high/low/close are NEVER exposed as usable pre-open features.
    """
    ordered_nse = sorted(set(nse_trading_days))
    base: dict[date, dict[str, Any]] = {d: {"trade_date": d} for d in ordered_nse}
    pit_meta: list[dict[str, Any]] = []

    for sym_key, df_raw in foreign_ohlc.items():
        if sym_key not in SYMBOL_TO_EXCHANGE:
            continue
        exch = SYMBOL_TO_EXCHANGE[sym_key]
        df = df_raw.copy()
        df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
        df = df.sort_values("trade_date").drop_duplicates("trade_date", keep="last").reset_index(drop=True)
        df["open"] = pd.to_numeric(df["open"], errors="coerce")
        df["close"] = pd.to_numeric(df["close"], errors="coerce")
        df["prev_close"] = df["close"].shift(1)
        df["prev_prev_close"] = df["close"].shift(2)
        df["prev_date"] = df["trade_date"].shift(1)
        df["open_gap"] = np.where((df["open"] > 0) & (df["prev_close"] > 0), df["open"] / df["prev_close"] - 1.0, np.nan)
        df["prev_close_ret"] = np.where(
            (df["prev_close"] > 0) & (df["prev_prev_close"] > 0),
            df["prev_close"] / df["prev_prev_close"] - 1.0,
            np.nan,
        )

        # Index strictly by exact calendar date (foreign-closed days remain absent -> NaN + missing=1.0)
        by_date = {r.trade_date: r for r in df.itertuples(index=False)}
        for nd in ordered_nse:
            dec_dt = datetime.combine(nd, decision_time_ist, tzinfo=IST)
            rec = by_date.get(nd)
            gap_col = f"{sym_key}_open_gap"
            miss_col = f"{sym_key}_open_gap_missing"
            if rec is not None and pd.notna(rec.open_gap):
                op_ist, _ = get_session_times_ist(exch, nd)
                kn_op = op_ist + timedelta(minutes=open_known_offset_minutes)
                if kn_op <= dec_dt:
                    base[nd][gap_col] = float(rec.open_gap)
                    base[nd][miss_col] = 0.0
                    pit_meta.append(
                        {
                            "feature": gap_col,
                            "nse_trade_date": nd.isoformat(),
                            "known_at": kn_op.isoformat(),
                            "decision_time": dec_dt.isoformat(),
                        }
                    )
                else:
                    base[nd][gap_col] = float("nan")
                    base[nd][miss_col] = 1.0
            else:
                base[nd][gap_col] = float("nan")
                base[nd][miss_col] = 1.0

            if sym_key == "n225":
                pr_col = "n225_prev_close_ret"
                if rec is not None and pd.notna(rec.prev_close_ret) and pd.notna(rec.prev_date):
                    _, prev_cl_ist = get_session_times_ist(exch, rec.prev_date)
                    base[nd][pr_col] = float(rec.prev_close_ret)
                    pit_meta.append(
                        {
                            "feature": pr_col,
                            "nse_trade_date": nd.isoformat(),
                            "known_at": prev_cl_ist.isoformat(),
                            "decision_time": dec_dt.isoformat(),
                        }
                    )
                else:
                    # Try latest strictly prior foreign trading day if today is closed in Japan
                    base[nd][pr_col] = float("nan")

    out = pd.DataFrame([base[d] for d in ordered_nse])
    return out, pit_meta
