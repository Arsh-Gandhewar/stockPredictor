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


def check_asia_ohlc_quality(df: pd.DataFrame, *, symbol: str = "") -> dict[str, Any]:
    """Phase 22 (G6a): Data-quality checks per Asian index (stale-open, outside [low, high], non-pos, >8% gap, dups)."""
    if df is None or df.empty:
        return {
            "symbol": symbol,
            "rows": 0,
            "stale_open_rate": 1.0,
            "open_outside_hl_count": 0,
            "non_positive_count": 0,
            "gap_gt_8pct_count": 0,
            "duplicate_dates_count": 0,
            "exclude_symbol": True,
        }
    w = df.copy()
    w["trade_date"] = pd.to_datetime(w["trade_date"]).dt.date
    dup_cnt = int(w["trade_date"].duplicated().sum())
    w = w.sort_values("trade_date").drop_duplicates("trade_date", keep="last").reset_index(drop=True)
    op = pd.to_numeric(w["open"], errors="coerce")
    hi = pd.to_numeric(w["high"], errors="coerce")
    lo = pd.to_numeric(w["low"], errors="coerce")
    cl = pd.to_numeric(w["close"], errors="coerce")
    prev_cl = cl.shift(1)

    non_pos = int(((op <= 0) | (hi <= 0) | (lo <= 0) | (cl <= 0)).sum())
    out_hl = int(((op < lo) | (op > hi)).sum())
    valid_prev = prev_cl > 0
    stale_open_cnt = int((valid_prev & (op == prev_cl)).sum())
    stale_rate = float(stale_open_cnt / max(1, int(valid_prev.sum())))
    gap_pct = (op / prev_cl - 1.0).abs()
    gap_gt8 = int((valid_prev & (gap_pct > 0.08)).sum())

    return {
        "symbol": symbol,
        "rows": int(len(w)),
        "stale_open_rate": round(stale_rate, 6),
        "open_outside_hl_count": out_hl,
        "non_positive_count": non_pos,
        "gap_gt_8pct_count": gap_gt8,
        "duplicate_dates_count": dup_cnt,
        "exclude_symbol": bool(stale_rate > 0.05),
    }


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

        # Index strictly by exact calendar date, plus NSE-holiday roll-forward & Japan-closed staleness (G6a)
        by_date = {r.trade_date: r for r in df.itertuples(index=False)}
        all_foreign_dates = sorted(by_date.keys())
        for idx_nd, nd in enumerate(ordered_nse):
            dec_dt = datetime.combine(nd, decision_time_ist, tzinfo=IST)
            prev_nd = ordered_nse[idx_nd - 1] if idx_nd > 0 else (nd - timedelta(days=7))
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

            # NSE-holiday roll-forward: cumulative foreign close-to-close move since prev_nd (strictly known <= dec_dt)
            cum_col = f"{sym_key}_cum_since_nse_close"
            prior_before_prev = [d for d in all_foreign_dates if d <= prev_nd]
            rolled_days = [
                d for d in all_foreign_dates
                if prev_nd < d < nd and get_session_times_ist(exch, d)[1] <= dec_dt
            ]
            if prior_before_prev and rolled_days:
                c0 = float(by_date[prior_before_prev[-1]].close)
                c1 = float(by_date[rolled_days[-1]].close)
                base[nd][cum_col] = (c1 / c0 - 1.0) if (c0 > 0 and c1 > 0) else 0.0
            else:
                base[nd][cum_col] = 0.0

            if sym_key == "n225":
                pr_col = "n225_prev_close_ret"
                st_col = "n225_staleness_days"
                if rec is not None and pd.notna(rec.prev_close_ret) and pd.notna(rec.prev_date):
                    _, prev_cl_ist = get_session_times_ist(exch, rec.prev_date)
                    base[nd][pr_col] = float(rec.prev_close_ret)
                    base[nd][st_col] = 0
                    pit_meta.append(
                        {
                            "feature": pr_col,
                            "nse_trade_date": nd.isoformat(),
                            "known_at": prev_cl_ist.isoformat(),
                            "decision_time": dec_dt.isoformat(),
                        }
                    )
                else:
                    # Japan-closed day: use latest strictly prior Japan close-to-close return + staleness_days
                    prior_j = [d for d in all_foreign_dates if d < nd and pd.notna(by_date[d].prev_close_ret)]
                    if prior_j:
                        last_j = prior_j[-1]
                        _, last_cl_ist = get_session_times_ist(exch, last_j)
                        if last_cl_ist <= dec_dt:
                            # Use close[last_j] / prev_close[last_j] - 1 (same-day close of last_j is strictly < nd)
                            c_last = float(by_date[last_j].close)
                            c_prev = float(by_date[last_j].prev_close)
                            base[nd][pr_col] = (c_last / c_prev - 1.0) if (c_last > 0 and c_prev > 0) else float("nan")
                            base[nd][st_col] = int((nd - last_j).days)
                            pit_meta.append(
                                {
                                    "feature": pr_col,
                                    "nse_trade_date": nd.isoformat(),
                                    "known_at": last_cl_ist.isoformat(),
                                    "decision_time": dec_dt.isoformat(),
                                }
                            )
                        else:
                            base[nd][pr_col] = float("nan")
                            base[nd][st_col] = -1
                    else:
                        base[nd][pr_col] = float("nan")
                        base[nd][st_col] = -1

    out = pd.DataFrame([base[d] for d in ordered_nse])
    return out, pit_meta


def build_asia_intraday_morning_features(
    nse_trading_days: list[date],
    intraday_ohlc: Mapping[str, pd.DataFrame],
    *,
    decision_time_ist: time = time(9, 0),
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """
    Phase 25 (G6b): Strictly causal morning-session returns known <= 09:00 IST:
      - n225: 09:00-11:30 JST (known 08:00 IST)
      - hsi:  09:30-11:30 HKT (known 09:00 IST)
      - ks11: 09:00-12:30 KST (known 09:00 IST)
    """
    cutoffs_local: dict[str, tuple[str, time, time]] = {
        "n225": ("Asia/Tokyo", time(9, 0), time(11, 30)),
        "hsi": ("Asia/Hong_Kong", time(9, 30), time(11, 30)),
        "ks11": ("Asia/Seoul", time(9, 0), time(12, 30)),
    }
    ordered_nse = sorted(set(nse_trading_days))
    base: dict[date, dict[str, Any]] = {d: {"trade_date": d} for d in ordered_nse}
    pit_meta: list[dict[str, Any]] = []

    for sym_key, df_raw in intraday_ohlc.items():
        if sym_key not in cutoffs_local or df_raw is None or df_raw.empty:
            continue
        tz_name, op_loc, cut_loc = cutoffs_local[sym_key]
        tz = ZoneInfo(tz_name)
        w = df_raw.copy()
        ev = pd.to_datetime(w["event_time"])
        ev = ev.dt.tz_localize(tz) if ev.dt.tz is None else ev.dt.tz_convert(tz)
        w["_ev_loc"] = ev
        w["_date_loc"] = ev.dt.date
        w["open"] = pd.to_numeric(w["open"], errors="coerce")
        w["close"] = pd.to_numeric(w["close"], errors="coerce")
        w = w.sort_values("_ev_loc").reset_index(drop=True)

        grouped = {d: g for d, g in w.groupby("_date_loc", sort=False)}
        col = f"{sym_key}_morning_ret"
        for nd in ordered_nse:
            dec_dt = datetime.combine(nd, decision_time_ist, tzinfo=IST)
            g = grouped.get(nd)
            if g is None or g.empty:
                base[nd][col] = float("nan")
                continue
            morn = g.loc[(g["_ev_loc"].dt.time >= op_loc) & (g["_ev_loc"].dt.time <= cut_loc)]
            if morn.empty:
                base[nd][col] = float("nan")
                continue
            op_px = float(morn["open"].iloc[0])
            cl_px = float(morn["close"].iloc[-1])
            kn_ist = datetime.combine(nd, cut_loc, tzinfo=tz).astimezone(IST)
            if op_px > 0 and cl_px > 0 and kn_ist <= dec_dt:
                base[nd][col] = cl_px / op_px - 1.0
                pit_meta.append(
                    {
                        "feature": col,
                        "nse_trade_date": nd.isoformat(),
                        "known_at": kn_ist.isoformat(),
                        "decision_time": dec_dt.isoformat(),
                    }
                )
            else:
                base[nd][col] = float("nan")

    return pd.DataFrame([base[d] for d in ordered_nse]), pit_meta
