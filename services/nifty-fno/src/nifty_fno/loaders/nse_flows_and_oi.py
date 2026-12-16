"""NSE Participant-wise Open Interest & FII/DII daily cash/derivatives flows loaders."""

from datetime import date, datetime
import io
from typing import Any, Optional
import pandas as pd

from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.models.market_records import FiiDiiFlowRecord, ParticipantOiRecord
from nifty_fno.models.time_contracts import combine_ist, ensure_ist


def _to_int(val: object) -> int:
    if val is None or pd.isna(val):
        return 0
    return int(float(str(val).replace(",", "").strip()))


def _to_float(val: object) -> float:
    if val is None or pd.isna(val):
        return 0.0
    return float(str(val).replace(",", "").strip())


def parse_participant_oi_csv(
    csv_text: str,
    trade_date: date,
    rules: DatedRuleResolver,
    *,
    known_at: Optional[datetime] = None,
    default_release_time_ist: str = "19:00:00",
) -> list[ParticipantOiRecord]:
    """Parse NSE `fao_participant_oi_DDMMYYYY.csv` skipping row-1 metadata banner."""
    lines = [ln for ln in csv_text.splitlines() if ln.strip()]
    if not lines:
        return []
    header_idx = 0
    for idx, line in enumerate(lines[:5]):
        if "Client Type" in line:
            header_idx = idx
            break

    trimmed = "\n".join(lines[header_idx:])
    df = pd.read_csv(io.StringIO(trimmed))
    df.columns = [str(c).strip() for c in df.columns]

    sess = rules.get_session_rule(trade_date)
    ev_dt = combine_ist(trade_date, sess.non_expiring_fno_close_ist)
    kn_dt = ensure_ist(known_at) if known_at else combine_ist(trade_date, default_release_time_ist)
    if kn_dt < ev_dt:
        kn_dt = ev_dt

    allowed_clients = {"CLIENT": "Client", "DII": "DII", "FII": "FII", "PRO": "Pro"}
    out: list[ParticipantOiRecord] = []
    for _, row in df.iterrows():
        raw_ct = str(row.get("Client Type", "")).strip().upper()
        if raw_ct not in allowed_clients:
            continue
        out.append(
            ParticipantOiRecord(
                event_time=ev_dt,
                known_at=kn_dt,
                trade_date=trade_date,
                client_type=allowed_clients[raw_ct],  # type: ignore[arg-type]
                fut_idx_long=_to_int(row.get("Future Index Long")),
                fut_idx_short=_to_int(row.get("Future Index Short")),
                fut_stk_long=_to_int(row.get("Future Stock Long")),
                fut_stk_short=_to_int(row.get("Future Stock Short")),
                opt_idx_call_long=_to_int(row.get("Option Index Call Long")),
                opt_idx_put_long=_to_int(row.get("Option Index Put Long")),
                opt_idx_call_short=_to_int(row.get("Option Index Call Short")),
                opt_idx_put_short=_to_int(row.get("Option Index Put Short")),
                total_long=_to_int(row.get("Total Long Contracts")),
                total_short=_to_int(row.get("Total Short Contracts")),
            )
        )
    return out


def parse_fii_dii_records(
    rows: list[dict[str, Any]],
    rules: DatedRuleResolver,
    *,
    known_at: Optional[datetime] = None,
    default_release_time_ist: str = "19:00:00",
) -> list[FiiDiiFlowRecord]:
    """Parse NSE FII/DII daily cash/turnover flow records with evening known_at."""
    out: list[FiiDiiFlowRecord] = []
    for item in rows:
        raw_cat = str(item.get("category", "")).upper()
        if "FII" in raw_cat or "FPI" in raw_cat:
            cat = "FII"
        elif "DII" in raw_cat:
            cat = "DII"
        else:
            continue

        raw_date = str(item.get("date") or item.get("trade_date")).strip()
        try:
            t_date = datetime.strptime(raw_date, "%d-%b-%Y").date()
        except ValueError:
            t_date = date.fromisoformat(raw_date[:10])

        sess = rules.get_session_rule(t_date)
        ev_dt = combine_ist(t_date, sess.cash_close_ist)
        kn_dt = ensure_ist(known_at) if known_at else combine_ist(t_date, default_release_time_ist)
        if kn_dt < ev_dt:
            kn_dt = ev_dt

        buy_val = _to_float(item.get("buyValue") or item.get("buy_value_cr"))
        sell_val = _to_float(item.get("sellValue") or item.get("sell_value_cr"))
        net_raw = item.get("netValue") if "netValue" in item else item.get("net_value_cr")
        net_val = _to_float(net_raw) if net_raw is not None else (buy_val - sell_val)

        out.append(
            FiiDiiFlowRecord(
                event_time=ev_dt,
                known_at=kn_dt,
                trade_date=t_date,
                category=cat,  # type: ignore[arg-type]
                buy_value_cr=buy_val,
                sell_value_cr=sell_val,
                net_value_cr=net_val,
            )
        )
    return out
