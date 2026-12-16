"""NSE UDiFF daily Cash and F&O Bhavcopy parsers and archive client."""

from datetime import date, datetime
import io
from typing import Iterable, Optional
import zipfile
import httpx
import pandas as pd

from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.models.market_records import CashBhavcopyRecord, FoBhavcopyRecord
from nifty_fno.models.time_contracts import combine_ist, ensure_ist


def _parse_nse_date(raw: object) -> date:
    txt = str(raw).strip()
    for fmt in ("%Y-%m-%d", "%d-%b-%Y", "%d-%B-%Y", "%Y%m%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(txt, fmt).date()
        except ValueError:
            continue
    return pd.Timestamp(txt).date()


def _extract_csv_text(raw: bytes | str) -> str:
    if isinstance(raw, str):
        return raw
    if raw[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not csv_names:
                raise ValueError("ZIP archive contains no CSV file")
            return zf.read(csv_names[0]).decode("utf-8", errors="replace")
    return raw.decode("utf-8", errors="replace")


def parse_udiff_cash_csv(
    raw: bytes | str,
    rules: DatedRuleResolver,
    *,
    symbols_filter: Optional[Iterable[str]] = None,
    known_at: Optional[datetime] = None,
    default_release_time_ist: str = "18:30:00",
) -> list[CashBhavcopyRecord]:
    """Parse NSE UDiFF Cash Bhavcopy CSV/ZIP with strict EOD event_time and evening known_at."""
    text = _extract_csv_text(raw)
    df = pd.read_csv(io.StringIO(text))
    if df.empty:
        return []

    allowed = {s.upper() for s in symbols_filter} if symbols_filter else None
    out: list[CashBhavcopyRecord] = []
    for _, row in df.iterrows():
        sym = str(row["TckrSymb"]).strip().upper()
        if allowed is not None and sym not in allowed:
            continue
        series = str(row.get("SctySrs", "EQ")).strip().upper()
        if series not in {"EQ", "BE", "BZ", "SM", "ST"} and allowed is None:
            continue
        t_date = _parse_nse_date(row["TradDt"])
        sess = rules.get_session_rule(t_date)
        ev_dt = combine_ist(t_date, sess.cash_close_ist)
        kn_dt = ensure_ist(known_at) if known_at else combine_ist(t_date, default_release_time_ist)
        if kn_dt < ev_dt:
            kn_dt = ev_dt

        last_val = row.get("LastPrc")
        prev_val = row.get("PrvsClsPrc")
        isin_val = row.get("ISIN")
        out.append(
            CashBhavcopyRecord(
                event_time=ev_dt,
                known_at=kn_dt,
                trade_date=t_date,
                symbol=sym,
                isin=str(isin_val).strip() if pd.notna(isin_val) else None,
                series=series,
                open=float(row["OpnPrc"]),
                high=float(row["HghPrc"]),
                low=float(row["LwPrc"]),
                close=float(row["ClsPrc"]),
                last=float(last_val) if pd.notna(last_val) else None,
                prev_close=float(prev_val) if pd.notna(prev_val) else None,
                volume=int(float(row.get("TtlTradgVol", 0) or 0)),
                turnover_inr=float(row.get("TtlTrfVal", 0.0) or 0.0),
                trades_count=int(float(row.get("TtlNbOfTrades", 0) or 0)),
            )
        )
    return out


def parse_udiff_fo_csv(
    raw: bytes | str,
    rules: DatedRuleResolver,
    *,
    symbols_filter: Optional[Iterable[str]] = ("NIFTY",),
    known_at: Optional[datetime] = None,
    default_release_time_ist: str = "18:30:00",
) -> list[FoBhavcopyRecord]:
    """Parse NSE UDiFF F&O Bhavcopy CSV/ZIP respecting session close rules."""
    text = _extract_csv_text(raw)
    df = pd.read_csv(io.StringIO(text))
    if df.empty:
        return []

    allowed = {s.upper() for s in symbols_filter} if symbols_filter else None
    out: list[FoBhavcopyRecord] = []
    for _, row in df.iterrows():
        sym = str(row["TckrSymb"]).strip().upper()
        if allowed is not None and sym not in allowed:
            continue
        inst = str(row["FinInstrmTp"]).strip().upper()
        if inst not in {"FUTIDX", "FUTSTK", "OPTIDX", "OPTSTK"}:
            continue

        t_date = _parse_nse_date(row["TradDt"])
        exp_date = _parse_nse_date(row["ExpirDt"])
        sess = rules.get_session_rule(t_date)
        is_expiring_idx = inst in {"FUTIDX", "OPTIDX"} and exp_date == t_date
        close_str = sess.expiring_index_close_ist if is_expiring_idx else sess.non_expiring_fno_close_ist
        ev_dt = combine_ist(t_date, close_str)
        kn_dt = ensure_ist(known_at) if known_at else combine_ist(t_date, default_release_time_ist)
        if kn_dt < ev_dt:
            kn_dt = ev_dt

        opt_tp = str(row.get("OptnTp", "XX")).strip().upper()
        if opt_tp in ("", "NAN", "NONE") or inst.startswith("FUT"):
            opt_tp = "XX"
        strike_raw = row.get("StrkPrc", 0.0)
        strike_val = 0.0 if pd.isna(strike_raw) or inst.startswith("FUT") else float(strike_raw)
        prev_raw = row.get("PrvsClsPrc")

        out.append(
            FoBhavcopyRecord(
                event_time=ev_dt,
                known_at=kn_dt,
                trade_date=t_date,
                instrument_type=inst,  # type: ignore[arg-type]
                symbol=sym,
                expiry_date=exp_date,
                strike=strike_val,
                option_type=opt_tp,  # type: ignore[arg-type]
                open=float(row["OpnPrc"]),
                high=float(row["HghPrc"]),
                low=float(row["LwPrc"]),
                close=float(row["ClsPrc"]),
                settlement_price=float(row.get("SttlmPrc", row["ClsPrc"])),
                prev_close=float(prev_raw) if pd.notna(prev_raw) else None,
                contracts_traded=int(float(row.get("TtlTradgVol", 0) or 0)),
                turnover_inr=float(row.get("TtlTrfVal", 0.0) or 0.0),
                open_interest=int(float(row.get("OpenInterest", 0) or 0)),
                change_in_oi=int(float(row.get("ChgInOpenInterest", 0) or 0)),
            )
        )
    return out


class NseArchiveClient:
    """HTTP archive & JSON loader for official NSE UDiFF bhavcopy, OI, FII/DII, VIX & indices."""

    BASE_ARCHIVE_URL = "https://nsearchives.nseindia.com"
    BASE_WEB_URL = "https://www.nseindia.com"
    CONSTITUENTS_URL = "https://www.niftyindices.com/IndexConstituent/ind_nifty50list.csv"
    HEADERS = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "application/json, text/csv, */*",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.nseindia.com/all-reports-derivatives",
    }

    def __init__(self, client: Optional[httpx.Client] = None) -> None:
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=20.0, follow_redirects=True, headers=self.HEADERS)
        self._session_warmed = False

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def ensure_session(self) -> None:
        """Warm NSE portal session cookies required before hitting JSON endpoints."""
        if self._session_warmed:
            return
        self._client.get(self.BASE_WEB_URL)
        self._session_warmed = True

    def build_cm_bhavcopy_url(self, trade_date: date) -> str:
        ymd = trade_date.strftime("%Y%m%d")
        return f"{self.BASE_ARCHIVE_URL}/content/cm/BhavCopy_NSE_CM_0_0_0_{ymd}_F_0000.csv.zip"

    def build_fo_bhavcopy_url(self, trade_date: date) -> str:
        ymd = trade_date.strftime("%Y%m%d")
        return f"{self.BASE_ARCHIVE_URL}/content/fo/BhavCopy_NSE_FO_0_0_0_{ymd}_F_0000.csv.zip"

    def build_participant_oi_url(self, trade_date: date) -> str:
        dmy = trade_date.strftime("%d%m%Y")
        return f"{self.BASE_ARCHIVE_URL}/content/nsccl/fao_participant_oi_{dmy}.csv"

    def download_bytes(self, url: str) -> bytes:
        resp = self._client.get(url)
        if resp.status_code >= 400:
            raise RuntimeError(f"NSE archive download failed ({resp.status_code}): {url}")
        return resp.content

    def fetch_fii_dii_json(self) -> list[dict]:
        """Fetch provisional daily FII/DII flows from NSE `fiidiiTradeReact`."""
        self.ensure_session()
        resp = self._client.get(f"{self.BASE_WEB_URL}/api/fiidiiTradeReact")
        if resp.status_code >= 400:
            raise RuntimeError(f"NSE fiidiiTradeReact failed ({resp.status_code})")
        payload = resp.json()
        return payload if isinstance(payload, list) else []

    def fetch_all_indices_json(self) -> dict:
        """Fetch NSE `allIndices` payload containing NIFTY 50 and INDIA VIX."""
        self.ensure_session()
        resp = self._client.get(f"{self.BASE_WEB_URL}/api/allIndices")
        if resp.status_code >= 400:
            raise RuntimeError(f"NSE allIndices failed ({resp.status_code})")
        payload = resp.json()
        return payload if isinstance(payload, dict) else {}

    def fetch_corporate_board_meetings_json(self, index: str = "equities") -> list[dict]:
        """Fetch NSE `corporate-board-meetings` schedule for major results."""
        self.ensure_session()
        resp = self._client.get(
            f"{self.BASE_WEB_URL}/api/corporate-board-meetings",
            params={"index": index},
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"NSE corporate-board-meetings failed ({resp.status_code})")
        payload = resp.json()
        return payload if isinstance(payload, list) else []

    def fetch_nifty50_constituents_csv(self) -> str:
        """Fetch current NIFTY 50 constituent list from niftyindices.com."""
        resp = self._client.get(self.CONSTITUENTS_URL)
        if resp.status_code >= 400:
            raise RuntimeError(f"Nifty Indices CSV failed ({resp.status_code})")
        return resp.text
