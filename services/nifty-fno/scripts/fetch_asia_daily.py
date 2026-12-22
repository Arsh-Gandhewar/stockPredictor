"""Phase 21: Fetch daily OHLC for Asia-lead indices via yfinance and write tracked SHA-256 manifests."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd
import yfinance as yf

SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVICE_ROOT / "src"))
from nifty_fno.ml.market_clock import check_asia_ohlc_quality
SYMBOLS = {
    "n225": "^N225",
    "hsi": "^HSI",
    "ks11": "^KS11",
    "axjo": "^AXJO",
    "sse": "000001.SS",
}


def main() -> None:
    out_dir = SERVICE_ROOT / "data" / "daily_raw" / "asia"
    man_dir = SERVICE_ROOT / "docs" / "manifests"
    out_dir.mkdir(parents=True, exist_ok=True)
    man_dir.mkdir(parents=True, exist_ok=True)

    fetched_at = datetime.now(tz=timezone.utc).isoformat()
    for key, ticker in SYMBOLS.items():
        df = yf.download(ticker, start="2021-12-01", end="2026-12-21", auto_adjust=False, progress=False)
        if df is None or df.empty:
            print(f"WARNING: empty data for {key} ({ticker})", file=sys.stderr)
            continue
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [c[0] for c in df.columns]
        df = df.reset_index()
        date_col = "Date" if "Date" in df.columns else df.columns[0]
        clean = pd.DataFrame(
            {
                "symbol": ticker,
                "trade_date": pd.to_datetime(df[date_col]).dt.date.astype(str),
                "open": pd.to_numeric(df["Open"], errors="coerce"),
                "high": pd.to_numeric(df["High"], errors="coerce"),
                "low": pd.to_numeric(df["Low"], errors="coerce"),
                "close": pd.to_numeric(df["Close"], errors="coerce"),
                "volume": pd.to_numeric(df.get("Volume", 0), errors="coerce"),
            }
        ).dropna(subset=["open", "close"]).sort_values("trade_date").drop_duplicates("trade_date", keep="last")
        csv_path = out_dir / f"{key}_daily.csv"
        clean.to_csv(csv_path, index=False)
        sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()
        qual = check_asia_ohlc_quality(clean, symbol=ticker)
        man = {
            "dataset_name": f"asia_{key}_daily",
            "source": "yfinance",
            "symbol": ticker,
            "interval": "1d",
            "fetched_at_utc": fetched_at,
            "rows": int(len(clean)),
            "first_date": str(clean["trade_date"].iloc[0]),
            "last_date": str(clean["trade_date"].iloc[-1]),
            "sha256": sha,
            "raw_csv_relative_path": f"services/nifty-fno/data/daily_raw/asia/{key}_daily.csv",
            "quality": qual,
        }
        (man_dir / f"asia_{key}_daily.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
        print(f"Fetched {key} ({ticker}): rows={len(clean)} {man['first_date']}->{man['last_date']} sha16={sha[:16]}")


if __name__ == "__main__":
    main()
