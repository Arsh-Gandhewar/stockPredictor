"""Phase 7 reproducible runner for daily NIFTY evaluation (R3).

Caches raw Yahoo Finance daily CSVs under `data/daily_raw/` (gitignored), writes tracked
SHA256 manifests under `docs/manifests/`, rebuilds the PIT daily table, and outputs
`docs/daily_fno_eval_report.json` deterministically.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path
import sys
import urllib.request

import pandas as pd

SERVICE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SERVICE_ROOT.parents[1]
sys.path.insert(0, str(SERVICE_ROOT / "src"))

from nifty_fno.calendar_rules import NSEExpiryCalendar
from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.ml.daily_fno_dataset import (
    build_daily_fno_table,
    compare_daily_feature_sets,
    save_daily_fno_dataset,
)
from nifty_fno.ml.evaluation import load_eval_protocol
from nifty_fno.ml.registry import (
    build_dataset_manifest,
    count_lineage_candidates,
    write_dataset_manifest,
)
from nifty_fno.models.time_contracts import IST, ensure_ist
from nifty_fno.storage.parquet_store import ParquetArchiveStore


SYMBOLS: dict[str, str] = {
    "spot_daily": "^NSEI",
    "vix_daily": "^INDIAVIX",
    "sp500_daily": "^GSPC",
    "usdinr_daily": "INR=X",
    "brent_daily": "BZ=F",
}


def _fetch_yahoo_daily(symbol: str, *, range_str: str = "5y") -> pd.DataFrame:
    enc = urllib.request.quote(symbol, safe="")
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{enc}?interval=1d&range={range_str}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    res = payload["chart"]["result"][0]
    ts_list = res.get("timestamp") or []
    quote = (res.get("indicators") or {}).get("quote", [{}])[0]
    rows: list[dict[str, object]] = []
    for idx, ts in enumerate(ts_list):
        c = quote.get("close", [None])[idx]
        if c is None:
            continue
        cf = float(c)
        o = quote.get("open", [None])[idx]
        h = quote.get("high", [None])[idx]
        l = quote.get("low", [None])[idx]
        v = quote.get("volume", [0])[idx]
        ev_ist = ensure_ist(datetime.fromtimestamp(int(ts), tz=IST))
        rows.append(
            {
                "symbol": symbol,
                "trade_date": ev_ist.date().isoformat(),
                "event_time": ev_ist.isoformat(),
                "known_at": (ev_ist + timedelta(hours=1)).isoformat(),
                "open": float(o) if o is not None else cf,
                "high": float(h) if h is not None else cf,
                "low": float(l) if l is not None else cf,
                "close": cf,
                "volume": float(v) if v is not None else 0.0,
            }
        )
    return pd.DataFrame(rows).drop_duplicates(subset=["trade_date"]).sort_values("trade_date").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="Re-fetch Yahoo Finance daily CSVs into data/daily_raw/")
    parser.add_argument("--protocol-version", default="1.1.0", help="Evaluation protocol version (1.0.0 or 1.1.0)")
    args = parser.parse_args()

    raw_dir = SERVICE_ROOT / "data" / "daily_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir = SERVICE_ROOT / "docs" / "manifests"
    docs_dir = SERVICE_ROOT / "docs"
    reg_path = docs_dir / "candidate_registry.json"

    loaded: dict[str, pd.DataFrame] = {}
    manifest_hashes: dict[str, str] = {}
    for key, sym in SYMBOLS.items():
        csv_path = raw_dir / f"{key}.csv"
        if args.refresh or not csv_path.exists():
            df = _fetch_yahoo_daily(sym, range_str="5y")
            df.to_csv(csv_path, index=False)
        else:
            df = pd.read_csv(csv_path)
        loaded[key] = df
        man = build_dataset_manifest(
            dataset_name=f"daily_{key}",
            file_path=csv_path,
            source="yahoo_finance_v8_chart",
            symbol=sym,
            interval="1d",
            schema_version="ohlcv-daily-v1",
            repo_root=REPO_ROOT,
            ts_col="trade_date",
        )
        write_dataset_manifest(man, manifests_dir)
        manifest_hashes[key] = man["manifest_hash"]

    global_cues = pd.concat(
        [loaded["sp500_daily"], loaded["usdinr_daily"], loaded["brent_daily"]],
        ignore_index=True,
    )
    rules = DatedRuleResolver(SERVICE_ROOT / "config" / "rules")
    calendar = NSEExpiryCalendar(rules)

    daily_df, ds_manifest = build_daily_fno_table(
        spot_daily_df=loaded["spot_daily"],
        vix_daily_df=loaded["vix_daily"],
        global_cues_df=global_cues,
        rules=rules,
        calendar=calendar,
        include_pattern_flags=True,
    )
    store = ParquetArchiveStore(SERVICE_ROOT / "data" / "parquet")
    save_daily_fno_dataset(daily_df, ds_manifest, store, dataset_name="daily_fno_v1")

    proto = load_eval_protocol(version=args.protocol_version)
    from nifty_fno.ml.provenance import build_run_provenance

    prov = build_run_provenance(
        [SERVICE_ROOT / "config" / f"eval_protocol_v{proto.protocol_version}.yaml"],
        SERVICE_ROOT.parents[1],
    )
    n_cand = max(1, count_lineage_candidates(reg_path, "daily_nsei")) if reg_path.exists() else 9
    comparison = compare_daily_feature_sets(daily_df, horizons=("1d", "3d", "7d"), protocol=proto)
    payload = {
        "generated_by": "scripts/run_daily_eval.py",
        "protocol_version": proto.protocol_version,
        **prov,
        "cumulative_daily_candidates": n_cand,
        "source_manifest_hashes": manifest_hashes,
        "manifest": ds_manifest.to_dict(),
        "comparison": comparison,
    }
    out_path = docs_dir / "daily_fno_eval_report.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} (rows={len(daily_df)}, protocol={proto.protocol_version})")


if __name__ == "__main__":
    main()
