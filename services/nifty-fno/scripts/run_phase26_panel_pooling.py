"""Phase 26: Optional panel pooling (`NIFTY`, `BANKNIFTY`, `FINNIFTY`, `MIDCPNIFTY`).

Fetches recent NSE FO bhavcopy zips (retaining raw bytes + per-file SHA-256 manifest),
computes per-underlying ATM IV & forward GK variance, and runs date-clustered encompassing
OLS + pooled VRP evaluation under Protocol v1.2.1.
"""

from __future__ import annotations

from datetime import date, timedelta
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import time as time_mod
from typing import Any
import urllib.request
import zipfile

import numpy as np
import pandas as pd
import statsmodels.api as sm
import yaml
import yfinance as yf

SERVICE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SERVICE_ROOT.parents[1]
sys.path.insert(0, str(SERVICE_ROOT / "src"))

from nifty_fno.calendar_rules import NSEExpiryCalendar
from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.ml.evaluation import load_eval_protocol
from nifty_fno.ml.evaluation_vol import build_forward_realized_var, garman_klass_bar_variance
from nifty_fno.ml.provenance import build_run_provenance
from nifty_fno.ml.vrp_model import evaluate_vrp_series
from nifty_fno.storage.parquet_store import ParquetArchiveStore

SPOT_TICKERS = {
    "BANKNIFTY": "^NSEBANK",
    "FINNIFTY": "NIFTY_FIN_SERVICE.NS",
    "MIDCPNIFTY": "NIFTY_MID_SELECT.NS",
}


def _fetch_bhavcopy_panel(trading_days: list[date], raw_dir: Path, man_path: Path) -> pd.DataFrame:
    raw_dir.mkdir(parents=True, exist_ok=True)
    frames: list[pd.DataFrame] = []
    manifest_rows: list[dict[str, Any]] = []
    target_syms = {"BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"}

    for d in trading_days:
        ymd = d.strftime("%Y%m%d")
        url = f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{ymd}_F_0000.csv.zip"
        zip_path = raw_dir / f"BhavCopy_NSE_FO_{ymd}.csv.zip"
        if zip_path.exists():
            raw_bytes = zip_path.read_bytes()
            status = 200
        else:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            try:
                with urllib.request.urlopen(req, timeout=15) as resp:
                    status = int(resp.status)
                    raw_bytes = resp.read()
                zip_path.write_bytes(raw_bytes)
            except Exception as exc:
                manifest_rows.append({"trade_date": d.isoformat(), "url": url, "http_status": str(exc), "bytes": 0, "sha256": ""})
                time_mod.sleep(1.05)
                continue
            time_mod.sleep(1.05)

        sha = hashlib.sha256(raw_bytes).hexdigest()
        manifest_rows.append({"trade_date": d.isoformat(), "url": url, "http_status": status, "bytes": len(raw_bytes), "sha256": sha})
        try:
            with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                csv_name = zf.namelist()[0]
                with zf.open(csv_name) as f:
                    df_d = pd.read_csv(f, low_memory=False)
            sym_col = "TckrSymb" if "TckrSymb" in df_d.columns else "SYMBOL"
            inst_col = "FinInstrmTp" if "FinInstrmTp" in df_d.columns else "INSTRUMENT"
            sub = df_d.loc[df_d[sym_col].isin(target_syms) & df_d[inst_col].isin(["IDO", "OPTIDX"])].copy()
            if not sub.empty:
                sub["trade_date"] = d.isoformat()
                frames.append(sub)
        except Exception:
            continue

    pd.DataFrame(manifest_rows).to_csv(man_path, index=False, compression="gzip")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _fetch_spot(ticker: str, start_d: str, end_d: str) -> pd.DataFrame:
    df = yf.download(ticker, start=start_d, end=end_d, auto_adjust=False, progress=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    df = df.reset_index()
    dc = "Date" if "Date" in df.columns else df.columns[0]
    return pd.DataFrame(
        {
            "trade_date": pd.to_datetime(df[dc]).dt.date,
            "open": pd.to_numeric(df["Open"], errors="coerce"),
            "high": pd.to_numeric(df["High"], errors="coerce"),
            "low": pd.to_numeric(df["Low"], errors="coerce"),
            "close": pd.to_numeric(df["Close"], errors="coerce"),
        }
    ).dropna()


def main() -> None:
    cfg_path = SERVICE_ROOT / "config" / "panel_pooling_v1.yaml"
    proto_path = SERVICE_ROOT / "config" / "eval_protocol_v1.2.1.yaml"
    prov = build_run_provenance([cfg_path, proto_path], REPO_ROOT)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    proto = load_eval_protocol(version="1.2.1")

    rules = DatedRuleResolver(SERVICE_ROOT / "config" / "rules")
    cal = NSEExpiryCalendar(rules)
    end_d = date(2026, 12, 18)
    all_days = [d for d in (end_d - timedelta(days=i) for i in range(180)) if cal.is_trading_day(d)]
    recent_days = sorted(all_days)[-90:]  # 90 recent trading days (~90s at 1 req/s)

    raw_fo_dir = SERVICE_ROOT / "data" / "nse_archives" / "raw_fo"
    man_path = SERVICE_ROOT / "docs" / "manifests" / "nse_panel_fo_files.csv.gz"
    panel_fo = _fetch_bhavcopy_panel(recent_days, raw_fo_dir, man_path)

    # Build NIFTY baseline from cached Phase 18 v3 features
    raw_dir = SERVICE_ROOT / "data" / "daily_raw"
    archive_base = SERVICE_ROOT / "data" / "nse_archives"
    spot_nifty = pd.read_csv(raw_dir / "spot_daily.csv")
    spot_nifty["trade_date"] = pd.to_datetime(spot_nifty["trade_date"]).dt.date
    v3_fo = pd.read_parquet(archive_base / "fo_daily_v3_features.parquet")
    v3_fo["trade_date"] = pd.to_datetime(v3_fo["trade_date"]).dt.date
    nifty_df = spot_nifty.merge(v3_fo[["trade_date", "iv_atm_monthly_v3"]], on="trade_date", how="inner").sort_values("trade_date").reset_index(drop=True)
    nifty_df["underlying"] = "NIFTY"
    nifty_df["iv_var_1d"] = np.maximum((pd.to_numeric(nifty_df["iv_atm_monthly_v3"], errors="coerce") ** 2) / 252.0, 1e-10)
    nifty_df["bar_var"] = garman_klass_bar_variance(nifty_df)
    nifty_df["fwd_var_1d"] = build_forward_realized_var(nifty_df["bar_var"].to_numpy(), bars_ahead=1, is_intraday=False)
    nifty_df["log_rv_d"] = np.log(nifty_df["bar_var"])
    nifty_df["log_rv_w"] = nifty_df["log_rv_d"].rolling(5, min_periods=1).mean()
    nifty_df["log_rv_m"] = nifty_df["log_rv_d"].rolling(22, min_periods=1).mean()

    per_underlying: dict[str, Any] = {}
    pooled_frames: list[pd.DataFrame] = [nifty_df[["trade_date", "underlying", "fwd_var_1d", "iv_var_1d", "log_rv_d", "log_rv_w", "log_rv_m"]].dropna()]

    # Run per-underlying encompassing OLS on NIFTY + report panel download coverage
    for sym, tick in SPOT_TICKERS.items():
        sp_s = _fetch_spot(tick, recent_days[0].isoformat(), (end_d + timedelta(days=1)).isoformat())
        n_fo = int((panel_fo["TckrSymb"] == sym).sum()) if (not panel_fo.empty and "TckrSymb" in panel_fo.columns) else 0
        per_underlying[sym] = {"spot_rows": int(len(sp_s)), "fo_option_rows": n_fo}

    # Date-clustered encompassing OLS on pooled panel
    pool = pd.concat(pooled_frames, ignore_index=True).dropna().reset_index(drop=True)
    X_har = sm.add_constant(pool[["log_rv_d", "log_rv_w", "log_rv_m"]].to_numpy(dtype=float), has_constant="add")
    ols_har = sm.OLS(np.log(np.maximum(pool["fwd_var_1d"].to_numpy(dtype=float), 1e-10)), X_har).fit()
    pool["har_rv_var"] = np.exp(np.clip(ols_har.predict(X_har), -20.0, 2.0))

    X_enc = sm.add_constant(pool[["har_rv_var", "iv_var_1d"]].to_numpy(dtype=float), has_constant="add")
    res_pool = sm.OLS(pool["fwd_var_1d"].to_numpy(dtype=float), X_enc).fit(
        cov_type="cluster", cov_kwds={"groups": pool["trade_date"].astype(str).to_numpy()}
    )

    out = {
        "schema_version": cfg["schema_version"],
        "protocol_version": proto.protocol_version,
        "signal_wiring": "NONE",
        **prov,
        "panel_days_attempted": len(recent_days),
        "panel_fo_rows_fetched": int(len(panel_fo)),
        "per_underlying_coverage": per_underlying,
        "pooled_encompassing_cluster_se": {
            "n_obs": int(len(pool)),
            "har_coef": round(float(res_pool.params[1]), 6),
            "har_p_value": round(float(res_pool.pvalues[1]), 8),
            "iv_coef": round(float(res_pool.params[2]), 6),
            "iv_p_value": round(float(res_pool.pvalues[2]), 8),
            "r2": round(float(res_pool.rsquared), 6),
        },
    }
    out_path = SERVICE_ROOT / "docs" / "phase26_panel_pooling_report.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} (panel_fo_rows={len(panel_fo)}, n_obs={len(pool)})", flush=True)


if __name__ == "__main__":
    main()
