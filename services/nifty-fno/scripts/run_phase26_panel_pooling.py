"""Phase 26/27: Panel pooling (`NIFTY`, `BANKNIFTY`, `FINNIFTY`, `MIDCPNIFTY`) with fail-loud guards.

Phase 27 fixes:
- Actually computes per-underlying parity-forward ATM IV (Phase 18 `infer_per_expiry_forward_pcp` +
  `_atm_iv_v3`) and forward GK variance, appending every underlying's rows into `pooled_frames`.
- Adds Driscoll-Kraay covariance (cross-sectional score aggregation by `trade_date` + Bartlett
  kernel across dates) alongside date-clustered SEs.
- Reports per-underlying encompassing OLS results individually.
- Fails loudly (non-zero exit) in `--mode panel` if ANY requested underlying has 0 spot rows,
  0 FO option rows, or 0 valid IV/variance rows.
- Supports explicit `--mode nifty-only` (labeled `status: "NIFTY_ONLY"`, never "pooled") writing
  to `docs/phase26_nifty_only_report.json` without overwriting the INVALID marker on
  `docs/phase26_panel_pooling_report.json`.
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import time as time_mod
from typing import Any, Optional
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from scipy.stats import t as t_dist
import statsmodels.api as sm
import yaml
import yfinance as yf

SERVICE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SERVICE_ROOT.parents[1]
sys.path.insert(0, str(SERVICE_ROOT / "src"))

from nifty_fno.calendar_rules import NSEExpiryCalendar
from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.ml.daily_fno_features_v3 import _atm_iv_v3, infer_per_expiry_forward_pcp
from nifty_fno.ml.evaluation import load_eval_protocol
from nifty_fno.ml.evaluation_vol import build_forward_realized_var, garman_klass_bar_variance
from nifty_fno.ml.provenance import build_run_provenance

SPOT_TICKERS = {
    "BANKNIFTY": "^NSEBANK",
    "FINNIFTY": "NIFTY_FIN_SERVICE.NS",
    "MIDCPNIFTY": "NIFTY_MID_SELECT.NS",
}


def validate_panel_non_empty(
    *,
    expected_underlyings: list[str],
    per_underlying_rows: dict[str, int],
) -> None:
    """Fail loudly if ANY requested underlying has 0 valid rows."""
    empty = [sym for sym in expected_underlyings if int(per_underlying_rows.get(sym, 0)) <= 0]
    if empty:
        raise RuntimeError(
            f"Panel pooling aborted: zero valid rows for underlying(s) {empty}. "
            f"Coverage={per_underlying_rows}. Use --mode nifty-only if running NIFTY alone."
        )


def compute_driscoll_kraay_ols(
    df: pd.DataFrame,
    *,
    y_col: str,
    x_cols: list[str],
    date_col: str = "trade_date",
    max_lags: Optional[int] = None,
) -> dict[str, Any]:
    """
    Driscoll-Kraay (1998) panel OLS covariance estimator correcting BOTH cross-sectional
    dependence (sum scores within each date `t`) AND serial autocorrelation (Bartlett kernel
    across ordered unique dates `t`).
    """
    work = df[[date_col, y_col, *x_cols]].dropna().copy()
    work["_dkey"] = work[date_col].astype(str)
    work = work.sort_values("_dkey").reset_index(drop=True)
    y = work[y_col].to_numpy(dtype=float)
    X = sm.add_constant(work[x_cols].to_numpy(dtype=float), has_constant="add")
    n_obs, k_params = X.shape
    ols = sm.OLS(y, X).fit()
    resid = y - ols.predict(X)
    XtX_inv = np.linalg.pinv(X.T @ X)

    # Aggregate score vectors g_t = sum_{i in t} x_{it} * e_{it} across unique sorted dates
    scores_it = X * resid[:, None]
    date_codes, uniques = pd.factorize(work["_dkey"], sort=True)
    t_len = len(uniques)
    g = np.zeros((t_len, k_params), dtype=float)
    np.add.at(g, date_codes, scores_it)

    if max_lags is None:
        lags = int(math.floor(4.0 * ((max(t_len, 1) / 100.0) ** (2.0 / 9.0))))
    else:
        lags = int(max_lags)
    lags = max(0, min(lags, max(0, t_len - 2)))

    omega = g.T @ g
    for lag in range(1, lags + 1):
        w = 1.0 - (lag / float(lags + 1))
        gamma_l = g[lag:].T @ g[:-lag]
        omega += w * (gamma_l + gamma_l.T)

    cov_dk = XtX_inv @ omega @ XtX_inv
    se_dk = np.sqrt(np.maximum(np.diag(cov_dk), 0.0))
    dof = max(1, t_len - k_params)
    t_dk = ols.params / np.where(se_dk > 0.0, se_dk, np.nan)
    p_dk = 2.0 * (1.0 - t_dist.cdf(np.abs(t_dk), df=dof))

    res_cl = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": work["_dkey"].to_numpy()})
    return {
        "n_obs": int(n_obs),
        "n_dates": int(t_len),
        "max_lags": int(lags),
        "params": [float(v) for v in ols.params],
        "naive_se": [float(v) for v in ols.bse],
        "cluster_se": [float(v) for v in res_cl.bse],
        "cluster_p_values": [float(v) for v in res_cl.pvalues],
        "se": [float(v) for v in se_dk],
        "t_stats": [float(v) if np.isfinite(v) else None for v in t_dk],
        "p_values": [float(v) if np.isfinite(v) else None for v in p_dk],
        "r2": float(ols.rsquared),
    }


def _normalize_udiff_options(sub: pd.DataFrame) -> pd.DataFrame:
    """Normalize NSE UDiFF or legacy FO bhavcopy columns into Phase 18 v3 option schema."""
    if sub.empty:
        return pd.DataFrame()
    col_map = {
        "TckrSymb": "symbol",
        "SYMBOL": "symbol",
        "XpryDt": "expiry_date",
        "EXPIRY_DT": "expiry_date",
        "StrkPric": "strike",
        "STRIKE_PR": "strike",
        "OptnTp": "option_type",
        "OPTION_TYP": "option_type",
        "ClsPric": "close",
        "CLOSE": "close",
        "SttlmPric": "settlement_price",
        "SETTLE_PR": "settlement_price",
        "TtlTradgVol": "contracts_traded",
        "CONTRACTS": "contracts_traded",
    }
    ren = {k: v for k, v in col_map.items() if k in sub.columns}
    w = sub.rename(columns=ren).copy()
    w["trade_date"] = pd.to_datetime(w["trade_date"]).dt.date
    w["expiry_date"] = pd.to_datetime(w["expiry_date"]).dt.date
    w["strike"] = pd.to_numeric(w["strike"], errors="coerce")
    w["close"] = pd.to_numeric(w["close"], errors="coerce")
    w["settlement_price"] = pd.to_numeric(w.get("settlement_price", np.nan), errors="coerce")
    w["contracts_traded"] = pd.to_numeric(w.get("contracts_traded", 0), errors="coerce").fillna(0).astype(int)
    w["option_type"] = w["option_type"].astype(str).str.upper()
    return w.dropna(subset=["expiry_date", "strike"])


def _extract_underlying_daily_iv_frame(
    sym: str,
    fo_sym_df: pd.DataFrame,
    spot_df: pd.DataFrame,
    *,
    min_dte_days: int = 3,
    rate: float = 0.065,
) -> pd.DataFrame:
    """Compute daily parity-forward ATM IV (nearest expiry >= min_dte_days) & forward GK variance."""
    if fo_sym_df.empty or spot_df.empty:
        return pd.DataFrame()
    opts = _normalize_udiff_options(fo_sym_df)
    sp = spot_df.copy()
    sp["trade_date"] = pd.to_datetime(sp["trade_date"]).dt.date
    sp = sp.sort_values("trade_date").drop_duplicates("trade_date", keep="last").reset_index(drop=True)
    spot_close_map = dict(zip(sp["trade_date"], sp["close"].astype(float)))

    iv_rows: list[dict[str, Any]] = []
    for td, grp in opts.groupby("trade_date", sort=True):
        s_cl = spot_close_map.get(td, float("nan"))
        if not math.isfinite(s_cl) or s_cl <= 0.0:
            continue
        eligible_exps = sorted(e for e in grp["expiry_date"].unique() if (e - td).days >= min_dte_days)
        if not eligible_exps:
            continue
        exp = eligible_exps[0]
        t_years = max(1, (exp - td).days) / 365.0
        opts_exp = grp.loc[grp["expiry_date"] == exp]
        fwd, _src = infer_per_expiry_forward_pcp(opts_exp, t_years=t_years, rate=rate, spot_close=s_cl)
        if not math.isfinite(fwd) or fwd <= 0.0:
            continue
        iv = _atm_iv_v3(
            opts_exp,
            forward=fwd,
            t_years=t_years,
            rate=rate,
            min_tick=0.05,
            min_iv_option_price_inr=1.0,
        )
        if math.isfinite(iv) and iv > 0.0:
            iv_rows.append({"trade_date": td, "iv_atm": iv, "dte_days": (exp - td).days})

    if not iv_rows:
        return pd.DataFrame()
    iv_df = pd.DataFrame(iv_rows)
    out = sp.merge(iv_df, on="trade_date", how="inner").sort_values("trade_date").reset_index(drop=True)
    out["underlying"] = sym
    out["iv_var_1d"] = np.maximum((out["iv_atm"].astype(float) ** 2) / 252.0, 1e-10)
    out["bar_var"] = garman_klass_bar_variance(out)
    out["fwd_var_1d"] = build_forward_realized_var(out["bar_var"].to_numpy(), bars_ahead=1, is_intraday=False)
    out["log_rv_d"] = np.log(out["bar_var"])
    out["log_rv_w"] = out["log_rv_d"].rolling(5, min_periods=1).mean()
    out["log_rv_m"] = out["log_rv_d"].rolling(22, min_periods=1).mean()
    return out[["trade_date", "underlying", "fwd_var_1d", "iv_var_1d", "log_rv_d", "log_rv_w", "log_rv_m"]].dropna().reset_index(drop=True)


def _fetch_bhavcopy_panel(trading_days: list[date], raw_dir: Path, man_path: Path, *, allow_download: bool = True) -> pd.DataFrame:
    raw_dir.mkdir(parents=True, exist_ok=True)
    frames: list[pd.DataFrame] = []
    manifest_rows: list[dict[str, Any]] = []
    target_syms = set(SPOT_TICKERS.keys())

    for d in trading_days:
        ymd = d.strftime("%Y%m%d")
        url = f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{ymd}_F_0000.csv.zip"
        zip_path = raw_dir / f"BhavCopy_NSE_FO_{ymd}.csv.zip"
        if zip_path.exists():
            raw_bytes = zip_path.read_bytes()
            status = 200
        elif allow_download:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                status = int(resp.status)
                raw_bytes = resp.read()
            zip_path.write_bytes(raw_bytes)
            time_mod.sleep(1.05)
        else:
            continue

        sha = hashlib.sha256(raw_bytes).hexdigest()
        manifest_rows.append({"trade_date": d.isoformat(), "url": url, "http_status": status, "bytes": len(raw_bytes), "sha256": sha})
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

    if manifest_rows:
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


def _fit_encompassing_summary(df: pd.DataFrame) -> dict[str, Any]:
    work = df.dropna().reset_index(drop=True).copy()
    X_har = sm.add_constant(work[["log_rv_d", "log_rv_w", "log_rv_m"]].to_numpy(dtype=float), has_constant="add")
    ols_har = sm.OLS(np.log(np.maximum(work["fwd_var_1d"].to_numpy(dtype=float), 1e-10)), X_har).fit()
    work["har_rv_var"] = np.exp(np.clip(ols_har.predict(X_har), -20.0, 2.0))
    dk = compute_driscoll_kraay_ols(work, y_col="fwd_var_1d", x_cols=["har_rv_var", "iv_var_1d"], date_col="trade_date")
    return {
        "n_obs": dk["n_obs"],
        "n_dates": dk["n_dates"],
        "dk_max_lags": dk["max_lags"],
        "har_coef": round(dk["params"][1], 6),
        "har_cluster_se": round(dk["cluster_se"][1], 6),
        "har_cluster_p_value": round(dk["cluster_p_values"][1], 8),
        "har_dk_se": round(dk["se"][1], 6),
        "har_dk_p_value": round(dk["p_values"][1], 8) if dk["p_values"][1] is not None else None,
        "iv_coef": round(dk["params"][2], 6),
        "iv_cluster_se": round(dk["cluster_se"][2], 6),
        "iv_cluster_p_value": round(dk["cluster_p_values"][2], 8),
        "iv_dk_se": round(dk["se"][2], 6),
        "iv_dk_p_value": round(dk["p_values"][2], 8) if dk["p_values"][2] is not None else None,
        "r2": round(dk["r2"], 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["panel", "nifty-only"], default="panel")
    parser.add_argument("--no-download", action="store_true", help="Use cached raw_fo zips only")
    args = parser.parse_args()

    cfg_path = SERVICE_ROOT / "config" / "panel_pooling_v1.yaml"
    proto_path = SERVICE_ROOT / "config" / "eval_protocol_v1.2.1.yaml"
    prov = build_run_provenance([cfg_path, proto_path], REPO_ROOT)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    proto = load_eval_protocol(version="1.2.1")

    raw_dir = SERVICE_ROOT / "data" / "daily_raw"
    archive_base = SERVICE_ROOT / "data" / "nse_archives"
    spot_nifty = pd.read_csv(raw_dir / "spot_daily.csv")
    spot_nifty["trade_date"] = pd.to_datetime(spot_nifty["trade_date"]).dt.date
    v3_fo = pd.read_parquet(archive_base / "fo_daily_v3_features.parquet")
    v3_fo["trade_date"] = pd.to_datetime(v3_fo["trade_date"]).dt.date
    nifty_df = (
        spot_nifty.merge(v3_fo[["trade_date", "iv_atm_monthly_v3"]], on="trade_date", how="inner")
        .sort_values("trade_date")
        .reset_index(drop=True)
    )
    nifty_df["underlying"] = "NIFTY"
    nifty_df["iv_var_1d"] = np.maximum((pd.to_numeric(nifty_df["iv_atm_monthly_v3"], errors="coerce") ** 2) / 252.0, 1e-10)
    nifty_df["bar_var"] = garman_klass_bar_variance(nifty_df)
    nifty_df["fwd_var_1d"] = build_forward_realized_var(nifty_df["bar_var"].to_numpy(), bars_ahead=1, is_intraday=False)
    nifty_df["log_rv_d"] = np.log(nifty_df["bar_var"])
    nifty_df["log_rv_w"] = nifty_df["log_rv_d"].rolling(5, min_periods=1).mean()
    nifty_df["log_rv_m"] = nifty_df["log_rv_d"].rolling(22, min_periods=1).mean()
    nifty_clean = nifty_df[["trade_date", "underlying", "fwd_var_1d", "iv_var_1d", "log_rv_d", "log_rv_w", "log_rv_m"]].dropna().reset_index(drop=True)

    if args.mode == "nifty-only":
        out = {
            "schema_version": cfg["schema_version"],
            "protocol_version": proto.protocol_version,
            "signal_wiring": "NONE",
            "status": "NIFTY_ONLY",
            "note": "Explicitly labeled NIFTY-only encompassing regression with Driscoll-Kraay/HAC autocorrelation-corrected SEs. Not a multi-underlying pooled panel.",
            **prov,
            "per_underlying_results": {"NIFTY": _fit_encompassing_summary(nifty_clean)},
        }
        out_path = SERVICE_ROOT / "docs" / "phase26_nifty_only_report.json"
        out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {out_path} (status=NIFTY_ONLY, n_obs={len(nifty_clean)})", flush=True)
        return

    rules = DatedRuleResolver(SERVICE_ROOT / "config" / "rules")
    cal = NSEExpiryCalendar(rules)
    end_d = date(2026, 12, 18)
    all_days = [d for d in (end_d - timedelta(days=i) for i in range(180)) if cal.is_trading_day(d)]
    recent_days = sorted(all_days)[-90:]

    raw_fo_dir = archive_base / "raw_fo"
    man_path = SERVICE_ROOT / "docs" / "manifests" / "nse_panel_fo_files.csv.gz"
    panel_fo = _fetch_bhavcopy_panel(recent_days, raw_fo_dir, man_path, allow_download=not args.no_download)

    per_underlying_coverage: dict[str, dict[str, int]] = {"NIFTY": {"spot_rows": int(len(spot_nifty)), "fo_option_rows": int(len(v3_fo)), "valid_rows": int(len(nifty_clean))}}
    per_underlying_rows: dict[str, int] = {"NIFTY": int(len(nifty_clean))}
    per_underlying_results: dict[str, Any] = {"NIFTY": _fit_encompassing_summary(nifty_clean)}
    pooled_frames: list[pd.DataFrame] = [nifty_clean]

    sym_col = "TckrSymb" if (not panel_fo.empty and "TckrSymb" in panel_fo.columns) else "SYMBOL"
    for sym, tick in SPOT_TICKERS.items():
        sp_s = _fetch_spot(tick, recent_days[0].isoformat(), (end_d + timedelta(days=1)).isoformat())
        fo_s = panel_fo.loc[panel_fo[sym_col] == sym].copy() if (not panel_fo.empty and sym_col in panel_fo.columns) else pd.DataFrame()
        valid_s = _extract_underlying_daily_iv_frame(sym, fo_s, sp_s)
        per_underlying_coverage[sym] = {
            "spot_rows": int(len(sp_s)),
            "fo_option_rows": int(len(fo_s)),
            "valid_rows": int(len(valid_s)),
        }
        per_underlying_rows[sym] = int(len(valid_s))
        if not valid_s.empty:
            pooled_frames.append(valid_s)
            if len(valid_s) >= 20:
                per_underlying_results[sym] = _fit_encompassing_summary(valid_s)

    validate_panel_non_empty(
        expected_underlyings=list(cfg["underlyings"]),
        per_underlying_rows=per_underlying_rows,
    )

    pool = pd.concat(pooled_frames, ignore_index=True).dropna().reset_index(drop=True)
    out = {
        "schema_version": cfg["schema_version"],
        "protocol_version": proto.protocol_version,
        "signal_wiring": "NONE",
        "status": "MULTI_UNDERLYING_POOLED",
        **prov,
        "panel_days_attempted": len(recent_days),
        "panel_fo_rows_fetched": int(len(panel_fo)),
        "per_underlying_coverage": per_underlying_coverage,
        "per_underlying_results": per_underlying_results,
        "pooled_encompassing_dk_and_cluster": _fit_encompassing_summary(pool),
    }
    out_path = SERVICE_ROOT / "docs" / "phase26_panel_pooling_report.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} (status=MULTI_UNDERLYING_POOLED, n_obs={len(pool)})", flush=True)


if __name__ == "__main__":
    main()
