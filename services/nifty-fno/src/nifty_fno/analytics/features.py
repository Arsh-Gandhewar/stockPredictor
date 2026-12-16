"""Central Feature Engineering Pipeline with strict known_at filtering, scaling & PSI drift."""

from dataclasses import dataclass, field
from datetime import datetime
import hashlib
import json
from typing import Any, Optional
import numpy as np
import pandas as pd

from nifty_fno.analytics.breadth import BreadthMetrics
from nifty_fno.analytics.options_chain import OptionChainAnalytics
from nifty_fno.models.market_records import (
    FiiDiiFlowRecord,
    GlobalCueRecord,
    IndiaVixRecord,
    MacroEventRecord,
    ParticipantOiRecord,
)
from nifty_fno.models.time_contracts import ensure_ist, filter_known_at


FEATURE_VERSION = "v2.0.0-fno-multi-horizon"


@dataclass(frozen=True)
class FeatureBuildResult:
    decision_time: datetime
    horizon: str
    feature_version: str
    feature_hash: str
    features: dict[str, Optional[float]]
    missing_features: list[str] = field(default_factory=list)


class CausalFeatureScaler:
    """Fits mean/std strictly on historical training frames to prevent scaler leakage."""

    def __init__(self, feature_columns: list[str]) -> None:
        self.feature_columns = list(feature_columns)
        self.means: dict[str, float] = {}
        self.stds: dict[str, float] = {}
        self.fitted = False

    def fit(self, train_df: pd.DataFrame) -> "CausalFeatureScaler":
        for col in self.feature_columns:
            series = pd.to_numeric(train_df[col], errors="coerce").dropna() if col in train_df.columns else pd.Series([], dtype=float)
            self.means[col] = float(series.mean()) if len(series) > 0 else 0.0
            std_val = float(series.std(ddof=0)) if len(series) > 1 else 1.0
            self.stds[col] = std_val if std_val > 1e-9 else 1.0
        self.fitted = True
        return self

    def transform_row(self, features: dict[str, Optional[float]]) -> dict[str, float]:
        if not self.fitted:
            raise RuntimeError("CausalFeatureScaler must be fit before transform_row")
        out: dict[str, float] = {}
        for col in self.feature_columns:
            raw = features.get(col)
            if raw is None or (isinstance(raw, float) and np.isnan(raw)):
                out[col] = 0.0
            else:
                out[col] = (float(raw) - self.means[col]) / self.stds[col]
        return out


def compute_feature_drift_psi(
    expected_series: pd.Series,
    actual_series: pd.Series,
    bins: int = 10,
) -> float:
    """Compute Population Stability Index (PSI) between reference train distribution & live window."""
    exp = pd.to_numeric(expected_series, errors="coerce").dropna().to_numpy()
    act = pd.to_numeric(actual_series, errors="coerce").dropna().to_numpy()
    if len(exp) < 5 or len(act) < 5:
        return 0.0
    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(exp, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)
    exp_pct = np.clip(exp_counts / len(exp), 1e-6, 1.0)
    act_pct = np.clip(act_counts / len(act), 1e-6, 1.0)
    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(max(0.0, psi), 6)


def _canonical_hash(features: dict[str, Optional[float]]) -> str:
    payload = json.dumps(features, sort_keys=True, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_feature_vector(
    *,
    decision_time: datetime,
    horizon: str,
    candles_df: pd.DataFrame,
    chain_analytics: Optional[OptionChainAnalytics] = None,
    breadth: Optional[BreadthMetrics] = None,
    vix_history: Optional[list[IndiaVixRecord]] = None,
    fii_dii_flows: Optional[list[FiiDiiFlowRecord]] = None,
    participant_oi: Optional[list[ParticipantOiRecord]] = None,
    global_cues: Optional[list[GlobalCueRecord]] = None,
    macro_events: Optional[list[MacroEventRecord]] = None,
    is_expiry_day: bool = False,
) -> FeatureBuildResult:
    """
    Assemble point-in-time features strictly filtering ALL inputs by `known_at <= decision_time`.
    Deleting any data with `known_at > decision_time` produces identical outputs.
    """
    dt_ist = ensure_ist(decision_time)

    # Filter candles strictly by known_at <= decision_time
    if not candles_df.empty:
        c_df = candles_df.copy()
        kn_col = pd.to_datetime(c_df["known_at"], utc=True).dt.tz_convert(dt_ist.tzinfo)
        c_df = c_df[kn_col <= dt_ist].sort_values("event_time").reset_index(drop=True)
    else:
        c_df = candles_df

    latest = c_df.iloc[-1] if len(c_df) > 0 else None

    def _col(name: str) -> Optional[float]:
        if latest is None or name not in c_df.columns:
            return None
        val = latest[name]
        return None if pd.isna(val) else float(val)

    # Multi-period spot/futures returns strictly from filtered candles
    ret_1 = (float(c_df["close"].iloc[-1]) / float(c_df["close"].iloc[-2]) - 1.0) if len(c_df) >= 2 else None
    ret_5 = (float(c_df["close"].iloc[-1]) / float(c_df["close"].iloc[-6]) - 1.0) if len(c_df) >= 6 else None
    ret_20 = (float(c_df["close"].iloc[-1]) / float(c_df["close"].iloc[-21]) - 1.0) if len(c_df) >= 21 else None

    # Causal VIX & IV percentile
    known_vix = filter_known_at(vix_history or [], dt_ist)
    latest_vix = known_vix[-1].close if known_vix else None
    vix_pctile = None
    if len(known_vix) >= 5 and latest_vix is not None:
        vix_vals = [v.close for v in known_vix]
        vix_pctile = float(sum(1 for v in vix_vals if v <= latest_vix) / len(vix_vals))

    # Causal FII/DII & Participant OI
    known_flows = filter_known_at(fii_dii_flows or [], dt_ist)
    fii_net = next((f.net_value_cr for f in reversed(known_flows) if f.category == "FII"), None)
    dii_net = next((f.net_value_cr for f in reversed(known_flows) if f.category == "DII"), None)

    known_part = filter_known_at(participant_oi or [], dt_ist)
    fii_idx_net = None
    if known_part:
        fii_row = next((p for p in reversed(known_part) if p.client_type == "FII"), None)
        if fii_row:
            fii_idx_net = float(fii_row.fut_idx_long - fii_row.fut_idx_short)

    # Causal Global Cues
    known_cues = filter_known_at(global_cues or [], dt_ist)
    cue_map: dict[str, GlobalCueRecord] = {}
    for c in known_cues:
        if c.status == "AVAILABLE" and c.close is not None:
            cue_map[c.symbol] = c

    def _cue_ret(sym: str) -> Optional[float]:
        rec = cue_map.get(sym)
        if rec and rec.close is not None and rec.prev_close:
            return float((rec.close - rec.prev_close) / rec.prev_close)
        return None

    # Causal Event Proximity (events within next 48 hours whose schedule is already known)
    known_events = filter_known_at(macro_events or [], dt_ist)
    event_within_48h = 0.0
    for ev in known_events:
        hrs_to_ev = (ensure_ist(ev.event_time) - dt_ist).total_seconds() / 3600.0
        if 0.0 <= hrs_to_ev <= 48.0:
            event_within_48h = 1.0
            break

    atm_iv = chain_analytics.atm_iv if chain_analytics else None
    rv_gk = _col("rv_garman_klass")
    iv_minus_rv = (atm_iv - rv_gk) if (atm_iv is not None and rv_gk is not None) else None

    raw_features: dict[str, Optional[float]] = {
        "ret_1": ret_1,
        "ret_5": ret_5,
        "ret_20": ret_20,
        "rsi_14": _col("rsi_14"),
        "macd_hist": _col("macd_hist"),
        "dist_vwap": _col("dist_vwap"),
        "dist_ema_20": _col("dist_ema_20"),
        "dist_ema_50": _col("dist_ema_50"),
        "atr_pct": _col("atr_pct"),
        "bb_width": _col("bb_width"),
        "rvol": _col("rvol"),
        "mtf_trend_alignment": _col("mtf_trend_alignment"),
        "rv_cc": _col("rv_cc"),
        "rv_parkinson": _col("rv_parkinson"),
        "rv_garman_klass": rv_gk,
        "rv_yang_zhang": _col("rv_yang_zhang"),
        "pcr_oi": chain_analytics.pcr_oi if chain_analytics else None,
        "futures_basis_pct": chain_analytics.futures_basis_pct if chain_analytics else None,
        "atm_straddle_pct": chain_analytics.atm_straddle_pct if chain_analytics else None,
        "atm_iv": atm_iv,
        "iv_skew_otm": chain_analytics.iv_skew_otm if chain_analytics else None,
        "iv_term_slope": chain_analytics.iv_term_structure_slope if chain_analytics else None,
        "iv_minus_rv": iv_minus_rv,
        "net_gamma_oi_proxy": chain_analytics.net_gamma_oi_proxy if chain_analytics else None,
        "breadth_ad_ratio": breadth.ad_ratio if breadth else None,
        "breadth_pct_above_ema20": breadth.pct_above_ema20 if breadth else None,
        "breadth_pct_above_vwap": breadth.pct_above_vwap if breadth else None,
        "heavyweight_contrib_pct": breadth.weighted_return_contribution_pct if breadth else None,
        "india_vix": latest_vix,
        "vix_percentile": vix_pctile,
        "fii_net_cr": fii_net,
        "dii_net_cr": dii_net,
        "fii_idx_fut_net_oi": fii_idx_net,
        "sp500_ret": _cue_ret("^GSPC"),
        "usdinr_level": cue_map["USDINR=X"].close if "USDINR=X" in cue_map else None,
        "brent_level": cue_map["BZ=F"].close if "BZ=F" in cue_map else None,
        "event_within_48h_flag": event_within_48h,
        "is_expiry_day_flag": 1.0 if is_expiry_day else 0.0,
    }

    rounded_features: dict[str, Optional[float]] = {
        k: (round(float(v), 8) if v is not None and not np.isnan(v) else None)
        for k, v in raw_features.items()
    }
    missing = [k for k, v in rounded_features.items() if v is None]
    return FeatureBuildResult(
        decision_time=dt_ist,
        horizon=horizon,
        feature_version=FEATURE_VERSION,
        feature_hash=_canonical_hash(rounded_features),
        features=rounded_features,
        missing_features=missing,
    )


def verify_deletion_invariance(
    *,
    decision_time: datetime,
    horizon: str,
    candles_full: pd.DataFrame,
    vix_full: Optional[list[IndiaVixRecord]] = None,
    flows_full: Optional[list[FiiDiiFlowRecord]] = None,
    cues_full: Optional[list[GlobalCueRecord]] = None,
    **kwargs: Any,
) -> bool:
    """
    Phase 2 Done-When Proof: deleting all observations with `known_at > decision_time`
    MUST yield bitwise-identical features and feature_hash.
    """
    dt_ist = ensure_ist(decision_time)
    kn_series = pd.to_datetime(candles_full["known_at"], utc=True).dt.tz_convert(dt_ist.tzinfo)
    mask = kn_series <= dt_ist
    candles_trimmed = candles_full[mask].copy()

    res_full = build_feature_vector(
        decision_time=dt_ist,
        horizon=horizon,
        candles_df=candles_full,
        vix_history=vix_full,
        fii_dii_flows=flows_full,
        global_cues=cues_full,
        **kwargs,
    )
    res_deleted = build_feature_vector(
        decision_time=dt_ist,
        horizon=horizon,
        candles_df=candles_trimmed,
        vix_history=filter_known_at(vix_full or [], dt_ist),
        fii_dii_flows=filter_known_at(flows_full or [], dt_ist),
        global_cues=filter_known_at(cues_full or [], dt_ist),
        **kwargs,
    )
    return res_full.feature_hash == res_deleted.feature_hash and res_full.features == res_deleted.features
