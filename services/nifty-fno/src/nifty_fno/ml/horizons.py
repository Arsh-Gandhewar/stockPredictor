"""Nine canonical prediction horizons, session-aware labeling, dynamic deadband, and walk-forward splits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Optional
import numpy as np
import pandas as pd

from nifty_fno.models.time_contracts import IST


@dataclass(frozen=True)
class HorizonSpec:
    name: str
    minutes: int
    bars_ahead: int
    purge_bars: int
    embargo_bars: int
    holding_label: str
    bar_interval: str = "15m"

    @property
    def is_intraday(self) -> bool:
        return self.bar_interval != "1d"


HORIZONS: tuple[str, ...] = (
    "1m",
    "5m",
    "15m",
    "30m",
    "60m",
    "intraday",
    "1d",
    "3d",
    "7d",
)

# Canonical parity with apps/web/src/lib/fno-quant-models.ts::HORIZON_SPECS
# Note: `intraday` uses 5 bars on 60m candles (strictly within-session, parity choice over variable session-close length).
HORIZON_CONFIGS: dict[str, HorizonSpec] = {
    "1m": HorizonSpec("1m", 1, 1, 2, 1, "1 minute", bar_interval="1m"),
    "5m": HorizonSpec("5m", 5, 1, 2, 1, "5 minutes", bar_interval="5m"),
    "15m": HorizonSpec("15m", 15, 1, 2, 1, "15 minutes", bar_interval="15m"),
    "30m": HorizonSpec("30m", 30, 2, 3, 1, "30 minutes", bar_interval="15m"),
    "60m": HorizonSpec("60m", 60, 1, 2, 1, "60 minutes", bar_interval="60m"),
    "intraday": HorizonSpec("intraday", 300, 5, 6, 2, "Intraday session (~5h)", bar_interval="60m"),
    "1d": HorizonSpec("1d", 375, 1, 2, 1, "1 trading day", bar_interval="1d"),
    "3d": HorizonSpec("3d", 1125, 3, 4, 2, "3 trading days", bar_interval="1d"),
    "7d": HorizonSpec("7d", 1875, 5, 6, 2, "5 trading days (~1 week)", bar_interval="1d"),
}


def fit_deadband_threshold(
    fwd_returns: np.ndarray | pd.Series,
    *,
    quantile: float = 0.34,
    min_floor: float = 0.0001,
) -> float:
    """Fit symmetric flat-class deadband strictly on training forward returns (shared across trainers)."""
    vals = np.asarray(fwd_returns, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return min_floor
    return float(max(min_floor, np.quantile(np.abs(vals), quantile)))


def compute_session_aware_forward_labels(
    df: pd.DataFrame,
    *,
    bars_ahead: int,
    is_intraday: bool,
) -> pd.DataFrame:
    """
    Compute strictly forward return, forward high/low range, and exact start/end timestamps.
    For intraday horizons, rows whose target bar crosses an IST trading session date boundary
    are masked to NaN (preventing overnight 15:30 -> 09:15 gap contamination).
    """
    work = df.sort_values("event_time").reset_index(drop=True).copy()
    ev_ist = pd.to_datetime(work["event_time"])
    if ev_ist.dt.tz is None:
        ev_ist = ev_ist.dt.tz_localize(IST)
    else:
        ev_ist = ev_ist.dt.tz_convert(IST)

    close = work["close"].astype(float)
    high = work["high"].astype(float)
    low = work["low"].astype(float)
    k = max(1, int(bars_ahead))

    fut_close = close.shift(-k)
    fwd_ret = (fut_close / close.replace(0.0, np.nan)) - 1.0
    target_end_time = ev_ist.shift(-k)

    if is_intraday:
        sess_date = ev_ist.dt.date
        target_sess = sess_date.shift(-k)
        same_session = target_sess == sess_date
        # Compute forward k-bar max(high) / min(low) strictly within each IST session
        fwd_high = pd.Series(np.nan, index=work.index, dtype=float)
        fwd_low = pd.Series(np.nan, index=work.index, dtype=float)
        for _, grp_idx in work.groupby(sess_date, sort=False).groups.items():
            idx_list = grp_idx
            h_s = high.loc[idx_list]
            l_s = low.loc[idx_list]
            fwd_high.loc[idx_list] = h_s.iloc[::-1].rolling(k, min_periods=k).max().iloc[::-1].shift(-1)
            fwd_low.loc[idx_list] = l_s.iloc[::-1].rolling(k, min_periods=k).min().iloc[::-1].shift(-1)
        fwd_ret = fwd_ret.where(same_session, np.nan)
        fwd_high = fwd_high.where(same_session, np.nan)
        fwd_low = fwd_low.where(same_session, np.nan)
        target_end_time = target_end_time.where(same_session, pd.NaT)
    else:
        fwd_high = high.iloc[::-1].rolling(k, min_periods=k).max().iloc[::-1].shift(-1)
        fwd_low = low.iloc[::-1].rolling(k, min_periods=k).min().iloc[::-1].shift(-1)

    fwd_range = (fwd_high - fwd_low) / close.replace(0.0, np.nan)
    work["target_start_time"] = ev_ist
    work["target_end_time"] = target_end_time
    work["target_return"] = fwd_ret
    work["target_range_pct"] = fwd_range
    return work


def build_horizon_dataset(
    df: pd.DataFrame,
    *,
    horizon: str,
    flat_threshold_return: Optional[float] = None,
    bars_ahead_override: int | None = None,
    deadband_fit_end: Optional[int] = None,
    deadband_quantile: float = 0.34,
) -> pd.DataFrame:
    """
    Generate horizon-specific session-aware forward labels (`y_dir` in {-1, 0, 1}, `y_ret`, `y_range`).
    When `flat_threshold_return` is omitted, fits the deadband via `fit_deadband_threshold`
    (callers doing walk-forward should pass fold-fitted `flat_threshold_return` explicitly).
    """
    if horizon not in HORIZON_CONFIGS:
        raise ValueError(f"Unsupported horizon '{horizon}'. Expected one of {HORIZONS}")
    spec = HORIZON_CONFIGS[horizon]
    k = bars_ahead_override if bars_ahead_override is not None else spec.bars_ahead

    labeled = compute_session_aware_forward_labels(df, bars_ahead=k, is_intraday=spec.is_intraday)
    labeled = labeled.dropna(subset=["target_return", "target_range_pct"]).reset_index(drop=True)

    if flat_threshold_return is not None:
        thresh = float(flat_threshold_return)
    elif deadband_fit_end is not None and deadband_fit_end > 0:
        thresh = fit_deadband_threshold(labeled["target_return"].iloc[:deadband_fit_end], quantile=deadband_quantile)
    else:
        thresh = fit_deadband_threshold(labeled["target_return"], quantile=deadband_quantile)

    fwd_ret = labeled["target_return"].to_numpy(dtype=float)
    labeled["target_horizon"] = horizon
    labeled["flat_threshold_used"] = thresh
    labeled["target_direction"] = np.where(
        fwd_ret > thresh,
        1,
        np.where(fwd_ret < -thresh, -1, 0),
    )
    return labeled


def purged_walk_forward_splits(
    n_rows: int,
    *,
    n_splits: int = 3,
    purge_gap: int = 2,
    embargo: int = 1,
    val_frac_of_train: float = 0.25,
    holdout_frac: float = 0.15,
) -> tuple[Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]], np.ndarray]:
    """
    Chronological purged walk-forward splits with separate validation calibration window
    and quarantined final holdout indices (never shuffled randomly).
    """
    if n_rows < 40:
        raise ValueError(f"Need at least 40 chronological samples for purged walk-forward, got {n_rows}")

    holdout_n = max(5, int(round(n_rows * holdout_frac)))
    dev_n = n_rows - holdout_n
    holdout_idx = np.arange(dev_n, n_rows)

    step = max(8, dev_n // (n_splits + 2))
    splits: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for s in range(n_splits):
        train_val_end = min(dev_n - step, (s + 2) * step)
        test_start = train_val_end + purge_gap
        test_end = min(dev_n, test_start + step)
        if test_start >= dev_n or test_end - test_start < 4:
            continue
        val_len = max(4, int(round(train_val_end * val_frac_of_train)))
        train_end = max(10, train_val_end - val_len - purge_gap)
        val_start = train_end + purge_gap
        if val_start >= train_val_end or train_end < 8:
            continue
        train_idx = np.arange(0, train_end)
        val_idx = np.arange(val_start, train_val_end)
        test_idx = np.arange(test_start, max(test_start, test_end - embargo) if s < n_splits - 1 else test_end)
        if len(test_idx) >= 3:
            splits.append((train_idx, val_idx, test_idx))

    if not splits:
        train_end = int(dev_n * 0.5)
        val_start = train_end + purge_gap
        val_end = int(dev_n * 0.75)
        test_start = val_end + purge_gap
        splits.append(
            (
                np.arange(0, train_end),
                np.arange(val_start, val_end),
                np.arange(test_start, dev_n),
            )
        )
    return iter(splits), holdout_idx
