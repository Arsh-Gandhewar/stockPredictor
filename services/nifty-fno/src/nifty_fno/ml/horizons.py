"""Nine independent prediction horizons and chronological purged walk-forward splitting."""

from dataclasses import dataclass
from typing import Iterator
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class HorizonSpec:
    name: str
    minutes: int
    bars_ahead: int
    purge_bars: int
    embargo_bars: int
    holding_label: str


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

HORIZON_CONFIGS: dict[str, HorizonSpec] = {
    "1m": HorizonSpec("1m", 1, 1, 2, 1, "1 minute"),
    "5m": HorizonSpec("5m", 5, 1, 2, 1, "5 minutes"),
    "15m": HorizonSpec("15m", 15, 3, 4, 2, "15 minutes"),
    "30m": HorizonSpec("30m", 30, 6, 7, 2, "30 minutes"),
    "60m": HorizonSpec("60m", 60, 12, 13, 3, "60 minutes"),
    "intraday": HorizonSpec("intraday", 375, 1, 2, 1, "Same trading session"),
    "1d": HorizonSpec("1d", 1440, 1, 2, 1, "1 trading day"),
    "3d": HorizonSpec("3d", 4320, 3, 4, 2, "3 trading days"),
    "7d": HorizonSpec("7d", 10080, 7, 8, 2, "7 trading days"),
}


def build_horizon_dataset(
    df: pd.DataFrame,
    *,
    horizon: str,
    flat_threshold_return: float = 0.0012,
    bars_ahead_override: int | None = None,
) -> pd.DataFrame:
    """
    Generate horizon-specific strictly forward labels (`y_dir` in {-1, 0, 1}, `y_ret`, `y_range`).
    Last `bars_ahead` rows are dropped because future targets are undefined.
    """
    if horizon not in HORIZON_CONFIGS:
        raise ValueError(f"Unsupported horizon '{horizon}'. Expected one of {HORIZONS}")
    spec = HORIZON_CONFIGS[horizon]
    k = bars_ahead_override if bars_ahead_override is not None else spec.bars_ahead

    work = df.sort_values("event_time").reset_index(drop=True).copy()
    fut_close = work["close"].astype(float).shift(-k)
    curr_close = work["close"].astype(float)
    fwd_ret = (fut_close / curr_close) - 1.0

    # Forward high-low trading range over next k bars
    fwd_high = work["high"].astype(float).rolling(k).max().shift(-k)
    fwd_low = work["low"].astype(float).rolling(k).min().shift(-k)
    fwd_range = (fwd_high - fwd_low) / curr_close.replace(0.0, np.nan)

    work["target_horizon"] = horizon
    work["target_return"] = fwd_ret
    work["target_range_pct"] = fwd_range
    work["target_direction"] = np.where(
        fwd_ret > flat_threshold_return,
        1,
        np.where(fwd_ret < -flat_threshold_return, -1, 0),
    )
    return work.dropna(subset=["target_return", "target_range_pct"]).reset_index(drop=True)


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
        # Clean deterministic single chronological split when dev_n is compact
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
