"""Pre-registered chronological evaluation harness, bootstrap skill tests, and model metadata."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Literal, Optional
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
import yaml


SkillVerdict = Literal["VERIFIED_SKILL", "NO_SKILL", "INCONCLUSIVE", "INSUFFICIENT_SAMPLES"]
PromotionStatus = Literal["PROMOTED", "REJECTED", "DEGRADED", "INSUFFICIENT_EVIDENCE"]
TrainingStatus = Literal["FITTED", "UNFITTED", "HEURISTIC_FALLBACK"]

DEFAULT_PROTOCOL_VERSION = "1.2.1"
DEFAULT_PROTOCOL_PATH = Path(__file__).resolve().parents[3] / "config" / "eval_protocol.yaml"
DEFAULT_CONFIG_DIR = Path(__file__).resolve().parents[3] / "config"


class TemporalLeakageError(ValueError):
    """Raised when chronological ordering or purge/embargo separation is violated."""


@dataclass(frozen=True)
class EvalProtocol:
    protocol_version: str = DEFAULT_PROTOCOL_VERSION
    min_folds: int = 5
    val_frac_of_dev_fold: float = 0.25
    holdout_frac: float = 0.15
    min_purge_offset: int = 1
    min_embargo_bars: int = 1
    nested_selection: bool = True
    min_pooled_oos_samples: int = 500
    min_effective_oos_samples: int = 300
    alpha_family: float = 0.05
    use_candidate_registry: bool = True
    default_horizons_evaluated: int = 3
    bootstrap_iterations: int = 1000
    bootstrap_min_tail_hits: int = 20
    bootstrap_max_iterations: int = 100000
    bootstrap_seed: int = 42
    min_block_length: int = 5
    block_len_multipliers: tuple[int, ...] = (1, 2, 4)
    block_len_cap_frac: float = 0.10
    use_acf_block_length: bool = True
    use_session_median_block_length: bool = True
    require_majority_positive_folds: bool = True
    actionable_bss: Optional[float] = 0.02
    mde_power_z: float = 0.841621
    verdict_ci_rule: str = "all_blocks_below_actionable"
    overlapping_diagnostics_enabled: bool = True
    overlapping_non_overlap_offset: int = 0
    n_bins: int = 8
    max_ece_per_class: float = 0.12
    brier_degradation_vs_climatology_limit: float = 0.0
    legacy_brier_mean_limit: float = 0.30
    legacy_ece_limit: float = 0.15
    leakage_warning_accuracy: float = 0.60
    canary_corr_threshold: float = 0.65
    canary_single_feature_bss_threshold: float = 0.35
    train_abs_return_quantile: float = 0.34
    min_floor_return: float = 0.0001


def load_eval_protocol(path: Optional[Path] = None, *, version: Optional[str] = None) -> EvalProtocol:
    if path is not None:
        target = path
    elif version is not None:
        ver_str = version.lstrip("v")
        target = DEFAULT_CONFIG_DIR / f"eval_protocol_v{ver_str}.yaml"
        if not target.exists():
            raise FileNotFoundError(f"Evaluation protocol v{ver_str} not found at {target}")
    else:
        v121 = DEFAULT_CONFIG_DIR / "eval_protocol_v1.2.1.yaml"
        v12 = DEFAULT_CONFIG_DIR / "eval_protocol_v1.2.0.yaml"
        v11 = DEFAULT_CONFIG_DIR / "eval_protocol_v1.1.0.yaml"
        target = v121 if v121.exists() else (v12 if v12.exists() else (DEFAULT_PROTOCOL_PATH if DEFAULT_PROTOCOL_PATH.exists() else v11))
    if not target.exists():
        return EvalProtocol(protocol_version="1.0.0")
    raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    wf = raw.get("walk_forward", {})
    sig = raw.get("significance", {})
    ov = raw.get("overlapping_diagnostics", {})
    cal = raw.get("calibration", {})
    db = raw.get("deadband", {})
    mults_raw = sig.get("block_len_multipliers", [1])
    mults = tuple(int(m) for m in mults_raw) if mults_raw else (1,)
    act_raw = sig.get("actionable_bss", None)
    return EvalProtocol(
        protocol_version=str(raw.get("protocol_version", "1.0.0")),
        min_folds=int(wf.get("min_folds", 5)),
        val_frac_of_dev_fold=float(wf.get("val_frac_of_dev_fold", 0.25)),
        holdout_frac=float(wf.get("holdout_frac", 0.15)),
        min_purge_offset=int(wf.get("min_purge_offset", 1)),
        min_embargo_bars=int(wf.get("min_embargo_bars", 1)),
        nested_selection=bool(wf.get("nested_selection", False)),
        min_pooled_oos_samples=int(sig.get("min_pooled_oos_samples", 500)),
        min_effective_oos_samples=int(sig.get("min_effective_oos_samples", 1)),
        alpha_family=float(sig.get("alpha_family", 0.05)),
        use_candidate_registry=bool(sig.get("use_candidate_registry", False)),
        default_horizons_evaluated=int(sig.get("default_horizons_evaluated", 3)),
        bootstrap_iterations=int(sig.get("bootstrap_iterations", 1000)),
        bootstrap_min_tail_hits=int(sig.get("bootstrap_min_tail_hits", 0)),
        bootstrap_max_iterations=int(sig.get("bootstrap_max_iterations", 100000)),
        bootstrap_seed=int(sig.get("bootstrap_seed", 42)),
        min_block_length=int(sig.get("min_block_length", 5)),
        block_len_multipliers=mults,
        block_len_cap_frac=float(sig.get("block_len_cap_frac", 0.10)),
        use_acf_block_length=bool(sig.get("use_acf_block_length", False)),
        use_session_median_block_length=bool(sig.get("use_session_median_block_length", False)),
        require_majority_positive_folds=bool(sig.get("require_majority_positive_folds", True)),
        actionable_bss=float(act_raw) if act_raw is not None else None,
        mde_power_z=float(sig.get("mde_power_z", 0.841621)),
        verdict_ci_rule=str(sig.get("verdict_ci_rule", "all_blocks_below_actionable")),
        overlapping_diagnostics_enabled=bool(ov.get("enabled", False)),
        overlapping_non_overlap_offset=int(ov.get("non_overlapping_offset", 0)),
        n_bins=int(cal.get("n_bins", 8)),
        max_ece_per_class=float(cal.get("max_ece_per_class", 0.12)),
        brier_degradation_vs_climatology_limit=float(cal.get("brier_degradation_vs_climatology_limit", 0.0)),
        legacy_brier_mean_limit=float(cal.get("legacy_brier_mean_limit", 0.30)),
        legacy_ece_limit=float(cal.get("legacy_ece_limit", 0.15)),
        leakage_warning_accuracy=float(cal.get("leakage_warning_accuracy", 0.60)),
        canary_corr_threshold=float(cal.get("canary_corr_threshold", 0.65)),
        canary_single_feature_bss_threshold=float(cal.get("canary_single_feature_bss_threshold", 0.35)),
        train_abs_return_quantile=float(db.get("train_abs_return_quantile", 0.34)),
        min_floor_return=float(db.get("min_floor_return", 0.0001)),
    )


def compute_required_bootstrap_draws(alpha_bonferroni: float, protocol: EvalProtocol) -> int:
    """Protocol v1.2.0: n_boot = min(cap, max(bootstrap_iterations, ceil(min_tail_hits / alpha_bonf)))."""
    base = max(1, int(protocol.bootstrap_iterations))
    if protocol.bootstrap_min_tail_hits <= 0:
        return base
    eff_alpha = max(float(alpha_bonferroni), 1e-12)
    tail_req = int(math.ceil(float(protocol.bootstrap_min_tail_hits) / eff_alpha))
    cap = max(base, int(protocol.bootstrap_max_iterations))
    return int(min(cap, max(base, tail_req)))


@dataclass(frozen=True)
class ModelMetadata:
    model_name: str
    training_status: TrainingStatus
    dataset_identity: Optional[str] = None
    sample_count: int = 0
    training_period: Optional[str] = None
    feature_schema_version: Optional[str] = None
    model_version: Optional[str] = None
    validation_results: dict[str, Any] = field(default_factory=dict)
    calibration_status: str = "UNVERIFIED"
    artifact_checksum: Optional[str] = None
    using_fallback: bool = True
    notes: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_artifact_checksum(payload: Any) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def encode_direction_to_idx(y_dir: np.ndarray) -> np.ndarray:
    """Map {-1, 0, 1} direction labels to canonical column indices {0=DOWN, 1=SIDEWAYS, 2=UP}."""
    arr = np.asarray(y_dir, dtype=int)
    return np.where(arr > 0, 2, np.where(arr < 0, 0, 1)).astype(int)


def normalize_probs(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.asarray(probs, dtype=float)
    p = np.where(np.isfinite(p), p, 1.0 / 3.0)
    p = np.clip(p, eps, 1.0 - eps)
    return p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)


def climatology_probs(y_train_dir: np.ndarray, n_out: int, smoothing: float = 1e-6) -> np.ndarray:
    """Empirical train-fold class frequency probabilities ordered [DOWN, SIDEWAYS, UP]."""
    if len(y_train_dir) == 0:
        return np.full((n_out, 3), 1.0 / 3.0, dtype=float)
    y_idx = encode_direction_to_idx(y_train_dir)
    counts = np.bincount(y_idx, minlength=3).astype(float) + smoothing
    freqs = counts / counts.sum()
    return np.tile(freqs.reshape(1, 3), (n_out, 1))


def multiclass_brier_vector(y_true_dir: np.ndarray, probs_down_side_up: np.ndarray) -> np.ndarray:
    """Per-observation multiclass Brier loss (sum across classes, range [0, 2])."""
    y_idx = encode_direction_to_idx(y_true_dir)
    probs = normalize_probs(probs_down_side_up)
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(y_idx)), y_idx] = 1.0
    return np.sum((probs - one_hot) ** 2, axis=1)


def multiclass_brier_sum(y_true_dir: np.ndarray, probs_down_side_up: np.ndarray) -> float:
    if len(y_true_dir) == 0:
        return float("nan")
    return float(np.mean(multiclass_brier_vector(y_true_dir, probs_down_side_up)))


def per_class_ece(
    y_true_dir: np.ndarray,
    probs_down_side_up: np.ndarray,
    *,
    n_bins: int = 8,
) -> dict[str, float]:
    """Expected calibration error per class (one-vs-rest) for DOWN, SIDEWAYS, UP."""
    n = len(y_true_dir)
    if n == 0:
        return {"DOWN": 1.0, "SIDEWAYS": 1.0, "UP": 1.0}
    y_idx = encode_direction_to_idx(y_true_dir)
    probs = normalize_probs(probs_down_side_up)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out: dict[str, float] = {}
    for cls_i, name in enumerate(("DOWN", "SIDEWAYS", "UP")):
        p_c = probs[:, cls_i]
        y_c = (y_idx == cls_i).astype(float)
        ece_c = 0.0
        for b in range(n_bins):
            mask = (p_c >= edges[b]) & (p_c < edges[b + 1] if b < n_bins - 1 else p_c <= edges[b + 1])
            if np.any(mask):
                ece_c += (float(np.sum(mask)) / n) * abs(float(np.mean(y_c[mask])) - float(np.mean(p_c[mask])))
        out[name] = round(float(ece_c), 6)
    return out


def wilson_ci(successes: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for binomial proportion."""
    if n <= 0:
        return 0.0, 1.0
    from scipy.stats import norm

    z = float(norm.ppf(1.0 - alpha / 2.0))
    p = successes / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return round(max(0.0, center - margin), 6), round(min(1.0, center + margin), 6)


def non_flat_binary_metrics(
    y_true_dir: np.ndarray,
    probs_down_side_up: np.ndarray,
    *,
    clim_probs_down_side_up: Optional[np.ndarray] = None,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Separate UP-vs-DOWN accuracy (with Wilson CI) and Brier strictly on non-flat rows."""
    y_arr = np.asarray(y_true_dir, dtype=int)
    mask = y_arr != 0
    n_nf = int(np.sum(mask))
    if n_nf == 0:
        return {
            "n_non_flat": 0,
            "accuracy": None,
            "accuracy_ci_low": None,
            "accuracy_ci_high": None,
            "brier_up_vs_down": None,
            "climatology_brier_up_vs_down": None,
            "bss_up_vs_down": None,
        }
    p_nf = normalize_probs(probs_down_side_up[mask])
    y_up = (y_arr[mask] > 0).astype(float)
    p_up_cond = p_nf[:, 2] / np.maximum(p_nf[:, 0] + p_nf[:, 2], 1e-12)
    pred_up = (p_up_cond >= 0.5).astype(float)
    hits = int(np.sum(pred_up == y_up))
    lo, hi = wilson_ci(hits, n_nf, alpha=alpha)
    brier_bin = float(np.mean((p_up_cond - y_up) ** 2))

    clim_brier = None
    bss_bin = None
    if clim_probs_down_side_up is not None:
        c_nf = normalize_probs(clim_probs_down_side_up[mask])
        c_up_cond = c_nf[:, 2] / np.maximum(c_nf[:, 0] + c_nf[:, 2], 1e-12)
        clim_brier = float(np.mean((c_up_cond - y_up) ** 2))
        bss_bin = round(float(1.0 - brier_bin / max(clim_brier, 1e-12)), 6)
        clim_brier = round(clim_brier, 6)

    return {
        "n_non_flat": n_nf,
        "accuracy": round(hits / n_nf, 6),
        "accuracy_ci_low": lo,
        "accuracy_ci_high": hi,
        "brier_up_vs_down": round(brier_bin, 6),
        "climatology_brier_up_vs_down": clim_brier,
        "bss_up_vs_down": bss_bin,
    }


def first_acf_cutoff_lag(series: np.ndarray, *, max_lag: Optional[int] = None) -> int:
    """Return first lag >= 1 where |ACF(lag)| < 2 / sqrt(n) for paired loss differences."""
    arr = np.asarray(series, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 10:
        return 1
    centered = arr - float(np.mean(arr))
    denom = float(np.dot(centered, centered))
    if denom <= 1e-18:
        return 1
    limit_lag = max(1, min(int(max_lag if max_lag is not None else max(1, n // 10)), n - 2))
    band = 2.0 / math.sqrt(n)
    for lag in range(1, limit_lag + 1):
        acf = abs(float(np.dot(centered[:-lag], centered[lag:])) / denom)
        if acf < band:
            return lag
    return limit_lag


def compute_adaptive_block_length(
    loss_diff: np.ndarray,
    *,
    bars_ahead: int,
    median_bars_per_session: int = 1,
    min_block_length: int = 5,
    cap_frac: float = 0.10,
    use_acf: bool = True,
    use_session_median: bool = True,
) -> int:
    """
    Protocol v1.1.0 block length:
    b = max(5, bars_ahead, median_bars_per_session, first_acf_cutoff_lag), capped at n / 10 (floor 5).
    """
    n = len(loss_diff)
    if n <= 0:
        return 1
    floor = max(1, min(n, int(min_block_length)))
    cap = max(floor, int(math.floor(n * cap_frac)))
    acf_lag = first_acf_cutoff_lag(loss_diff, max_lag=cap) if use_acf else 1
    sess_med = int(median_bars_per_session) if use_session_median else 1
    raw = max(floor, int(bars_ahead), sess_med, acf_lag)
    return int(max(floor, min(cap, raw)))


def moving_block_bootstrap_bss(
    brier_model_vec: np.ndarray,
    brier_clim_vec: np.ndarray,
    *,
    bars_ahead: int,
    block_len: Optional[int] = None,
    alpha: float = 0.05,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired circular moving-block bootstrap CI for Brier Skill Score vs climatology."""
    lm = np.asarray(brier_model_vec, dtype=float)
    lc = np.asarray(brier_clim_vec, dtype=float)
    n = len(lm)
    if n == 0 or len(lc) != n:
        return {
            "bss": 0.0,
            "bss_ci_low": -1.0,
            "bss_ci_high": 1.0,
            "alpha": alpha,
            "block_len": 1,
            "n_oos": n,
            "n_eff": 0,
            "brier_model_sum": None,
            "brier_clim_sum": None,
        }

    mean_m = float(np.mean(lm))
    mean_c = float(np.mean(lc))
    bss_point = float(1.0 - mean_m / max(mean_c, 1e-12))
    eff_block = max(1, min(n, int(block_len if block_len is not None else max(bars_ahead, 5))))
    n_eff = max(1, int(round(n / max(bars_ahead, 1))))

    if n < 4 or mean_c <= 1e-12:
        return {
            "bss": round(bss_point, 6),
            "bss_ci_low": round(bss_point, 6),
            "bss_ci_high": round(bss_point, 6),
            "alpha": round(alpha, 6),
            "block_len": eff_block,
            "n_oos": n,
            "n_eff": n_eff,
            "brier_model_sum": round(mean_m, 6),
            "brier_clim_sum": round(mean_c, 6),
        }

    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(n / eff_block))
    # Precompute circular block sums once -> O(n_boot * n_blocks) vectorized bootstrap!
    lm_ext = np.concatenate([lm, lm[: max(0, eff_block - 1)]])
    lc_ext = np.concatenate([lc, lc[: max(0, eff_block - 1)]])
    cs_m = np.concatenate([[0.0], np.cumsum(lm_ext)])
    cs_c = np.concatenate([[0.0], np.cumsum(lc_ext)])
    block_sum_m = cs_m[eff_block : eff_block + n] - cs_m[:n]
    block_sum_c = cs_c[eff_block : eff_block + n] - cs_c[:n]
    full_blocks = n // eff_block
    rem = n - full_blocks * eff_block
    if rem > 0:
        rem_sum_m = cs_m[rem : rem + n] - cs_m[:n]
        rem_sum_c = cs_c[rem : rem + n] - cs_c[:n]

    boot_bss = np.empty(n_boot, dtype=float)
    chunk_size = 2000
    for start_i in range(0, n_boot, chunk_size):
        end_i = min(n_boot, start_i + chunk_size)
        cur = end_i - start_i
        starts = rng.integers(0, n, size=(cur, n_blocks))
        if rem > 0:
            bm = block_sum_m[starts[:, :full_blocks]].sum(axis=1) + rem_sum_m[starts[:, full_blocks]]
            bc = block_sum_c[starts[:, :full_blocks]].sum(axis=1) + rem_sum_c[starts[:, full_blocks]]
        else:
            bm = block_sum_m[starts].sum(axis=1)
            bc = block_sum_c[starts].sum(axis=1)
        boot_bss[start_i:end_i] = 1.0 - (bm / n) / np.maximum(bc / n, 1e-12)

    ci_low = float(np.quantile(boot_bss, alpha / 2.0))
    ci_high = float(np.quantile(boot_bss, 1.0 - alpha / 2.0))
    boot_se = float(np.std(boot_bss, ddof=1)) if n_boot > 1 else 0.0
    return {
        "bss": round(bss_point, 6),
        "bss_ci_low": round(ci_low, 6),
        "bss_ci_high": round(ci_high, 6),
        "boot_se": round(boot_se, 6),
        "n_boot_used": int(n_boot),
        "alpha": round(alpha, 6),
        "block_len": eff_block,
        "n_oos": n,
        "n_eff": n_eff,
        "brier_model_sum": round(mean_m, 6),
        "brier_clim_sum": round(mean_c, 6),
    }


def newey_west_hac_bss_test(
    brier_model_vec: np.ndarray,
    brier_clim_vec: np.ndarray,
    *,
    bars_ahead: int,
    alpha: float,
) -> dict[str, Any]:
    """Diagnostic-only Newey-West (Bartlett kernel) HAC test on paired loss difference (lc - lm)."""
    from scipy.stats import norm

    lm = np.asarray(brier_model_vec, dtype=float)
    lc = np.asarray(brier_clim_vec, dtype=float)
    n = len(lm)
    if n < 10 or len(lc) != n:
        return {"available": False, "reason": "insufficient_rows"}
    diff = lc - lm  # positive -> model beats climatology
    d_mean = float(np.mean(diff))
    d_c = diff - d_mean
    max_auto = int(math.floor(4.0 * ((n / 100.0) ** (2.0 / 9.0))))
    lag = max(max(0, int(bars_ahead) - 1), max_auto)
    lag = min(lag, max(1, n - 2))
    gamma0 = float(np.dot(d_c, d_c) / n)
    var_lr = gamma0
    for l_idx in range(1, lag + 1):
        w = 1.0 - (l_idx / (lag + 1.0))
        cov_l = float(np.dot(d_c[l_idx:], d_c[:-l_idx]) / n)
        var_lr += 2.0 * w * cov_l
    hac_se = math.sqrt(max(var_lr, 1e-18) / n)
    mean_c = max(float(np.mean(lc)), 1e-12)
    z_stat = d_mean / max(hac_se, 1e-12)
    p_one = float(1.0 - norm.cdf(z_stat))
    z_crit = float(norm.ppf(1.0 - max(alpha, 1e-12) / 2.0))
    bss_pt = d_mean / mean_c
    bss_se = hac_se / mean_c
    return {
        "available": True,
        "lag_used": int(lag),
        "kernel": "bartlett",
        "mean_loss_diff": round(d_mean, 6),
        "hac_se": round(hac_se, 6),
        "z_stat": round(z_stat, 4),
        "p_value_one_sided": round(p_one, 8),
        "bss": round(bss_pt, 6),
        "bss_hac_ci_low": round(bss_pt - z_crit * bss_se, 6),
        "bss_hac_ci_high": round(bss_pt + z_crit * bss_se, 6),
        "significant_bonf": bool((bss_pt - z_crit * bss_se) > 0.0),
    }


def non_overlapping_subsample_bss_test(
    brier_model_vec: np.ndarray,
    brier_clim_vec: np.ndarray,
    *,
    bars_ahead: int,
    alpha: float,
    n_boot: int,
    seed: int,
    offset: int = 0,
) -> dict[str, Any]:
    """Diagnostic-only non-overlapping (every k-th observation, fixed offset=0) BSS bootstrap test."""
    k = max(1, int(bars_ahead))
    lm = np.asarray(brier_model_vec, dtype=float)[offset::k]
    lc = np.asarray(brier_clim_vec, dtype=float)[offset::k]
    bs = moving_block_bootstrap_bss(
        lm,
        lc,
        bars_ahead=1,
        block_len=min(5, max(1, len(lm))),
        alpha=alpha,
        n_boot=min(n_boot, 10000),
        seed=seed,
    )
    return {
        "offset": int(offset),
        "step_k": k,
        "n_non_overlap": int(len(lm)),
        "bss": bs["bss"],
        "bss_ci_low": bs["bss_ci_low"],
        "bss_ci_high": bs["bss_ci_high"],
        "significant_bonf": bool(float(bs["bss_ci_low"]) > 0.0),
    }


@dataclass(frozen=True)
class WalkForwardFold:
    fold_index: int
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray


def verify_temporal_order(
    train_times: pd.Series | np.ndarray,
    val_times: pd.Series | np.ndarray,
    test_times: Optional[pd.Series | np.ndarray] = None,
) -> None:
    """Enforce strictly chronological order across base train, meta/cal val, and test partitions."""
    t_tr = pd.to_datetime(train_times)
    t_va = pd.to_datetime(val_times)
    if len(t_tr) > 0 and len(t_va) > 0 and t_tr.max() >= t_va.min():
        raise TemporalLeakageError(f"Temporal overlap: max(train_time)={t_tr.max()} >= min(val_time)={t_va.min()}")
    if test_times is not None:
        t_te = pd.to_datetime(test_times)
        if len(t_va) > 0 and len(t_te) > 0 and t_va.max() >= t_te.min():
            raise TemporalLeakageError(f"Temporal overlap: max(val_time)={t_va.max()} >= min(test_time)={t_te.min()}")


def expanding_walk_forward_folds(
    n_rows: int,
    *,
    bars_ahead: int,
    n_folds: int = 5,
    purge_gap: Optional[int] = None,
    embargo: int = 1,
    val_frac_of_dev_fold: float = 0.25,
    holdout_frac: float = 0.15,
    min_train_rows: int = 16,
    min_val_rows: int = 8,
    min_test_rows: int = 6,
) -> tuple[list[WalkForwardFold], np.ndarray]:
    """
    Build strictly expanding-window chronological walk-forward folds with
    `purge_gap >= bars_ahead + 1`, `embargo >= 1`, and quarantined final holdout.
    """
    eff_purge = max(bars_ahead + 1, int(purge_gap or (bars_ahead + 1)))
    eff_embargo = max(1, int(embargo))
    if n_rows < 40:
        raise ValueError(f"Need at least 40 chronological rows for walk-forward evaluation, got {n_rows}")

    holdout_n = max(6, int(round(n_rows * holdout_frac))) if holdout_frac > 0 else 0
    dev_n = n_rows - holdout_n
    holdout_idx = np.arange(dev_n, n_rows)

    # Reserve initial window for fold 0 train+val, then divide remaining dev space into n_folds test blocks
    min_init_tv = min_train_rows + eff_purge + min_val_rows + eff_purge
    avail_for_tests = dev_n - min_init_tv
    if avail_for_tests < min_test_rows:
        # Compact test fixture: emit a single strictly purged fold (will fail min_oos>=500 naturally)
        train_end = max(min_train_rows, int(dev_n * 0.50))
        val_start = train_end + eff_purge
        val_end = max(val_start + 4, int(dev_n * 0.75))
        test_start = val_end + eff_purge
        if test_start >= dev_n:
            raise ValueError(
                f"Insufficient rows ({n_rows}) for purge_gap={eff_purge} and chronological train/val/test split"
            )
        return (
            [WalkForwardFold(0, np.arange(0, train_end), np.arange(val_start, val_end), np.arange(test_start, dev_n))],
            holdout_idx,
        )

    eff_folds = max(1, min(n_folds, avail_for_tests // max(min_test_rows, 1)))
    test_size = max(min_test_rows, avail_for_tests // eff_folds)

    folds: list[WalkForwardFold] = []
    for f in range(eff_folds):
        test_start = dev_n - (eff_folds - f) * test_size
        test_end = dev_n if f == eff_folds - 1 else (test_start + test_size - eff_embargo)
        train_val_end = test_start - eff_purge
        if train_val_end < min_train_rows + eff_purge + min_val_rows or test_end - test_start < 4:
            continue
        val_len = max(min_val_rows, int(round(train_val_end * val_frac_of_dev_fold)))
        train_end = train_val_end - eff_purge - val_len
        if train_end < min_train_rows:
            val_len = max(4, train_val_end - eff_purge - min_train_rows)
            train_end = train_val_end - eff_purge - val_len
        val_start = train_end + eff_purge
        if train_end < 8 or val_start >= train_val_end or test_start <= train_val_end:
            continue
        folds.append(
            WalkForwardFold(
                fold_index=len(folds),
                train_idx=np.arange(0, train_end),
                val_idx=np.arange(val_start, train_val_end),
                test_idx=np.arange(test_start, test_end),
            )
        )

    if not folds:
        raise ValueError(f"Could not build any valid walk-forward fold for n={n_rows}, purge={eff_purge}")
    return folds, holdout_idx


def evaluate_skill_verdict(
    *,
    n_oos: int,
    bss_ci_low: float,
    fold_bss_values: list[float],
    protocol: EvalProtocol,
    n_eff: Optional[int] = None,
    all_block_ci_lows: Optional[list[float]] = None,
    all_block_ci_highs: Optional[list[float]] = None,
    bss_ci_high: Optional[float] = None,
) -> SkillVerdict:
    """Apply pre-registered statistical skill verdict rules (v1.0.0, v1.1.0, and v1.2.0)."""
    if n_oos < protocol.min_pooled_oos_samples:
        return "INSUFFICIENT_SAMPLES"
    if n_eff is not None and n_eff < protocol.min_effective_oos_samples:
        return "INSUFFICIENT_SAMPLES"
    pos_folds = sum(1 for v in fold_bss_values if v > 0.0)
    majority_ok = (pos_folds > len(fold_bss_values) / 2.0) if (protocol.require_majority_positive_folds and fold_bss_values) else True
    multi_ok = all(ci > 0.0 for ci in all_block_ci_lows) if all_block_ci_lows is not None else (bss_ci_low > 0.0)
    if bss_ci_low > 0.0 and multi_ok and majority_ok:
        return "VERIFIED_SKILL"
    if protocol.actionable_bss is not None:
        if protocol.verdict_ci_rule == "primary_block_only" and bss_ci_high is not None:
            below_actionable = float(bss_ci_high) < float(protocol.actionable_bss)
        elif all_block_ci_highs is not None and len(all_block_ci_highs) > 0:
            below_actionable = max(float(h) for h in all_block_ci_highs) < float(protocol.actionable_bss)
        elif bss_ci_high is not None:
            below_actionable = float(bss_ci_high) < float(protocol.actionable_bss)
        else:
            below_actionable = False
        return "NO_SKILL" if below_actionable else "INCONCLUSIVE"
    return "NO_SKILL"


def check_feature_leakage_canary(
    X: np.ndarray,
    y_ret: np.ndarray,
    feature_names: list[str],
    *,
    corr_threshold: float = 0.65,
    single_feature_bss_threshold: float = 0.35,
) -> dict[str, Any]:
    """Detect suspiciously predictive future-leaking features via abs-correlation & univariate linear R2."""
    flagged: list[dict[str, Any]] = []
    y = np.asarray(y_ret, dtype=float)
    valid_y = np.isfinite(y)
    if np.sum(valid_y) < 30 or float(np.std(y[valid_y])) < 1e-12:
        return {"leakage_detected": False, "flagged_features": []}

    yv = y[valid_y]
    for j in range(X.shape[1]):
        col = np.asarray(X[:, j], dtype=float)[valid_y]
        ok = np.isfinite(col)
        if np.sum(ok) < 30 or float(np.std(col[ok])) < 1e-12:
            continue
        corr = abs(float(np.corrcoef(col[ok], yv[ok])[0, 1]))
        r2_proxy = corr * corr
        if corr >= corr_threshold or r2_proxy >= single_feature_bss_threshold:
            name = feature_names[j] if j < len(feature_names) else f"f{j}"
            flagged.append({"feature": name, "abs_corr": round(corr, 4), "r2_proxy": round(r2_proxy, 4)})
    return {"leakage_detected": len(flagged) > 0, "flagged_features": flagged}


def evaluate_oos_predictions(
    *,
    y_true_dir: np.ndarray,
    probs_model: np.ndarray,
    probs_climatology: np.ndarray,
    bars_ahead: int,
    fold_bss_values: list[float],
    protocol: EvalProtocol,
    n_horizons_evaluated: Optional[int] = None,
    n_candidates_tried: Optional[int] = None,
    median_bars_per_session: int = 1,
    n_boot_override: Optional[int] = None,
) -> dict[str, Any]:
    """Compute complete pre-registered OOS evaluation summary for a single horizon (v1.0.0 & v1.1.0)."""
    if protocol.use_candidate_registry:
        if n_candidates_tried is None or int(n_candidates_tried) < 1:
            raise ValueError(
                f"n_candidates_tried (>= 1) is required under protocol v{protocol.protocol_version}; "
                "load cumulative lineage count from docs/candidate_registry.json."
            )
        denom_count = int(n_candidates_tried)
    else:
        denom_count = max(1, int(n_candidates_tried or n_horizons_evaluated or protocol.default_horizons_evaluated))

    alpha_bonf = protocol.alpha_family / denom_count
    lm = multiclass_brier_vector(y_true_dir, probs_model)
    lc = multiclass_brier_vector(y_true_dir, probs_climatology)
    n_boot = (
        int(n_boot_override)
        if n_boot_override is not None
        else compute_required_bootstrap_draws(alpha_bonf, protocol)
    )

    if protocol.use_acf_block_length or protocol.use_session_median_block_length:
        base_block = compute_adaptive_block_length(
            lm - lc,
            bars_ahead=bars_ahead,
            median_bars_per_session=median_bars_per_session,
            min_block_length=protocol.min_block_length,
            cap_frac=protocol.block_len_cap_frac,
            use_acf=protocol.use_acf_block_length,
            use_session_median=protocol.use_session_median_block_length,
        )
    else:
        base_block = max(bars_ahead, protocol.min_block_length)

    block_len_cis: dict[str, dict[str, Any]] = {}
    all_ci_lows: list[float] = []
    all_ci_highs: list[float] = []
    all_mdes: list[float] = []
    bs_primary: Optional[dict[str, Any]] = None
    n_obs = len(lm)
    for mult in protocol.block_len_multipliers:
        eff_b = max(1, min(n_obs, int(base_block * mult))) if n_obs > 0 else 1
        res_b = moving_block_bootstrap_bss(
            lm,
            lc,
            bars_ahead=bars_ahead,
            block_len=eff_b,
            alpha=alpha_bonf,
            n_boot=n_boot,
            seed=protocol.bootstrap_seed,
        )
        half_w = 0.5 * (float(res_b["bss_ci_high"]) - float(res_b["bss_ci_low"]))
        b_se = float(res_b.get("boot_se", 0.0))
        mde_m = round(half_w + float(protocol.mde_power_z) * b_se, 6)
        block_len_cis[f"{mult}x"] = {
            "block_len": res_b["block_len"],
            "bss_ci_low": res_b["bss_ci_low"],
            "bss_ci_high": res_b["bss_ci_high"],
            "boot_se": round(b_se, 6),
            "mde_bss_80pct": mde_m,
        }
        all_ci_lows.append(float(res_b["bss_ci_low"]))
        all_ci_highs.append(float(res_b["bss_ci_high"]))
        all_mdes.append(mde_m)
        if bs_primary is None:
            bs_primary = res_b

    assert bs_primary is not None
    bs = bs_primary
    cls_ece = per_class_ece(y_true_dir, probs_model, n_bins=protocol.n_bins)
    max_cls_ece = max(cls_ece.values()) if cls_ece else 1.0
    nf = non_flat_binary_metrics(
        y_true_dir,
        probs_model,
        clim_probs_down_side_up=probs_climatology,
        alpha=alpha_bonf,
    )
    y_idx = encode_direction_to_idx(y_true_dir)
    probs_norm = normalize_probs(probs_model)
    ll = float(log_loss(y_idx, probs_norm, labels=[0, 1, 2])) if len(y_idx) > 0 else float("nan")
    acc = float(np.mean(np.argmax(probs_norm, axis=1) == y_idx)) if len(y_idx) > 0 else 0.0
    verdict = evaluate_skill_verdict(
        n_oos=len(y_true_dir),
        bss_ci_low=float(bs["bss_ci_low"]),
        bss_ci_high=float(bs["bss_ci_high"]),
        fold_bss_values=fold_bss_values,
        protocol=protocol,
        n_eff=int(bs["n_eff"]),
        all_block_ci_lows=all_ci_lows,
        all_block_ci_highs=all_ci_highs,
    )
    overlapping_diag: Optional[dict[str, Any]] = None
    if protocol.overlapping_diagnostics_enabled and bars_ahead > 1:
        overlapping_diag = {
            "role": "DIAGNOSTIC_ONLY",
            "hac_newey_west": newey_west_hac_bss_test(lm, lc, bars_ahead=bars_ahead, alpha=alpha_bonf),
            "non_overlapping": non_overlapping_subsample_bss_test(
                lm,
                lc,
                bars_ahead=bars_ahead,
                alpha=alpha_bonf,
                n_boot=n_boot,
                seed=protocol.bootstrap_seed,
                offset=protocol.overlapping_non_overlap_offset,
            ),
        }
    return {
        "protocol_version": protocol.protocol_version,
        "sample_count": int(len(y_true_dir)),
        "n_oos": int(len(y_true_dir)),
        "n_eff": int(bs["n_eff"]),
        "n_candidates_tried": denom_count,
        "n_boot_used": int(n_boot),
        "directional_accuracy": round(acc, 6),
        "multiclass_brier_sum": bs["brier_model_sum"],
        "climatology_brier_sum": bs["brier_clim_sum"],
        "brier_score": round(float(bs["brier_model_sum"]) / 3.0, 6) if bs["brier_model_sum"] is not None else None,
        "log_loss": round(ll, 6) if math.isfinite(ll) else None,
        "per_class_ece": cls_ece,
        "max_class_ece": round(max_cls_ece, 6),
        "bss": bs["bss"],
        "bss_ci_low": bs["bss_ci_low"],
        "bss_ci_high": bs["bss_ci_high"],
        "boot_se": bs.get("boot_se", 0.0),
        "mde_bss_80pct": all_mdes[0] if all_mdes else None,
        "mde_bss_80pct_max_block": max(all_mdes) if all_mdes else None,
        "mde_formula": f"half_width + {protocol.mde_power_z} * boot_se",
        "actionable_bss": protocol.actionable_bss,
        "block_len_cis": block_len_cis,
        "alpha_bonferroni": round(alpha_bonf, 6),
        "block_len": bs["block_len"],
        "folds_evaluated": len(fold_bss_values),
        "folds_positive_bss": sum(1 for v in fold_bss_values if v > 0.0),
        "fold_bss_values": [round(float(v), 6) for v in fold_bss_values],
        "overlapping_diagnostics": overlapping_diag,
        "non_flat": nf,
        "skill_verdict": verdict,
        "accuracy_warning_gt_60pct": bool(acc > protocol.leakage_warning_accuracy),
    }


def evaluate_promotion_decision(
    *,
    oos_summary: dict[str, Any],
    leakage_detected: bool,
    protocol: EvalProtocol,
) -> tuple[bool, PromotionStatus, str]:
    """Strictly determine deployment promotion based on statistical skill, calibration, and leakage."""
    if leakage_detected:
        return (
            False,
            "REJECTED",
            "REJECTED: temporal or future-feature leakage canary triggered",
        )
    verdict = oos_summary.get("skill_verdict", "NO_SKILL")
    max_ece = float(oos_summary.get("max_class_ece", 1.0))
    bss = float(oos_summary.get("bss", -1.0))
    ci_low = float(oos_summary.get("bss_ci_low", -1.0))
    n_oos = int(oos_summary.get("n_oos", 0))
    cal_ok = max_ece <= protocol.max_ece_per_class and bss > protocol.brier_degradation_vs_climatology_limit

    if verdict == "INSUFFICIENT_SAMPLES":
        return (
            False,
            "INSUFFICIENT_EVIDENCE",
            f"INSUFFICIENT_EVIDENCE: n_oos={n_oos} < {protocol.min_pooled_oos_samples} required by protocol v{protocol.protocol_version}",
        )
    if verdict == "INCONCLUSIVE":
        return (
            False,
            "INSUFFICIENT_EVIDENCE",
            f"INCONCLUSIVE: CI upper bound >= actionable_bss={protocol.actionable_bss} (underpowered, BSS={bss:+.4f}, n_oos={n_oos})",
        )
    if verdict == "VERIFIED_SKILL" and cal_ok:
        return (
            True,
            "PROMOTED",
            f"PROMOTED: VERIFIED_SKILL (BSS={bss:+.4f}, CI_low={ci_low:+.4f}, max_class_ece={max_ece:.4f}, n_oos={n_oos})",
        )
    if verdict == "VERIFIED_SKILL" and not cal_ok:
        return (
            False,
            "DEGRADED",
            f"DEGRADED: skill positive but per-class ECE={max_ece:.4f} exceeds {protocol.max_ece_per_class:.2f}",
        )
    if max_ece > protocol.max_ece_per_class or bss < -0.05:
        return (
            False,
            "DEGRADED",
            f"DEGRADED: NO_SKILL (BSS={bss:+.4f}, CI_low={ci_low:+.4f}, max_class_ece={max_ece:.4f})",
        )
    return (
        False,
        "REJECTED",
        f"REJECTED: NO_SKILL (BSS={bss:+.4f}, CI_low={ci_low:+.4f}, pos_folds={oos_summary.get('folds_positive_bss')}/{oos_summary.get('folds_evaluated')})",
    )
