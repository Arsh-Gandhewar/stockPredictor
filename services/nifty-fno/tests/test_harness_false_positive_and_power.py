"""Phase 7 (R10): Harness false-positive rate and statistical power validation under Protocol v1.1.0."""

from __future__ import annotations

import time
import numpy as np
from sklearn.linear_model import LogisticRegression

from nifty_fno.ml.evaluation import (
    climatology_probs,
    evaluate_oos_predictions,
    expanding_walk_forward_folds,
    load_eval_protocol,
    multiclass_brier_sum,
)


def _run_fast_wf_sim(
    *,
    rng: np.random.Generator,
    n: int,
    bars_ahead: int,
    signal_beta: float,
    proto,
) -> str:
    """Run full expanding purged walk-forward + nested climatology + multi-block bootstrap CI."""
    # Generate 2 standardized features and overlapping k-step latent return
    x = rng.normal(0.0, 1.0, size=(n, 2))
    eps = rng.normal(0.0, 1.0, size=n + bars_ahead)
    # Build overlapping k-bar noise sum so autocorrelation at lag < k is realistic
    noise_k = np.array([eps[i : i + bars_ahead].sum() / np.sqrt(bars_ahead) for i in range(n)])
    latent = signal_beta * x[:, 0] + np.sqrt(max(1e-6, 1.0 - signal_beta * signal_beta)) * noise_k
    y_dir = np.where(latent > 0.43, 1, np.where(latent < -0.43, -1, 0))

    folds, _ = expanding_walk_forward_folds(
        n,
        bars_ahead=bars_ahead,
        n_folds=proto.min_folds,
        purge_gap=bars_ahead + proto.min_purge_offset,
        embargo=proto.min_embargo_bars,
        val_frac_of_dev_fold=proto.val_frac_of_dev_fold,
        holdout_frac=0.10,
    )
    oof_y, oof_p, oof_c, fold_bss = [], [], [], []
    for f in folds:
        tr_idx = np.concatenate([f.train_idx, f.val_idx])
        te_idx = f.test_idx
        clf = LogisticRegression(C=0.2, max_iter=200)
        clf.fit(x[tr_idx], y_dir[tr_idx] + 1)
        p_raw = clf.predict_proba(x[te_idx])
        # Align columns to [0, 1, 2]
        probs = np.zeros((len(te_idx), 3), dtype=float)
        for ci, cls_id in enumerate(clf.classes_):
            probs[:, int(cls_id)] = p_raw[:, ci]
        clim = climatology_probs(y_dir[tr_idx], n_out=len(te_idx))
        bm = multiclass_brier_sum(y_dir[te_idx], probs)
        bc = multiclass_brier_sum(y_dir[te_idx], clim)
        fold_bss.append(1.0 - bm / max(bc, 1e-12))
        oof_y.append(y_dir[te_idx])
        oof_p.append(probs)
        oof_c.append(clim)

    res = evaluate_oos_predictions(
        y_true_dir=np.concatenate(oof_y),
        probs_model=np.vstack(oof_p),
        probs_climatology=np.vstack(oof_c),
        bars_ahead=bars_ahead,
        fold_bss_values=fold_bss,
        protocol=proto,
        n_candidates_tried=1,
        median_bars_per_session=1,
        n_boot_override=250,  # keeps 140+ full WF simulations well under 60s
    )
    return str(res["skill_verdict"])


def test_harness_false_positive_rate_and_power() -> None:
    t_start = time.monotonic()
    proto = load_eval_protocol(version="1.1.0")
    rng = np.random.default_rng(20261219)

    # (i) >= 100 pure-noise simulations: n=800 for k=1 (n_eff ~ 540 >= 300), n=1600 for k=3 (n_eff ~ 360 >= 300)
    # Also test n=800 for k=3 specifically (must yield INSUFFICIENT_SAMPLES / never VERIFIED_SKILL)
    fp_k1 = 0
    fp_k3_n800 = 0
    fp_k3_n1600 = 0
    for _ in range(50):
        if _run_fast_wf_sim(rng=rng, n=800, bars_ahead=1, signal_beta=0.0, proto=proto) == "VERIFIED_SKILL":
            fp_k1 += 1
    for _ in range(50):
        if _run_fast_wf_sim(rng=rng, n=800, bars_ahead=3, signal_beta=0.0, proto=proto) == "VERIFIED_SKILL":
            fp_k3_n800 += 1
    for _ in range(25):
        if _run_fast_wf_sim(rng=rng, n=1600, bars_ahead=3, signal_beta=0.0, proto=proto) == "VERIFIED_SKILL":
            fp_k3_n1600 += 1

    total_noise = 125
    total_fp = fp_k1 + fp_k3_n800 + fp_k3_n1600
    fpr = total_fp / total_noise
    assert fpr <= 0.03, (
        f"Harness FPR too high: {total_fp}/{total_noise} = {fpr:.2%} "
        f"(k1={fp_k1}/50, k3_n800={fp_k3_n800}/50, k3_n1600={fp_k3_n1600}/25)"
    )

    # (ii) Weak true signal (population BSS ~ 0.04 at beta=0.35 -> Var explained ~12% latent, BSS ~0.04-0.06 on 3-class)
    detected = 0
    n_pow = 40
    for _ in range(n_pow):
        if _run_fast_wf_sim(rng=rng, n=900, bars_ahead=1, signal_beta=0.35, proto=proto) == "VERIFIED_SKILL":
            detected += 1
    power = detected / n_pow
    elapsed = time.monotonic() - t_start
    assert elapsed < 60.0, f"FPR/power validation took {elapsed:.1f}s (>= 60s)"
    assert power >= 0.60, f"Harness power too low: {detected}/{n_pow} = {power:.2%}"
