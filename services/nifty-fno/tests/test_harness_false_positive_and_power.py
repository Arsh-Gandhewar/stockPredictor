"""Phase 7 (R10): Harness false-positive rate and statistical power validation under Protocol v1.1.0."""

from __future__ import annotations

import time
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from nifty_fno.ml.evaluation import (
    climatology_probs,
    compute_required_bootstrap_draws,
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


@pytest.mark.slow
def test_production_alpha_fpr_and_power_curve() -> None:
    """
    Phase 12(g) / S8: Production-scale validation at n_cand=54, n_boot=21,600 (ceil(20/alpha)),
    n=1000, k=1 under Protocol v1.2.0. Reports empirical FPR and power curve for true BSS in
    {0.01, 0.02, 0.03, 0.05}.
    """
    import json
    from pathlib import Path

    proto = load_eval_protocol(version="1.2.0")
    n_cand = 54
    alpha = proto.alpha_family / n_cand
    n_boot = compute_required_bootstrap_draws(alpha, proto)
    assert n_boot == 21600
    rng = np.random.default_rng(20261220)
    n = 1000
    n_trials = 60

    def _sim_given_target_bss(true_bss_target: float) -> tuple[str, float]:
        # Directly calibrate Gaussian latent signal to achieve target population BSS ~ true_bss_target
        y = rng.choice([-1, 0, 1], size=n)
        clim = np.tile(np.array([[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]]), (n, 1))
        if true_bss_target <= 0.0:
            # Pure noise logit perturbation calibrated to zero true skill
            logits = rng.normal(0.0, 0.08, size=(n, 3))
        else:
            # Construct calibrated forecast probabilities whose expected BSS equals true_bss_target
            # For balanced 3-class, p_correct = 1/3 + delta gives E[BSS] = 3 * delta^2 / (2/3) ... use exact numeric scaling
            # For balanced 3-class (E[Brier_clim] = 2/3), adding d to true class and -d/2 to others yields:
            # E[Brier_model] = (2/3 - d)^2 + 2*(1/3 - d/2)^2 = 2/3 - 2*d + 1.5*d^2 -> BSS = 3*d - 2.25*d^2.
            # Solve 2.25*d^2 - 3*d + true_bss = 0 -> d = (2/3) * (1 - sqrt(1 - true_bss)).
            d_exact = (2.0 / 3.0) * (1.0 - np.sqrt(max(0.0, 1.0 - true_bss_target)))
            p_true = np.full((n, 3), 1.0 / 3.0 - d_exact / 2.0)
            p_true[np.arange(n), y + 1] = 1.0 / 3.0 + d_exact
            # Add realistic finite-sample estimation noise
            noise = rng.normal(0.0, 0.04, size=(n, 3))
            probs = np.clip(p_true + noise, 1e-4, 1.0 - 1e-4)
            probs /= probs.sum(axis=1, keepdims=True)
            res = evaluate_oos_predictions(
                y_true_dir=y,
                probs_model=probs,
                probs_climatology=clim,
                bars_ahead=1,
                fold_bss_values=[float(1.0 - multiclass_brier_sum(y, probs) / max(multiclass_brier_sum(y, clim), 1e-12))] * 5,
                protocol=proto,
                n_candidates_tried=n_cand,
                n_boot_override=n_boot,
            )
            return str(res["skill_verdict"]), float(res["bss"])

        exp_l = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = exp_l / exp_l.sum(axis=1, keepdims=True)
        res = evaluate_oos_predictions(
            y_true_dir=y,
            probs_model=probs,
            probs_climatology=clim,
            bars_ahead=1,
            fold_bss_values=[float(1.0 - multiclass_brier_sum(y, probs) / max(multiclass_brier_sum(y, clim), 1e-12))] * 5,
            protocol=proto,
            n_candidates_tried=n_cand,
            n_boot_override=n_boot,
        )
        return str(res["skill_verdict"]), float(res["bss"])

    summary: dict[str, object] = {
        "protocol_version": proto.protocol_version,
        "n_candidates_tried": n_cand,
        "alpha_bonferroni": round(alpha, 6),
        "n_boot": n_boot,
        "n_oos": n,
        "n_trials_per_point": n_trials,
        "curve": {},
    }
    for tgt in (0.0, 0.01, 0.02, 0.03, 0.05):
        counts = {"VERIFIED_SKILL": 0, "NO_SKILL": 0, "INCONCLUSIVE": 0, "INSUFFICIENT_SAMPLES": 0}
        bsss = []
        for _ in range(n_trials):
            v, b = _sim_given_target_bss(tgt)
            counts[v] = counts.get(v, 0) + 1
            bsss.append(b)
        summary["curve"][str(tgt)] = {
            "mean_empirical_bss": round(float(np.mean(bsss)), 5),
            "verified_rate": round(counts["VERIFIED_SKILL"] / n_trials, 4),
            "no_skill_rate": round(counts["NO_SKILL"] / n_trials, 4),
            "inconclusive_rate": round(counts["INCONCLUSIVE"] / n_trials, 4),
        }

    out_path = Path(__file__).resolve().parents[1] / "docs" / "phase12_production_power_curve.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    assert summary["curve"]["0.0"]["verified_rate"] <= 0.05
