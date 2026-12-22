"""Phase 12 tests: Protocol v1.2.0, bootstrap resolution, actionable_bss, MDE, HAC/non-overlap, manifests, prereg, report."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from nifty_fno.ml.evaluation import (
    EvalProtocol,
    evaluate_oos_predictions,
    load_eval_protocol,
    moving_block_bootstrap_bss,
)


SERVICE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SERVICE_ROOT.parents[1]


def test_eval_protocol_dataclass_matches_default_yaml() -> None:
    p_cls = EvalProtocol()
    p_yaml = load_eval_protocol()
    # Default advanced to v1.2.1 in Phase 17 (F1) while v1.0.0, v1.1.0, and v1.2.0 stay loadable
    assert p_yaml.protocol_version == "1.2.1"
    assert p_cls == p_yaml
    # Archived protocols remain cleanly loadable
    p10 = load_eval_protocol(version="1.0.0")
    p11 = load_eval_protocol(version="1.1.0")
    p12 = load_eval_protocol(version="1.2.0")
    assert p10.protocol_version == "1.0.0"
    assert p10.use_candidate_registry is False
    assert p11.protocol_version == "1.1.0"
    assert p11.bootstrap_min_tail_hits == 0
    assert p11.actionable_bss is None
    assert p12.protocol_version == "1.2.0"


def test_bootstrap_resolution_matches_100k_within_3pct_and_seed_stable() -> None:
    from nifty_fno.ml.evaluation import compute_required_bootstrap_draws

    p12 = load_eval_protocol(version="1.2.0")
    n_cand = 54
    alpha = p12.alpha_family / n_cand
    n_boot = compute_required_bootstrap_draws(alpha, p12)
    assert n_boot == 21600
    assert compute_required_bootstrap_draws(p12.alpha_family / 1000, p12) == 100000

    rng = np.random.default_rng(123)
    n = 1000
    lc = rng.gamma(2.0, 0.25, size=n)
    lm = np.maximum(0.0, lc - rng.normal(0.005, 0.12, size=n))

    ref = moving_block_bootstrap_bss(lm, lc, bars_ahead=1, block_len=5, alpha=alpha, n_boot=100000, seed=99)
    ref_lo = float(ref["bss_ci_low"])
    scale = max(abs(ref_lo), 0.05)

    lows = []
    for seed in (42, 43, 44):
        res = moving_block_bootstrap_bss(lm, lc, bars_ahead=1, block_len=5, alpha=alpha, n_boot=n_boot, seed=seed)
        lows.append(float(res["bss_ci_low"]))
        assert abs(float(res["bss_ci_low"]) - ref_lo) <= 0.03 * scale
    assert (max(lows) - min(lows)) <= 0.03 * scale


def test_verdict_distinguishes_no_skill_inconclusive_and_mde() -> None:
    p12 = load_eval_protocol(version="1.2.0")
    rng = np.random.default_rng(7)
    n = 900
    y = rng.choice([-1, 0, 1], size=n)
    clim = np.tile(np.array([[0.33, 0.34, 0.33]]), (n, 1))

    # Slightly noisy model overlapping actionable_bss=0.02 -> INCONCLUSIVE
    mod_inc = np.clip(clim + rng.normal(0.0, 0.03, size=(n, 3)), 0.01, 0.98)
    mod_inc /= mod_inc.sum(axis=1, keepdims=True)
    r_inc = evaluate_oos_predictions(
        y_true_dir=y,
        probs_model=mod_inc,
        probs_climatology=clim,
        bars_ahead=1,
        fold_bss_values=[0.005, -0.002, 0.001, -0.003, 0.002],
        protocol=p12,
        n_candidates_tried=54,
        n_boot_override=2000,
    )
    assert "mde_bss_80pct" in r_inc and r_inc["mde_bss_80pct"] > 0.0
    assert r_inc["actionable_bss"] == pytest.approx(0.02)
    assert r_inc["n_boot_used"] == 2000
    if max(v["bss_ci_high"] for v in r_inc["block_len_cis"].values()) >= 0.02:
        assert r_inc["skill_verdict"] == "INCONCLUSIVE"
    else:
        assert r_inc["skill_verdict"] == "NO_SKILL"

    # Clearly terrible model whose CI upper bound < 0.02 -> NO_SKILL
    mod_bad = np.where(
        y[:, None] == 1,
        np.array([0.75, 0.15, 0.10]),
        np.where(y[:, None] == -1, np.array([0.10, 0.15, 0.75]), np.array([0.45, 0.10, 0.45])),
    )
    r_bad = evaluate_oos_predictions(
        y_true_dir=y,
        probs_model=mod_bad,
        probs_climatology=clim,
        bars_ahead=1,
        fold_bss_values=[-0.5] * 5,
        protocol=p12,
        n_candidates_tried=54,
        n_boot_override=2000,
    )
    assert r_bad["skill_verdict"] == "NO_SKILL"
    assert max(v["bss_ci_high"] for v in r_bad["block_len_cis"].values()) < 0.02


def test_overlapping_diagnostics_hac_and_non_overlapping() -> None:
    p12 = load_eval_protocol(version="1.2.0")
    rng = np.random.default_rng(19)
    n = 960
    y = rng.choice([-1, 0, 1], size=n)
    clim = np.tile(np.array([[0.33, 0.34, 0.33]]), (n, 1))
    mod = np.clip(clim + rng.normal(0.0, 0.02, size=(n, 3)), 0.01, 0.98)
    mod /= mod.sum(axis=1, keepdims=True)
    res = evaluate_oos_predictions(
        y_true_dir=y,
        probs_model=mod,
        probs_climatology=clim,
        bars_ahead=3,
        fold_bss_values=[0.0, 0.0, 0.0, 0.0, 0.0],
        protocol=p12,
        n_candidates_tried=10,
        n_boot_override=2000,
    )
    diag = res["overlapping_diagnostics"]
    assert diag["role"] == "DIAGNOSTIC_ONLY"
    assert diag["hac_newey_west"]["lag_used"] >= 2
    assert 0.0 <= diag["hac_newey_west"]["p_value_one_sided"] <= 1.0
    assert diag["non_overlapping"]["offset"] == 0
    assert diag["non_overlapping"]["n_non_overlap"] == n // 3


def test_per_file_manifest_csv_gz_and_verification(tmp_path: Path) -> None:
    from nifty_fno.ml.registry import (
        compute_file_sha256,
        read_per_file_manifest_csv_gz,
        verify_all_manifests,
        write_per_file_manifest_csv_gz,
    )

    sample = tmp_path / "data" / "nse_archives" / "fo_bhavcopy" / "date=2026-01-02" / "data.parquet"
    sample.parent.mkdir(parents=True)
    sample.write_bytes(b"parquet-placeholder-bytes")
    sha = compute_file_sha256(sample)

    man_dir = tmp_path / "docs" / "manifests"
    csv_gz = man_dir / "nse_fo_bhavcopy_files.csv.gz"
    write_per_file_manifest_csv_gz(
        [
            {
                "trade_date": "2026-01-02",
                "url": "",
                "http_status": "",
                "bytes": len(b"parquet-placeholder-bytes"),
                "sha256": sha,
                "fetched_at": "",
                "last_modified": "",
                "etag": "",
                "parser_version": "nse-parser-v1",
                "artifact_kind": "parsed_parquet",
                "relative_path": "data/nse_archives/fo_bhavcopy/date=2026-01-02/data.parquet",
            }
        ],
        csv_gz,
    )
    loaded = read_per_file_manifest_csv_gz(csv_gz)
    assert len(loaded) == 1
    assert loaded[0]["sha256"] == sha

    man_json = man_dir / "nse_fo_bhavcopy.json"
    import json

    man_json.write_text(
        json.dumps(
            {
                "dataset_name": "nse_fo_bhavcopy",
                "per_file_manifest": "docs/manifests/nse_fo_bhavcopy_files.csv.gz",
                "present_days": 1,
                "coverage_pct": 100.0,
                "raw_bytes_retained": False,
            }
        ),
        encoding="utf-8",
    )
    ok_res = verify_all_manifests(man_dir, repo_root=tmp_path)
    assert ok_res["ok"] is True

    sample.write_bytes(b"tampered")
    bad_res = verify_all_manifests(man_dir, repo_root=tmp_path)
    assert bad_res["ok"] is False
    assert len(bad_res["mismatches"]) == 1


def test_preregistration_checker_detects_historical_violations() -> None:
    if not (REPO_ROOT / ".git").exists():
        pytest.skip(".git directory not available")
    script = SERVICE_ROOT / "scripts" / "check_preregistration.py"
    assert script.exists()
    proc = subprocess.run(
        [sys.executable, str(script), "--format", "json"],
        cwd=str(SERVICE_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    import json

    out = json.loads(proc.stdout)
    viol_files = {v["file"] for v in out["violations"]}
    assert "docs/phase9_real_fno_eval.json" in viol_files
    assert "docs/vol_edge_report.json" in viol_files


def test_eval_report_matches_artifacts_and_marks_s1_under_review() -> None:
    report_path = SERVICE_ROOT / "docs" / "EVAL_REPORT.md"
    txt = report_path.read_text(encoding="utf-8")
    assert "1.2.1" in txt
    assert "1.2.0" in txt  # historical archive preserved and labeled
    # Phase 13 resolved S1 and replaced "UNDER REVIEW (S1)" with explicit retraction
    assert ("UNDER REVIEW (S1)" in txt) or ("Retraction of Phase 10 Claim" in txt)
    assert "VERIFIED_VOL_SKILL` TRIGGERED" not in txt
    assert "1,235 / 1,235" in txt
    assert "1,234 / 1,235" in txt
    assert "raw http bytes" in txt.lower()
