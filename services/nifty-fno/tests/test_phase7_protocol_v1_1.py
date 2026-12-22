"""Phase 7 tests: Protocol v1.1.0, candidate registry, adaptive block length, n_eff gate, and manifests."""

from __future__ import annotations

from datetime import datetime, timedelta
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from nifty_fno.ml.evaluation import (
    compute_adaptive_block_length,
    evaluate_oos_predictions,
    first_acf_cutoff_lag,
    load_eval_protocol,
)
from nifty_fno.ml.registry import (
    build_dataset_manifest,
    count_lineage_candidates,
    register_candidate_evaluation,
    verify_all_manifests,
    write_dataset_manifest,
)
from nifty_fno.ml.short_term_trainer import train_short_term_horizon
from nifty_fno.models.time_contracts import IST


def test_load_eval_protocol_selects_v1_0_0_and_v1_1_0() -> None:
    p10 = load_eval_protocol(version="1.0.0")
    p11 = load_eval_protocol(version="1.1.0")
    p_def = load_eval_protocol()
    assert p10.protocol_version == "1.0.0"
    assert p10.use_candidate_registry is False
    assert p10.block_len_multipliers == (1,)
    assert p11.protocol_version == "1.1.0"
    assert p11.use_candidate_registry is True
    assert p11.min_effective_oos_samples == 300
    assert p11.block_len_multipliers == (1, 2, 4)
    # Default advanced to v1.2.1 in Phase 17 while archived v1.0.0, v1.1.0, and v1.2.0 stay loadable
    assert p_def.protocol_version == "1.2.1"
    assert load_eval_protocol(version="1.2.0").protocol_version == "1.2.0"


def test_candidate_registry_lineage_counting_and_omitting_raises(tmp_path: Path) -> None:
    reg_path = tmp_path / "candidate_registry.json"
    register_candidate_evaluation(
        reg_path,
        lineage="intraday_nsei",
        horizon="15m",
        feature_set="full_36",
        learner_family="lgbm",
        target="direction_3c",
        protocol_version="1.1.0",
        data_manifest_hash="abc123",
        status="DIAGNOSTIC",
    )
    register_candidate_evaluation(
        reg_path,
        lineage="intraday_nsei",
        horizon="30m",
        feature_set="price_only_12",
        learner_family="lgbm",
        target="direction_3c",
        protocol_version="1.1.0",
        data_manifest_hash="abc123",
        status="DIAGNOSTIC",
    )
    # Different lineage must not pollute intraday_nsei count
    register_candidate_evaluation(
        reg_path,
        lineage="daily_nsei",
        horizon="1d",
        feature_set="price_only",
        learner_family="logreg_l2",
        target="direction_3c",
        protocol_version="1.1.0",
        data_manifest_hash="def456",
        status="PRIMARY",
    )
    assert count_lineage_candidates(reg_path, "intraday_nsei") == 2
    assert count_lineage_candidates(reg_path, "daily_nsei") == 1

    # Duplicate exact combination updates/deduplicates cleanly (still 2 unique combinations)
    register_candidate_evaluation(
        reg_path,
        lineage="intraday_nsei",
        horizon="15m",
        feature_set="full_36",
        learner_family="lgbm",
        target="direction_3c",
        protocol_version="1.1.0",
        data_manifest_hash="abc123",
        status="PRIMARY",
    )
    assert count_lineage_candidates(reg_path, "intraday_nsei") == 2

    # Omitting n_candidates_tried under v1.1.0 MUST raise
    p11 = load_eval_protocol(version="1.1.0")
    y = np.array([-1, 0, 1] * 200)
    p = np.tile(np.array([[0.33, 0.34, 0.33]]), (600, 1))
    with pytest.raises(ValueError, match="n_candidates_tried"):
        evaluate_oos_predictions(
            y_true_dir=y,
            probs_model=p,
            probs_climatology=p,
            bars_ahead=1,
            fold_bss_values=[0.0] * 5,
            protocol=p11,
        )

    # train_short_term_horizon without n_candidates_tried MUST raise
    t0 = datetime(2026, 9, 1, 9, 15, tzinfo=IST)
    closes = 25000.0 + np.cumsum(np.random.default_rng(1).normal(0, 10, 200))
    df = pd.DataFrame(
        {
            "event_time": [t0 + timedelta(minutes=15 * i) for i in range(200)],
            "known_at": [t0 + timedelta(minutes=15 * i, seconds=1) for i in range(200)],
            "open": closes,
            "high": closes + 5,
            "low": closes - 5,
            "close": closes,
            "volume": 0.0,
        }
    )
    with pytest.raises(ValueError, match="n_candidates_tried"):
        train_short_term_horizon(df, horizon="15m")


def test_adaptive_block_length_and_n_eff_and_multiblock_gate() -> None:
    rng = np.random.default_rng(7)
    n = 1000
    # AR(1) autocorrelated paired loss diff forces ACF cutoff > 5
    diff = np.zeros(n)
    eps = rng.normal(0, 1, n)
    for t in range(1, n):
        diff[t] = 0.75 * diff[t - 1] + eps[t]
    acf_lag = first_acf_cutoff_lag(diff)
    assert acf_lag >= 6
    b = compute_adaptive_block_length(diff, bars_ahead=3, median_bars_per_session=25, min_block_length=5, cap_frac=0.10)
    assert 25 <= b <= 100

    # Sample gate: n_oos=992 with bars_ahead=5 -> n_eff=198 < 300 -> INSUFFICIENT_SAMPLES
    p11 = load_eval_protocol(version="1.1.0")
    y = rng.choice([-1, 0, 1], size=992)
    c = np.tile(np.array([[0.33, 0.34, 0.33]]), (992, 1))
    m = np.tile(np.array([[0.30, 0.35, 0.35]]), (992, 1))
    oos = evaluate_oos_predictions(
        y_true_dir=y,
        probs_model=m,
        probs_climatology=c,
        bars_ahead=5,
        fold_bss_values=[0.01] * 5,
        protocol=p11,
        n_candidates_tried=1,
        median_bars_per_session=1,
    )
    assert oos["n_oos"] == 992
    assert oos["n_eff"] == 198
    assert oos["skill_verdict"] == "INSUFFICIENT_SAMPLES"
    assert set(oos["block_len_cis"].keys()) == {"1x", "2x", "4x"}


def test_dataset_manifest_write_and_verify(tmp_path: Path) -> None:
    data_file = tmp_path / "sample.csv"
    data_file.write_text("event_time,close\n2026-01-01T09:15:00+05:30,25000\n2026-01-02T09:15:00+05:30,25100\n", encoding="utf-8")
    m = build_dataset_manifest(
        dataset_name="sample_test",
        file_path=data_file,
        source="unit_test_fixture",
        symbol="^NSEI",
        interval="1d",
        schema_version="ohlcv-v1",
        repo_root=tmp_path,
    )
    man_dir = tmp_path / "manifests"
    out = write_dataset_manifest(m, man_dir)
    assert out.exists()
    res = verify_all_manifests(man_dir, repo_root=tmp_path)
    assert res["ok"] is True
    assert res["verified"] == 1

    # Mutating file MUST break SHA256 verification
    data_file.write_text("event_time,close\n2026-01-01T09:15:00+05:30,25999\n", encoding="utf-8")
    res_bad = verify_all_manifests(man_dir, repo_root=tmp_path)
    assert res_bad["ok"] is False
    assert len(res_bad["mismatches"]) == 1
