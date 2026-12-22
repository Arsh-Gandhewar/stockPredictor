"""Phase 17 TDD tests (F1, F7, F8): level-consistent QLIKE baselines, seasonal intraday baseline,
provenance guard, exact-path pre-registration check, and EVAL_REPORT consistency."""

from __future__ import annotations

from datetime import datetime, timedelta
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

SERVICE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SERVICE_ROOT.parents[1]
sys.path.insert(0, str(SERVICE_ROOT / "src"))
sys.path.insert(0, str(SERVICE_ROOT / "scripts"))

from nifty_fno.ml.evaluation import EvalProtocol, load_eval_protocol
from nifty_fno.ml.evaluation_vol import (
    causal_ratio_scaled_variance_forecast,
    causal_recentre_variance_forecast,
    causal_smeared_recentred_variance_forecast,
    fit_apply_seasonal_ewma_gk,
    qlike_loss,
)
from nifty_fno.ml.provenance import assert_clean_config_tree, build_run_provenance
from nifty_fno.models.time_contracts import IST


def test_eval_protocol_v1_2_1_default_and_backcompat() -> None:
    p_cls = EvalProtocol()
    p_def = load_eval_protocol()
    assert p_def.protocol_version == "1.2.1"
    assert p_cls == p_def
    for ver in ("1.0.0", "1.1.0", "1.2.0"):
        assert load_eval_protocol(version=ver).protocol_version == ver


def test_true_conditional_mean_spurious_log_vs_fair_baselines() -> None:
    """F1(a): When forecaster IS the true conditional mean of a log-normal variance process,
    log-only `ewma_gk_recentred` creates spurious QLIKE skill, whereas `ewma_gk_ratio_scaled`
    and `ewma_gk_smeared` yield skill ~ 0 with 95% CI covering 0 in >= 95% of seeds."""
    n_seeds = 40
    n = 1200
    sigma = 0.65  # matches real daily NIFTY log-GK residual scale (smearing ~ 1.24x)
    start = 250

    log_only_spurious = 0
    ratio_covers_zero = 0
    smeared_covers_zero = 0
    mean_log_skill = []
    mean_ratio_skill = []
    mean_smeared_skill = []

    for seed in range(n_seeds):
        rng = np.random.default_rng(1000 + seed)
        # Slowly drifting true conditional mean variance
        true_mean = 1e-4 * np.exp(0.25 * np.sin(np.linspace(0.0, 6.0 * np.pi, n)))
        y = true_mean * np.exp(sigma * rng.standard_normal(n) - 0.5 * (sigma ** 2))
        raw_base = true_mean.copy()

        b_log = causal_recentre_variance_forecast(raw_base, y, bars_ahead=1, min_obs=20)
        b_rat = causal_ratio_scaled_variance_forecast(raw_base, y, bars_ahead=1, min_obs=20)
        b_sme = causal_smeared_recentred_variance_forecast(raw_base, y, bars_ahead=1, min_obs=20)

        l_mod = qlike_loss(y[start:], true_mean[start:])
        for label, b_vec in (("log", b_log), ("rat", b_rat), ("sme", b_sme)):
            l_base = qlike_loss(y[start:], b_vec[start:])
            d = l_base - l_mod  # positive => model beats baseline
            se = float(np.std(d, ddof=1) / np.sqrt(len(d)))
            lo = float(np.mean(d) - 1.96 * se)
            hi = float(np.mean(d) + 1.96 * se)
            sk = 1.0 - float(np.mean(l_mod)) / float(np.mean(l_base))
            if label == "log":
                mean_log_skill.append(sk)
                if lo > 0.0:
                    log_only_spurious += 1
            elif label == "rat":
                mean_ratio_skill.append(sk)
                if lo <= 0.0 <= hi:
                    ratio_covers_zero += 1
            else:
                mean_smeared_skill.append(sk)
                if lo <= 0.0 <= hi:
                    smeared_covers_zero += 1

    # Log-only baseline produces massive spurious QLIKE skill on most/all seeds
    assert log_only_spurious >= 35
    assert float(np.mean(mean_log_skill)) > 0.10
    # Level-consistent baselines cover 0 in >= 95% of seeds (38 / 40)
    assert ratio_covers_zero >= 38, f"ratio_covers_zero={ratio_covers_zero}/40"
    assert smeared_covers_zero >= 38, f"smeared_covers_zero={smeared_covers_zero}/40"
    assert abs(float(np.mean(mean_ratio_skill))) < 0.03
    assert abs(float(np.mean(mean_smeared_skill))) < 0.03


def test_diurnal_pattern_removed_by_seasonal_ewma_gk() -> None:
    """F1(b): Pure deterministic U-shape clock multiplier makes a clock-aware forecaster beat
    non-seasonal EWMA(GK), while `seasonal_ewma_gk` removes the spurious clock skill."""
    rng = np.random.default_rng(2026)
    u_raw = np.array([3.5, 1.1, 0.7, 0.7, 1.0, 2.5], dtype=float)
    u = u_raw / float(np.mean(u_raw))
    hours = [9, 10, 11, 12, 13, 14]
    base_var = 1e-5
    sigma = 0.40

    rows = []
    d0 = datetime(2025, 1, 2, 0, 0, tzinfo=IST)
    for d in range(250):
        day = d0 + timedelta(days=d)
        for s_idx, hr in enumerate(hours):
            et = day.replace(hour=hr, minute=15)
            true_v = base_var * u[s_idx]
            bv = true_v * float(np.exp(sigma * rng.standard_normal() - 0.5 * (sigma ** 2)))
            rows.append({"event_time": et, "bar_var": bv, "true_var": true_v})

    df = pd.DataFrame(rows)
    # Predict next bar inside same session (mask last bar of each session)
    ev_dates = pd.to_datetime(df["event_time"]).dt.date
    fwd_var = df["bar_var"].shift(-1)
    true_next = df["true_var"].shift(-1)
    same_sess = ev_dates == ev_dates.shift(-1)
    df["fwd_var"] = np.where(same_sess, fwd_var, np.nan)
    df["true_next"] = np.where(same_sess, true_next, np.nan)
    df = df.dropna(subset=["fwd_var"]).reset_index(drop=True)

    # First 750 rows = trva (150 sessions * 5), last 500 = te (100 sessions * 5)
    trva = df.iloc[:750].copy()
    te = df.iloc[750:].copy()

    # Non-seasonal within-session EWMA(0.94) ratio-scaled
    from nifty_fno.ml.evaluation_vol import ewma_gk_variance_forecast

    all_dates = pd.to_datetime(df["event_time"]).dt.date.to_numpy()
    raw_ew = ewma_gk_variance_forecast(df["bar_var"].to_numpy(), decay=0.94, session_dates=all_dates, is_intraday=True)
    rat_all = causal_ratio_scaled_variance_forecast(raw_ew, df["fwd_var"].to_numpy(), bars_ahead=1, min_obs=20)
    non_seas_te = rat_all[750:]

    seas_te = fit_apply_seasonal_ewma_gk(trva, te, decay=0.94, bars_ahead=1, min_obs=20)
    y_te = te["fwd_var"].to_numpy(dtype=float)
    fc_clock = te["true_next"].to_numpy(dtype=float)

    l_mod = qlike_loss(y_te, fc_clock)
    l_non_seas = qlike_loss(y_te, non_seas_te)
    l_seas = qlike_loss(y_te, seas_te)

    skill_non_seas = 1.0 - float(np.mean(l_mod)) / float(np.mean(l_non_seas))
    skill_seas = 1.0 - float(np.mean(l_mod)) / float(np.mean(l_seas))

    assert skill_non_seas > 0.15  # clock pattern creates big spurious skill vs non-seasonal EWMA
    assert abs(skill_seas) < 0.05  # seasonal baseline eliminates it


def test_preregistration_exact_path_no_follow_and_unstamped() -> None:
    if not (REPO_ROOT / ".git").exists():
        pytest.skip(".git directory not available")
    import check_preregistration as cp

    res = cp.check_preregistration()
    viol_map = {v["file"]: v for v in res["violations"]}
    # F7: without --follow, phase12_daily_v1_2_eval.json resolves to exact add commit 109073e (NOT 410e468!)
    fc = cp._git_first_commit("services/nifty-fno/docs/phase12_daily_v1_2_eval.json")
    assert fc is not None and fc[0].startswith("109073e"), f"Expected 109073e, got {fc}"
    assert "docs/phase12_daily_v1_2_eval.json" not in viol_map
    assert "unstamped_files" in res
    assert "docs/phase13_vol_edge_report.json" in res["unstamped_files"]


def test_run_provenance_guard_refuses_dirty_and_untracked_config(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    cfg_dir = repo / "services" / "nifty-fno" / "config"
    cfg_dir.mkdir(parents=True)
    cfg_file = cfg_dir / "a.yaml"
    cfg_file.write_text("protocol_version: '1.2.1'\n", encoding="utf-8")

    subprocess.run(["git", "init"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo), check=True, capture_output=True)

    head = assert_clean_config_tree(repo)
    assert len(head) == 40
    stamp = build_run_provenance([cfg_file], repo)
    assert stamp["git_head"] == head
    assert "services/nifty-fno/config/a.yaml" in stamp["config_blob_sha256"]
    assert len(stamp["config_blob_sha256"]["services/nifty-fno/config/a.yaml"]) == 64
    assert stamp["generated_at_utc"].endswith("+00:00") or stamp["generated_at_utc"].endswith("Z")

    # Dirty tracked config -> MUST raise
    cfg_file.write_text("protocol_version: '9.9.9'\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="config/"):
        assert_clean_config_tree(repo)
    cfg_file.write_text("protocol_version: '1.2.1'\n", encoding="utf-8")

    # Untracked file under config/ -> MUST raise
    (cfg_dir / "untracked.yaml").write_text("x: 1\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="config/"):
        assert_clean_config_tree(repo)


def test_eval_report_f8_sections_and_consistent_flag() -> None:
    report_path = SERVICE_ROOT / "docs" / "EVAL_REPORT.md"
    txt = report_path.read_text(encoding="utf-8")
    v17_path = SERVICE_ROOT / "docs" / "phase17_vol_edge_report_v1_2_1.json"
    assert v17_path.exists()
    v17 = json.loads(v17_path.read_text(encoding="utf-8"))
    assert "1.2.1" in txt
    assert "level-inconsistent" in txt.lower()
    assert "Phase 14 `vol_iv_evaluation`" in txt or "vol_iv_evaluation" in txt
    assert "INVALID" in txt
    assert "Phase 15" in txt and "LIVE_OOS_CHECKPOINTS" in txt or "(250, 500, 1000)" in txt
    expected_flag = str(bool(v17["verified_vol_skill_any"]))
    assert f"verified_vol_skill_any` (v1.2.1" in txt and expected_flag in txt
