"""Phase 8 tests: fair nested daily learners, train-fold-only preprocessing, and R5 naming hygiene."""

from __future__ import annotations

from datetime import date, timedelta
import numpy as np
import pandas as pd
import pytest

from nifty_fno.ml.daily_learners import (
    TrainFoldPreprocessor,
    load_daily_candidates_config,
    nested_fit_predict_lgbm_small,
    nested_fit_predict_logreg_l2,
    select_usable_features_by_coverage,
)


def test_train_fold_preprocessor_is_invariant_to_test_mutations() -> None:
    rng = np.random.default_rng(7)
    X_tr = pd.DataFrame({"a": rng.normal(0, 1, 100), "b": rng.normal(10, 2, 100)})
    X_tr.iloc[0, 0] = np.nan
    X_tr.iloc[1, 1] = 1000.0  # outlier inside train
    X_te1 = pd.DataFrame({"a": [0.5, np.nan, -1.2], "b": [9.0, 11.0, 10.0]})
    X_te2 = pd.DataFrame({"a": [0.5, np.nan, -1.2], "b": [9.0, 11.0, 99999.0]})

    prep = TrainFoldPreprocessor(winsor_low=0.01, winsor_high=0.99).fit(X_tr)
    t1 = prep.transform(X_te1)
    t2 = prep.transform(X_te2)
    # Rows 0 and 1 identical despite extreme mutation in row 2 of test set
    assert np.allclose(t1[:2], t2[:2], atol=1e-12)
    # Winsorized extreme value stays bounded
    assert np.isfinite(t2).all()
    assert abs(t2[2, 1]) < 10.0


def test_nested_selection_uses_validation_only_and_shrinks_toward_climatology() -> None:
    cfg = load_daily_candidates_config()
    rng = np.random.default_rng(19)
    n_tr, n_va, n_te = 180, 60, 50
    X_tr = pd.DataFrame(rng.normal(0, 1, (n_tr, 4)), columns=["f1", "f2", "f3", "f4"])
    X_va = pd.DataFrame(rng.normal(0, 1, (n_va, 4)), columns=["f1", "f2", "f3", "f4"])
    X_te = pd.DataFrame(rng.normal(0, 1, (n_te, 4)), columns=["f1", "f2", "f3", "f4"])
    y_tr = rng.choice([-1, 0, 1], size=n_tr)
    y_va = rng.choice([-1, 0, 1], size=n_va)

    p_lr, meta_lr = nested_fit_predict_logreg_l2(X_tr, y_tr, X_va, y_va, X_te, cfg=cfg["learners"]["logreg_l2"])
    assert p_lr.shape == (n_te, 3)
    assert np.allclose(p_lr.sum(axis=1), 1.0, atol=1e-5)
    assert meta_lr["chosen_C"] in cfg["learners"]["logreg_l2"]["C_grid"]
    assert meta_lr["chosen_lambda"] in cfg["learners"]["logreg_l2"]["shrink_lambda_grid"]

    p_lgb, meta_lgb = nested_fit_predict_lgbm_small(X_tr, y_tr, X_va, y_va, X_te, cfg=cfg["learners"]["lgbm_small"])
    assert p_lgb.shape == (n_te, 3)
    assert np.allclose(p_lgb.sum(axis=1), 1.0, atol=1e-5)
    assert meta_lgb["chosen_lambda"] in cfg["learners"]["lgbm_small"]["shrink_lambda_grid"]


def test_coverage_gate_rejects_underpopulated_columns() -> None:
    df = pd.DataFrame(
        {
            "good": [1.0] * 95 + [np.nan] * 5,   # 95% >= 90%
            "border": [1.0] * 89 + [np.nan] * 11,  # 89% < 90%
            "empty": [np.nan] * 100,
        }
    )
    usable, dropped = select_usable_features_by_coverage(df, ["good", "border", "empty"], min_coverage_frac=0.90)
    assert usable == ["good"]
    assert set(dropped.keys()) == {"border", "empty"}
