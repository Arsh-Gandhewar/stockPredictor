"""Model A: Baselines & Multi-Model NIFTY Direction Predictors (LogReg, RF, XGBoost, LightGBM)."""

from dataclasses import dataclass, field
import hashlib
import json
from typing import Literal, Optional
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import xgboost as xgb


from nifty_fno.ml.evaluation import ModelMetadata

DirectionModelKind = Literal["logistic_regression", "random_forest", "xgboost", "lightgbm"]
CLASS_ORDER = (-1, 0, 1)  # down, sideways, up


@dataclass(frozen=True)
class DirectionForecast:
    horizon: str
    model_family: str
    prob_up: float
    prob_down: float
    prob_sideways: float
    expected_return: float
    expected_range_pct: float
    feature_importances: dict[str, float] = field(default_factory=dict)


class NoTradeBaseline:
    """Zero-risk baseline always predicting Sideways/No-Trade."""

    name = "baseline_no_trade"

    def predict_proba_classes(self, n: int) -> np.ndarray:
        out = np.zeros((n, 3), dtype=float)
        out[:, 1] = 1.0  # index 1 == sideways (0)
        return out


class RepeatYesterdayBaseline:
    """Naive persistence baseline repeating the prior direction class."""

    name = "baseline_repeat_yesterday"

    def predict_from_last_direction(self, last_dirs: np.ndarray) -> np.ndarray:
        out = np.full((len(last_dirs), 3), 0.1, dtype=float)
        for idx, d in enumerate(last_dirs):
            cls_idx = 2 if d > 0 else (0 if d < 0 else 1)
            out[idx] = [0.1, 0.1, 0.1]
            out[idx, cls_idx] = 0.8
        return out


BaselineRepeatYesterday = RepeatYesterdayBaseline


class DirectionPredictor:
    """Horizon-specific directional classifier + expected return/range regressor."""

    def __init__(
        self,
        *,
        horizon: str,
        model_kind: DirectionModelKind = "lightgbm",
        feature_cols: Optional[list[str]] = None,
        random_state: int = 42,
    ) -> None:
        self.horizon = horizon
        self.model_kind = model_kind
        self.feature_cols = feature_cols or []
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.clf: object = None
        self.ret_reg = lgb.LGBMRegressor(
            n_estimators=60, max_depth=4, learning_rate=0.05, random_state=random_state, verbose=-1
        )
        self.rng_reg = lgb.LGBMRegressor(
            n_estimators=60, max_depth=4, learning_rate=0.05, random_state=random_state, verbose=-1
        )
        self._class_map: dict[int, int] = {-1: 0, 0: 1, 1: 2}
        self._present_classes: list[int] = list(CLASS_ORDER)
        self._fit_sample_count: int = 0
        self._training_period: Optional[str] = None
        self._train_class_frequencies: Optional[dict[str, float]] = None
        self._flat_threshold_return: Optional[float] = None
        self._feature_schema_version: str = "direction-base-v1"
        self._artifact_checksum: Optional[str] = None
        self._evaluation_protocol_version: Optional[str] = None
        self._data_manifest_hash: Optional[str] = None

    def _prepare_matrix(self, df: pd.DataFrame, fit: bool = False) -> np.ndarray:
        if not self.feature_cols:
            exclude = {"event_time", "known_at", "target_horizon", "target_return", "target_range_pct", "target_direction"}
            self.feature_cols = [
                c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])
            ]
        mat = df[self.feature_cols].astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()
        if fit:
            return self.scaler.fit_transform(mat)
        return self.scaler.transform(mat)

    def fit(self, train_df: pd.DataFrame) -> "DirectionPredictor":
        X = self._prepare_matrix(train_df, fit=True)
        y_dir = train_df["target_direction"].astype(int).to_numpy()
        y_ret = train_df["target_return"].astype(float).to_numpy()
        y_rng = train_df["target_range_pct"].astype(float).to_numpy()

        unique_cls = sorted(set(y_dir.tolist()))
        self._present_classes = unique_cls
        y_encoded = np.array([unique_cls.index(v) for v in y_dir], dtype=int)

        if len(unique_cls) < 2:
            self.clf = DummyClassifier(strategy="constant", constant=y_encoded[0])
        elif self.model_kind == "logistic_regression":
            self.clf = LogisticRegression(max_iter=500, random_state=self.random_state)
        elif self.model_kind == "random_forest":
            self.clf = RandomForestClassifier(
                n_estimators=80, max_depth=5, min_samples_leaf=3, random_state=self.random_state
            )
        elif self.model_kind == "xgboost":
            self.clf = xgb.XGBClassifier(
                n_estimators=80,
                max_depth=4,
                learning_rate=0.06,
                subsample=0.85,
                colsample_bytree=0.85,
                eval_metric="mlogloss",
                random_state=self.random_state,
            )
        else:
            self.clf = lgb.LGBMClassifier(
                n_estimators=80,
                max_depth=4,
                num_leaves=15,
                learning_rate=0.05,
                min_child_samples=5,
                random_state=self.random_state,
                verbose=-1,
            )

        self.clf.fit(X, y_encoded)  # type: ignore[attr-defined]
        self.ret_reg.fit(X, y_ret)
        self.rng_reg.fit(X, np.maximum(y_rng, 1e-5))
        self._fit_sample_count = int(len(train_df))
        if len(y_dir) > 0:
            n_tot = float(len(y_dir))
            p_down = float(np.sum(y_dir == -1)) / n_tot
            p_side = float(np.sum(y_dir == 0)) / n_tot
            p_up = float(np.sum(y_dir == 1)) / n_tot
            self._train_class_frequencies = {
                "DOWN": round(p_down, 8),
                "SIDEWAYS": round(p_side, 8),
                "UP": round(p_up, 8),
            }
        else:
            self._train_class_frequencies = None
        if "flat_threshold_used" in train_df.columns and len(train_df) > 0:
            vals = train_df["flat_threshold_used"].dropna().astype(float)
            if not vals.empty and np.all(np.isfinite(vals)) and float(vals.iloc[0]) > 0.0:
                self._flat_threshold_return = float(vals.iloc[0])
            else:
                self._flat_threshold_return = None
        else:
            self._flat_threshold_return = None
        if "event_time" in train_df.columns and len(train_df) > 0:
            self._training_period = f"{train_df['event_time'].iloc[0]} -> {train_df['event_time'].iloc[-1]}"
        digest_payload = {
            "horizon": self.horizon,
            "model_kind": self.model_kind,
            "feature_cols": list(self.feature_cols),
            "feature_schema_version": self._feature_schema_version,
            "sample_count": self._fit_sample_count,
            "training_period": self._training_period,
            "train_class_frequencies": self._train_class_frequencies,
            "flat_threshold_return": self._flat_threshold_return,
            "scaler_mean": [round(float(x), 8) for x in getattr(self.scaler, "mean_", [])],
            "scaler_scale": [round(float(x), 8) for x in getattr(self.scaler, "scale_", [])],
        }
        self._artifact_checksum = hashlib.sha256(
            json.dumps(digest_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return self

    def predict_proba_ordered(self, df: pd.DataFrame) -> np.ndarray:
        """Return `(N, 3)` probability array strictly ordered as [P(down), P(sideways), P(up)]."""
        X = self._prepare_matrix(df, fit=False)
        raw_probs = self.clf.predict_proba(X)  # type: ignore[attr-defined]
        out = np.zeros((len(X), 3), dtype=float)
        for col_i, cls_val in enumerate(self._present_classes):
            target_idx = self._class_map[cls_val]
            out[:, target_idx] = raw_probs[:, col_i]
        row_sums = np.maximum(out.sum(axis=1, keepdims=True), 1e-9)
        return out / row_sums

    def predict(self, df: pd.DataFrame) -> list[DirectionForecast]:
        X = self._prepare_matrix(df, fit=False)
        probs = self.predict_proba_ordered(df)
        exp_rets = self.ret_reg.predict(X)
        exp_rngs = np.maximum(self.rng_reg.predict(X), 0.0005)
        imps = self.get_feature_importances()

        forecasts: list[DirectionForecast] = []
        for i in range(len(df)):
            forecasts.append(
                DirectionForecast(
                    horizon=self.horizon,
                    model_family=self.model_kind,
                    prob_down=round(float(probs[i, 0]), 6),
                    prob_sideways=round(float(probs[i, 1]), 6),
                    prob_up=round(float(probs[i, 2]), 6),
                    expected_return=round(float(exp_rets[i]), 6),
                    expected_range_pct=round(float(exp_rngs[i]), 6),
                    feature_importances=imps,
                )
            )
        return forecasts

    def get_feature_importances(self) -> dict[str, float]:
        if self.clf is None or not self.feature_cols:
            return {}
        if hasattr(self.clf, "feature_importances_"):
            vals = np.asarray(self.clf.feature_importances_, dtype=float)
        elif hasattr(self.clf, "coef_"):
            vals = np.mean(np.abs(np.asarray(self.clf.coef_, dtype=float)), axis=0)
        else:
            return {}
        total = float(vals.sum())
        if total <= 0:
            return {}
        ranked = sorted(
            ((col, float(val / total)) for col, val in zip(self.feature_cols, vals)),
            key=lambda x: x[1],
            reverse=True,
        )
        return {k: round(v, 5) for k, v in ranked[:12]}

    def get_metadata(self) -> dict[str, object]:
        is_fitted = self.clf is not None
        meta = ModelMetadata(
            model_name=f"DirectionPredictor[{self.horizon}:{self.model_kind}]",
            training_status="FITTED" if is_fitted else "UNFITTED",
            sample_count=self._fit_sample_count,
            training_period=self._training_period,
            feature_schema_version=self._feature_schema_version,
            model_version=f"{self.horizon}-{self.model_kind}" if is_fitted else None,
            calibration_status="UNVERIFIED",
            artifact_checksum=self._artifact_checksum,
            using_fallback=not is_fitted,
            notes="Base classifier unfitted." if not is_fitted else None,
        ).to_dict()
        meta["train_class_frequencies"] = self._train_class_frequencies
        meta["flat_threshold_return"] = self._flat_threshold_return
        meta["evaluation_protocol_version"] = self._evaluation_protocol_version
        meta["data_manifest_hash"] = self._data_manifest_hash
        return meta
