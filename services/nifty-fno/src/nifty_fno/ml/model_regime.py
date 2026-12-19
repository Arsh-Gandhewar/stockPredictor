"""Model E: Market Regime Classifier combining GaussianHMM, KMeans Clustering, and LightGBM."""

from dataclasses import dataclass
from typing import Literal, Optional
from hmmlearn.hmm import GaussianHMM
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans


from nifty_fno.ml.evaluation import ModelMetadata

RegimeLabel = Literal[
    "BULLISH_TRENDING",
    "BEARISH_TRENDING",
    "SIDEWAYS",
    "HIGH_VOLATILITY",
    "LOW_VOLATILITY",
    "TRANSITIONING",
]


@dataclass(frozen=True)
class RegimeForecast:
    label: RegimeLabel
    confidence: float
    hmm_state: int
    cluster_id: int
    volatility_quantile: float
    trend_score: float


class MarketRegimeClassifier:
    """Unsupervised HMM + KMeans state discovery paired with supervised LightGBM regime scoring."""

    REGIME_FEATURES = ["ret_5", "atr_pct", "dist_ema_20", "mtf_trend_alignment"]

    def __init__(self, n_states: int = 4, random_state: int = 42) -> None:
        self.n_states = n_states
        self.random_state = random_state
        self.hmm = GaussianHMM(
            n_components=n_states,
            covariance_type="diag",
            n_iter=50,
            random_state=random_state,
        )
        self.kmeans = KMeans(n_clusters=n_states, n_init=10, random_state=random_state)
        self.lgbm = lgb.LGBMClassifier(
            n_estimators=40, max_depth=3, learning_rate=0.06, min_child_samples=4, random_state=random_state, verbose=-1
        )
        self.fitted = False
        self.vol_q25 = 0.005
        self.vol_q75 = 0.015
        self._fit_sample_count: int = 0
        self._training_period: Optional[str] = None

    def _extract_X(self, df: pd.DataFrame) -> np.ndarray:
        cols = [c for c in self.REGIME_FEATURES if c in df.columns]
        if not cols:
            return np.zeros((len(df), 2), dtype=float)
        return df[cols].astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()

    def fit(self, train_df: pd.DataFrame) -> "MarketRegimeClassifier":
        X = self._extract_X(train_df)
        if len(X) < max(20, self.n_states * 4):
            return self
        self._fit_sample_count = int(len(train_df))
        if "event_time" in train_df.columns and len(train_df) > 0:
            self._training_period = f"{train_df['event_time'].iloc[0]} -> {train_df['event_time'].iloc[-1]}"
        if "atr_pct" in train_df.columns:
            atr = pd.to_numeric(train_df["atr_pct"], errors="coerce").dropna()
            if len(atr) >= 10:
                self.vol_q25 = float(np.quantile(atr, 0.25))
                self.vol_q75 = float(np.quantile(atr, 0.75))

        try:
            self.hmm.fit(X)
        except Exception:
            pass
        self.kmeans.fit(X)
        cluster_labels = self.kmeans.predict(X)
        if len(set(cluster_labels.tolist())) >= 2:
            self.lgbm.fit(X, cluster_labels)
            self.fitted = True
        return self

    def predict_latest(self, df: pd.DataFrame) -> RegimeForecast:
        if df.empty:
            return RegimeForecast("SIDEWAYS", 0.5, 0, 0, 0.5, 0.0)
        X = self._extract_X(df)
        row = df.iloc[-1]
        atr_val = float(row["atr_pct"]) if "atr_pct" in df.columns and pd.notna(row["atr_pct"]) else 0.01
        mtf_val = (
            float(row["mtf_trend_alignment"])
            if "mtf_trend_alignment" in df.columns and pd.notna(row["mtf_trend_alignment"])
            else 0.0
        )
        ret5 = float(row["ret_5"]) if "ret_5" in df.columns and pd.notna(row["ret_5"]) else 0.0

        hmm_state = 0
        hmm_conf = 0.55
        cluster_id = 0
        if self.fitted:
            cluster_id = int(self.kmeans.predict(X[-1:])[0])
            lgbm_probs = self.lgbm.predict_proba(X[-1:])[0]
            hmm_conf = float(np.max(lgbm_probs))
            try:
                post = self.hmm.predict_proba(X)
                hmm_state = int(np.argmax(post[-1]))
                hmm_conf = float(0.5 * hmm_conf + 0.5 * np.max(post[-1]))
            except Exception:
                pass

        vol_q = float(np.clip((atr_val - self.vol_q25) / max(self.vol_q75 - self.vol_q25, 1e-6), 0.0, 1.0))
        if atr_val >= self.vol_q75 * 1.15:
            label: RegimeLabel = "HIGH_VOLATILITY"
        elif atr_val <= self.vol_q25 * 0.85:
            label = "LOW_VOLATILITY"
        elif mtf_val >= 0.5 and ret5 > 0.002:
            label = "BULLISH_TRENDING"
        elif mtf_val <= -0.5 and ret5 < -0.002:
            label = "BEARISH_TRENDING"
        elif abs(mtf_val) >= 0.25 and abs(ret5) < 0.002:
            label = "TRANSITIONING"
        else:
            label = "SIDEWAYS"

        return RegimeForecast(
            label=label,
            confidence=round(float(np.clip(hmm_conf, 0.35, 0.95)), 4),
            hmm_state=hmm_state,
            cluster_id=cluster_id,
            volatility_quantile=round(vol_q, 4),
            trend_score=round(mtf_val, 4),
        )

    def get_metadata(self) -> dict[str, object]:
        return ModelMetadata(
            model_name="MarketRegimeClassifier",
            training_status="FITTED" if self.fitted else "UNFITTED",
            sample_count=self._fit_sample_count,
            training_period=self._training_period,
            feature_schema_version="regime-hmm-kmeans-v1",
            model_version="hmm-kmeans-lgbm-regime-v1" if self.fitted else None,
            calibration_status="UNVERIFIED",
            using_fallback=not self.fitted,
            notes=(
                "HMM/KMeans/LGBM regime classifier unfitted; using rule-based volatility/trend thresholds."
                if not self.fitted
                else None
            ),
        ).to_dict()
