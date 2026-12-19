"""Model B: Options Positioning, Anomaly, and CUSUM Change-Point Detector."""

from dataclasses import dataclass
from typing import Literal, Optional
import lightgbm as lgb
import numpy as np
import pandas as pd


from nifty_fno.ml.evaluation import ModelMetadata


@dataclass(frozen=True)
class PositioningForecast:
    oi_shift_probability: float
    predicted_regime: Literal["ACCUMULATION", "UNWINDING", "STABLE"]
    cusum_changepoint_detected: bool
    anomaly_zscore: float


class PositioningPredictor:
    """Detects options OI buildup/unwinding shifts and strike S/R migrations."""

    POSITION_FEATURES = [
        "pcr_oi",
        "futures_basis_pct",
        "atm_straddle_pct",
        "iv_skew_otm",
        "net_gamma_oi_proxy",
    ]

    def __init__(self, random_state: int = 42) -> None:
        self.model = lgb.LGBMClassifier(
            n_estimators=50,
            max_depth=3,
            learning_rate=0.06,
            min_child_samples=5,
            random_state=random_state,
            verbose=-1,
        )
        self.fitted = False
        self.mean_pcr = 1.0
        self.std_pcr = 0.2
        self._fit_sample_count: int = 0
        self._training_period: Optional[str] = None

    def fit(self, df: pd.DataFrame, target_col: str = "oi_shift_label") -> "PositioningPredictor":
        self._fit_sample_count = int(len(df))
        if "event_time" in df.columns and len(df) > 0:
            self._training_period = f"{df['event_time'].iloc[0]} -> {df['event_time'].iloc[-1]}"
        avail = [c for c in self.POSITION_FEATURES if c in df.columns]
        X = df[avail].astype(float).fillna(0.0).to_numpy() if avail else np.zeros((len(df), 1))
        if "pcr_oi" in df.columns:
            s = pd.to_numeric(df["pcr_oi"], errors="coerce").dropna()
            if len(s) > 2:
                self.mean_pcr = float(s.mean())
                self.std_pcr = max(0.05, float(s.std(ddof=0)))
        if target_col in df.columns and len(set(df[target_col].tolist())) >= 2:
            self.model.fit(X, df[target_col].astype(int).to_numpy())
            self.fitted = True
        return self

    @staticmethod
    def detect_cusum_changepoint(series: pd.Series, threshold_sigma: float = 2.5) -> tuple[bool, float]:
        """One-sided/two-sided CUSUM shift & rolling z-score check."""
        vals = pd.to_numeric(series, errors="coerce").dropna().to_numpy()
        if len(vals) < 6:
            return False, 0.0
        mu = float(np.mean(vals[:-1]))
        sig = max(1e-6, float(np.std(vals[:-1])))
        z = (float(vals[-1]) - mu) / sig
        centered = (vals - mu) / sig
        s_pos = 0.0
        s_neg = 0.0
        for x in centered[-5:]:
            s_pos = max(0.0, s_pos + x - 0.5)
            s_neg = max(0.0, s_neg - x - 0.5)
        return (abs(z) >= threshold_sigma or max(s_pos, s_neg) >= threshold_sigma), round(z, 4)

    def predict(
        self,
        row_features: dict[str, Optional[float]],
        *,
        pcr_history: Optional[pd.Series] = None,
    ) -> PositioningForecast:
        pcr_val = row_features.get("pcr_oi")
        cp_flag, zscore = (
            self.detect_cusum_changepoint(pcr_history)
            if pcr_history is not None
            else (False, ((float(pcr_val) - self.mean_pcr) / self.std_pcr if pcr_val is not None else 0.0))
        )
        prob_shift = min(0.95, max(0.05, 0.5 + 0.15 * abs(zscore)))
        if self.fitted:
            X = np.array([[float(row_features.get(c) or 0.0) for c in self.POSITION_FEATURES]])
            probs = self.model.predict_proba(X)[0]
            prob_shift = float(probs[-1])

        if zscore >= 1.5:
            reg = "ACCUMULATION"
        elif zscore <= -1.5:
            reg = "UNWINDING"
        else:
            reg = "STABLE"
        return PositioningForecast(
            oi_shift_probability=round(prob_shift, 4),
            predicted_regime=reg,  # type: ignore[arg-type]
            cusum_changepoint_detected=cp_flag,
            anomaly_zscore=round(zscore, 4),
        )

    def get_metadata(self) -> dict[str, object]:
        return ModelMetadata(
            model_name="PositioningPredictor",
            training_status="FITTED" if self.fitted else "HEURISTIC_FALLBACK",
            sample_count=self._fit_sample_count,
            training_period=self._training_period,
            feature_schema_version="positioning-v1",
            model_version="lgbm-cusum-positioning-v1" if self.fitted else None,
            calibration_status="UNVERIFIED",
            using_fallback=not self.fitted,
            notes=(
                "Supervised OI shift classifier not fitted; using CUSUM/z-score heuristic."
                if not self.fitted
                else None
            ),
        ).to_dict()
