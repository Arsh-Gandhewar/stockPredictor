"""Model D: Option Premium Predictor anchored on Greeks + ML residual estimation."""

from dataclasses import dataclass
from typing import Literal, Optional
import lightgbm as lgb
import numpy as np
import pandas as pd


from nifty_fno.ml.evaluation import ModelMetadata


@dataclass(frozen=True)
class OptionPremiumForecast:
    current_premium: float
    predicted_premium: float
    expected_return_pct: float
    lower_uncertainty_premium: float
    upper_uncertainty_premium: float
    model_used: str


class OptionPremiumPredictor:
    """Predicts future CE/PE option premium combining Taylor-Greek projection & LightGBM."""

    FEATURE_COLS = [
        "current_premium",
        "forecast_underlying_move_pts",
        "forecast_iv_shift",
        "delta",
        "gamma",
        "theta_daily",
        "vega_1pct",
        "dte_days",
        "bid_ask_spread_pct",
    ]

    def __init__(self, random_state: int = 42) -> None:
        self.reg = lgb.LGBMRegressor(
            n_estimators=60, max_depth=3, learning_rate=0.05, random_state=random_state, verbose=-1
        )
        self.fitted = False
        self._fit_sample_count: int = 0
        self._training_period: Optional[str] = None

    @staticmethod
    def _greek_taylor_estimate(
        *,
        current_premium: float,
        move_pts: float,
        iv_shift: float,
        delta: float,
        gamma: float,
        theta_daily: float,
        vega_1pct: float,
        holding_days: float,
    ) -> float:
        d_px = (
            delta * move_pts
            + 0.5 * gamma * (move_pts ** 2)
            + theta_daily * holding_days
            + vega_1pct * (iv_shift * 100.0)
        )
        return max(0.05, current_premium + d_px)

    def fit(self, train_df: pd.DataFrame) -> "OptionPremiumPredictor":
        avail = [c for c in self.FEATURE_COLS if c in train_df.columns]
        if len(avail) == len(self.FEATURE_COLS) and "target_option_return" in train_df.columns and len(train_df) >= 20:
            X = train_df[self.FEATURE_COLS].astype(float).fillna(0.0).to_numpy()
            y = train_df["target_option_return"].astype(float).to_numpy()
            self.reg.fit(X, y)
            self.fitted = True
            self._fit_sample_count = int(len(train_df))
            if "event_time" in train_df.columns and len(train_df) > 0:
                self._training_period = f"{train_df['event_time'].iloc[0]} -> {train_df['event_time'].iloc[-1]}"
        return self

    def predict(
        self,
        *,
        current_premium: float,
        forecast_underlying_move_pts: float,
        forecast_iv_shift: float,
        delta: float,
        gamma: float,
        theta_daily: float,
        vega_1pct: float,
        dte_days: float,
        holding_days: float,
        bid_ask_spread_pct: float = 0.005,
        range_uncertainty_pts: Optional[float] = None,
    ) -> OptionPremiumForecast:
        greek_px = self._greek_taylor_estimate(
            current_premium=current_premium,
            move_pts=forecast_underlying_move_pts,
            iv_shift=forecast_iv_shift,
            delta=delta,
            gamma=gamma,
            theta_daily=theta_daily,
            vega_1pct=vega_1pct,
            holding_days=holding_days,
        )
        if self.fitted:
            X = np.array(
                [
                    [
                        current_premium,
                        forecast_underlying_move_pts,
                        forecast_iv_shift,
                        delta,
                        gamma,
                        theta_daily,
                        vega_1pct,
                        dte_days,
                        bid_ask_spread_pct,
                    ]
                ]
            )
            pred_ret = float(self.reg.predict(X)[0])
            ml_px = max(0.05, current_premium * (1.0 + pred_ret))
            proj_px = 0.5 * greek_px + 0.5 * ml_px
            used = "lgbm_plus_greek_taylor"
        else:
            proj_px = greek_px
            used = "greek_taylor_anchor"

        sigma_pts = range_uncertainty_pts if range_uncertainty_pts is not None else max(25.0, abs(forecast_underlying_move_pts))
        band = abs(delta) * sigma_pts * 0.5 + current_premium * bid_ask_spread_pct
        low_px = max(0.05, proj_px - band)
        high_px = max(proj_px, proj_px + band)
        exp_ret = (proj_px - current_premium) / max(current_premium, 1e-6)
        return OptionPremiumForecast(
            current_premium=round(current_premium, 2),
            predicted_premium=round(proj_px, 2),
            expected_return_pct=round(exp_ret, 5),
            lower_uncertainty_premium=round(low_px, 2),
            upper_uncertainty_premium=round(high_px, 2),
            model_used=used,
        )

    def get_metadata(self) -> dict[str, object]:
        return ModelMetadata(
            model_name="OptionPremiumPredictor",
            training_status="FITTED" if self.fitted else "HEURISTIC_FALLBACK",
            sample_count=self._fit_sample_count,
            training_period=self._training_period,
            feature_schema_version="option-premium-v1",
            model_version="lgbm-plus-greek-taylor-v1" if self.fitted else None,
            calibration_status="UNVERIFIED",
            using_fallback=not self.fitted,
            notes=(
                "Residual ML regressor not fitted; using pure Taylor-Greek anchor only."
                if not self.fitted
                else None
            ),
        ).to_dict()
