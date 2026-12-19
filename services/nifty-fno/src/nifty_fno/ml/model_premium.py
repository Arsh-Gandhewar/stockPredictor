"""Model D: Option Premium & Barrier-Hit Predictor anchored on Greeks + verified historical option paths."""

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


@dataclass(frozen=True)
class BarrierHitEstimate:
    """Contract-level option premium quantiles and barrier-hit probabilities."""

    available: bool
    p_t1: Optional[float]
    p_sl: Optional[float]
    p_timeout: Optional[float]
    p10_premium: Optional[float]
    p50_premium: Optional[float]
    p90_premium: Optional[float]
    benchmark_greeks_premium: float
    source: str
    timeout_exit_premium: Optional[float] = None
    ev_lower_bound_inr: Optional[float] = None
    prob_std_error: Optional[float] = None
    reason: Optional[str] = None


class OptionPremiumPredictor:
    """
    Separates pure Taylor-Greeks theoretical pricing from ML residual premium forecasting
    and barrier-hit estimation (p_t1, p_sl, p_timeout). Without verified historical option
    paths, barrier estimation explicitly reports unavailable and fails closed.
    """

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
    BARRIER_CLASS_MAP = {"SL": 0, "TIMEOUT": 1, "T1": 2}

    def __init__(self, random_state: int = 42, min_barrier_samples: int = 100) -> None:
        self.random_state = random_state
        self.min_barrier_samples = min_barrier_samples
        self.reg = lgb.LGBMRegressor(
            n_estimators=60, max_depth=3, learning_rate=0.05, random_state=random_state, verbose=-1
        )
        self.barrier_clf = lgb.LGBMClassifier(
            n_estimators=60, max_depth=3, learning_rate=0.05, num_leaves=7, random_state=random_state, verbose=-1
        )
        self.fitted = False
        self.barrier_fitted = False
        self._fit_sample_count: int = 0
        self._barrier_sample_count: int = 0
        self._training_period: Optional[str] = None
        self._barrier_training_period: Optional[str] = None
        self._residual_q10: float = 0.0
        self._residual_q50: float = 0.0
        self._residual_q90: float = 0.0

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
            preds = self.reg.predict(X)
            resid = y - preds
            self._residual_q10 = float(np.quantile(resid, 0.10))
            self._residual_q50 = float(np.quantile(resid, 0.50))
            self._residual_q90 = float(np.quantile(resid, 0.90))
            self.fitted = True
            self._fit_sample_count = int(len(train_df))
            if "event_time" in train_df.columns and len(train_df) > 0:
                self._training_period = f"{train_df['event_time'].iloc[0]} -> {train_df['event_time'].iloc[-1]}"
        return self

    def fit_barrier_model(self, train_df: pd.DataFrame) -> "OptionPremiumPredictor":
        """Fit barrier-hit classifier on verified historical option-path outcomes (SL / TIMEOUT / T1)."""
        avail = [c for c in self.FEATURE_COLS if c in train_df.columns]
        if (
            len(avail) == len(self.FEATURE_COLS)
            and "barrier_outcome" in train_df.columns
            and len(train_df) >= self.min_barrier_samples
        ):
            mapped = train_df["barrier_outcome"].map(self.BARRIER_CLASS_MAP)
            clean = train_df.loc[mapped.notna()].copy()
            y = mapped.loc[mapped.notna()].astype(int).to_numpy()
            if len(clean) >= self.min_barrier_samples and len(np.unique(y)) == 3:
                X = clean[self.FEATURE_COLS].astype(float).fillna(0.0).to_numpy()
                self.barrier_clf.fit(X, y)
                self.barrier_fitted = True
                self._barrier_sample_count = int(len(clean))
                if "event_time" in clean.columns:
                    self._barrier_training_period = f"{clean['event_time'].iloc[0]} -> {clean['event_time'].iloc[-1]}"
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

    def estimate_barrier_and_quantiles(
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
    ) -> BarrierHitEstimate:
        """
        Return P10/P50/P90 premium quantiles and barrier-hit probabilities vs pure Greeks benchmark.
        Fails closed (`available=False`) whenever verified historical option paths are absent.
        """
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
        if not self.barrier_fitted:
            return BarrierHitEstimate(
                available=False,
                p_t1=None,
                p_sl=None,
                p_timeout=None,
                p10_premium=None,
                p50_premium=None,
                p90_premium=None,
                benchmark_greeks_premium=round(greek_px, 2),
                source="unavailable_no_verified_option_paths",
                reason="Barrier-hit estimator unavailable: insufficient verified historical option path history.",
            )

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
        probs = self.barrier_clf.predict_proba(X)[0]
        p_sl = float(probs[0])
        p_timeout = float(probs[1])
        p_t1 = float(probs[2])
        if self.fitted:
            pred_ret = float(self.reg.predict(X)[0])
            p10 = max(0.05, current_premium * (1.0 + pred_ret + self._residual_q10))
            p50 = max(0.05, 0.5 * greek_px + 0.5 * current_premium * (1.0 + pred_ret + self._residual_q50))
            p90 = max(p50, current_premium * (1.0 + pred_ret + self._residual_q90))
            src = "ml_option_path_plus_greeks"
        else:
            p10 = None
            p50 = greek_px
            p90 = None
            src = "ml_barrier_only_greeks_anchor"
        return BarrierHitEstimate(
            available=True,
            p_t1=round(p_t1, 4),
            p_sl=round(p_sl, 4),
            p_timeout=round(p_timeout, 4),
            p10_premium=round(p10, 2) if p10 is not None else None,
            p50_premium=round(p50, 2) if p50 is not None else None,
            p90_premium=round(p90, 2) if p90 is not None else None,
            benchmark_greeks_premium=round(greek_px, 2),
            timeout_exit_premium=round(p50, 2) if p50 is not None else None,
            source=src,
        )

    def get_metadata(self) -> dict[str, object]:
        meta = ModelMetadata(
            model_name="OptionPremiumPredictor",
            training_status="FITTED" if (self.fitted and self.barrier_fitted) else ("PARTIALLY_FITTED" if (self.fitted or self.barrier_fitted) else "HEURISTIC_FALLBACK"),
            sample_count=self._fit_sample_count,
            training_period=self._training_period,
            feature_schema_version="option-premium-v2",
            model_version="lgbm-plus-greek-taylor-v2" if self.fitted else None,
            calibration_status="UNVERIFIED",
            using_fallback=not self.barrier_fitted,
            notes=(
                "Barrier-hit estimator unavailable (requires verified historical option paths); pure Taylor-Greek anchor is benchmark-only."
                if not self.barrier_fitted
                else None
            ),
        ).to_dict()
        meta["barrier_estimator_available"] = self.barrier_fitted
        meta["barrier_sample_count"] = self._barrier_sample_count
        meta["barrier_training_period"] = self._barrier_training_period
        return meta
