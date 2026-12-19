"""Model C: Volatility Forecasting (GARCH, EGARCH via `arch`, HAR-RV via `statsmodels`, LGBM Quantile)."""

from dataclasses import dataclass
import math
from typing import Literal, Optional
from arch import arch_model
import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.api as sm


from nifty_fno.ml.evaluation import ModelMetadata


@dataclass(frozen=True)
class VolatilityForecast:
    garch_annual_vol: float
    egarch_annual_vol: float
    har_rv_annual_vol: float
    quantile_range_p10: float
    quantile_range_p50: float
    quantile_range_p90: float
    blended_annual_vol: float
    vol_regime_signal: Literal["EXPANSION", "CONTRACTION", "NEUTRAL"]
    tail_move_probability: float


class VolatilityForecaster:
    """Multi-model volatility & trading range forecaster combining GARCH, EGARCH, HAR-RV, and LGBM."""

    def __init__(self, annualize_days: int = 252, random_state: int = 42) -> None:
        self.annualize_days = annualize_days
        self.random_state = random_state
        self.har_params: Optional[np.ndarray] = None
        self.q10_model = lgb.LGBMRegressor(
            objective="quantile", alpha=0.10, n_estimators=50, max_depth=3, random_state=random_state, verbose=-1
        )
        self.q50_model = lgb.LGBMRegressor(
            objective="quantile", alpha=0.50, n_estimators=50, max_depth=3, random_state=random_state, verbose=-1
        )
        self.q90_model = lgb.LGBMRegressor(
            objective="quantile", alpha=0.90, n_estimators=50, max_depth=3, random_state=random_state, verbose=-1
        )
        self.quantiles_fitted = False
        self.feature_cols: list[str] = []
        self._fit_sample_count: int = 0
        self._training_period: Optional[str] = None

    def fit(self, df: pd.DataFrame) -> "VolatilityForecaster":
        """Fit HAR-RV and LightGBM Quantile models causally on training slice (zero bfill lookahead)."""
        self._fit_sample_count = int(len(df))
        if "event_time" in df.columns and len(df) > 0:
            self._training_period = f"{df['event_time'].iloc[0]} -> {df['event_time'].iloc[-1]}"
        rv_col = "rv_garman_klass" if "rv_garman_klass" in df.columns else "rv_cc"
        if rv_col in df.columns and len(df) >= 30:
            rv = pd.to_numeric(df[rv_col], errors="coerce").ffill()
            har_df = pd.DataFrame(
                {
                    "y": rv.shift(-1),
                    "rv_d": rv,
                    "rv_w": rv.rolling(5, min_periods=1).mean(),
                    "rv_m": rv.rolling(22, min_periods=1).mean(),
                }
            ).dropna()
            if len(har_df) >= 15:
                X_har = sm.add_constant(har_df[["rv_d", "rv_w", "rv_m"]], has_constant="add")
                ols = sm.OLS(har_df["y"], X_har).fit()
                self.har_params = np.asarray(ols.params, dtype=float)

        if "target_range_pct" in df.columns and len(df) >= 25:
            exclude = {"event_time", "known_at", "target_horizon", "target_return", "target_range_pct", "target_direction"}
            self.feature_cols = [
                c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])
            ]
            if self.feature_cols:
                X = df[self.feature_cols].astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()
                y_rng = df["target_range_pct"].astype(float).to_numpy()
                self.q10_model.fit(X, y_rng)
                self.q50_model.fit(X, y_rng)
                self.q90_model.fit(X, y_rng)
                self.quantiles_fitted = True
        return self

    def _fit_arch_forecast(self, returns_pct: np.ndarray, kind: Literal["Garch", "EGARCH"]) -> float:
        """Fit GARCH(1,1) or EGARCH(1,1) on percentage returns and return annualized vol."""
        if len(returns_pct) < 25 or np.std(returns_pct) < 1e-6:
            return float(np.std(returns_pct) / 100.0 * math.sqrt(self.annualize_days)) if len(returns_pct) > 1 else 0.14
        try:
            am = arch_model(returns_pct, mean="Constant", vol=kind, p=1, q=1, rescale=False)
            res = am.fit(disp="off", show_warning=False)
            fc = res.forecast(horizon=1, reindex=False)
            var_pct2 = float(fc.variance.values[-1, 0])
            daily_vol = math.sqrt(max(var_pct2, 1e-8)) / 100.0
            return float(np.clip(daily_vol * math.sqrt(self.annualize_days), 0.04, 1.2))
        except Exception:
            fallback = float(np.std(returns_pct) / 100.0 * math.sqrt(self.annualize_days))
            return float(np.clip(fallback, 0.05, 1.0))

    def predict(
        self,
        *,
        returns_history: pd.Series,
        rv_history: pd.Series,
        latest_row: pd.DataFrame,
        implied_vol: Optional[float] = None,
    ) -> VolatilityForecast:
        ret_pct = pd.to_numeric(returns_history, errors="coerce").dropna().to_numpy() * 100.0
        garch_vol = self._fit_arch_forecast(ret_pct, "Garch")
        egarch_vol = self._fit_arch_forecast(ret_pct, "EGARCH")

        rv_vals = pd.to_numeric(rv_history, errors="coerce").dropna()
        if self.har_params is not None and len(rv_vals) >= 5:
            rv_d = float(rv_vals.iloc[-1])
            rv_w = float(rv_vals.tail(5).mean())
            rv_m = float(rv_vals.tail(22).mean())
            har_vol = float(
                np.clip(
                    self.har_params[0] + self.har_params[1] * rv_d + self.har_params[2] * rv_w + self.har_params[3] * rv_m,
                    0.04,
                    1.2,
                )
            )
        else:
            har_vol = float(rv_vals.iloc[-1]) if len(rv_vals) > 0 else garch_vol

        blended = float((garch_vol + egarch_vol + har_vol) / 3.0)
        if self.quantiles_fitted and not latest_row.empty:
            X = (
                latest_row[self.feature_cols]
                .iloc[[-1]]
                .astype(float)
                .replace([np.inf, -np.inf], np.nan)
                .fillna(0.0)
                .to_numpy()
            )
            q10 = float(self.q10_model.predict(X)[0])
            q50 = float(max(q10, self.q50_model.predict(X)[0]))
            q90 = float(max(q50, self.q90_model.predict(X)[0]))
        else:
            daily_sd = blended / math.sqrt(self.annualize_days)
            q10 = round(0.5 * daily_sd, 6)
            q50 = round(1.25 * daily_sd, 6)
            q90 = round(2.2 * daily_sd, 6)

        ref_vol = implied_vol if implied_vol is not None else float(rv_vals.iloc[-1]) if len(rv_vals) > 0 else blended
        if blended > ref_vol * 1.10:
            sig = "EXPANSION"
        elif blended < ref_vol * 0.90:
            sig = "CONTRACTION"
        else:
            sig = "NEUTRAL"

        tail_prob = float(np.clip((blended / max(ref_vol, 0.05)) * 0.15, 0.02, 0.75))
        return VolatilityForecast(
            garch_annual_vol=round(garch_vol, 5),
            egarch_annual_vol=round(egarch_vol, 5),
            har_rv_annual_vol=round(har_vol, 5),
            quantile_range_p10=round(max(0.0005, q10), 6),
            quantile_range_p50=round(max(0.001, q50), 6),
            quantile_range_p90=round(max(0.0015, q90), 6),
            blended_annual_vol=round(blended, 5),
            vol_regime_signal=sig,  # type: ignore[arg-type]
            tail_move_probability=round(tail_prob, 4),
        )

    def get_metadata(self) -> dict[str, object]:
        fitted_any = self.har_params is not None or self.quantiles_fitted
        return ModelMetadata(
            model_name="VolatilityForecaster",
            training_status="FITTED" if fitted_any else "UNFITTED",
            sample_count=self._fit_sample_count,
            training_period=self._training_period,
            feature_schema_version="vol-har-garch-v1",
            model_version="har-garch-egarch-lgbmq-v1" if fitted_any else None,
            calibration_status="UNVERIFIED" if not fitted_any else "RANGE_ONLY_NO_SKILL_GATE",
            using_fallback=not (self.har_params is not None and self.quantiles_fitted),
            notes=(
                "HAR-RV/Quantiles not fitted; using GARCH/EGARCH/sample-std heuristic fallback."
                if not fitted_any
                else "Fitted causally without bfill."
            ),
        ).to_dict()
