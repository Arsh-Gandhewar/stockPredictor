"""AI & ML forecasting package: Models A-G across 9 independent horizons + MLflow registry."""

from nifty_fno.ml.horizons import (
    HORIZON_CONFIGS,
    HORIZONS,
    HorizonSpec,
    build_horizon_dataset,
    purged_walk_forward_splits,
)
from nifty_fno.ml.model_direction import (
    BaselineRepeatYesterday,
    DirectionForecast,
    DirectionPredictor,
    NoTradeBaseline,
)
from nifty_fno.ml.model_ensemble import (
    CalibrationMetrics,
    EnsemblePipeline,
    compute_calibration_metrics,
)
from nifty_fno.ml.model_news import FinancialNewsAnalyzer, NewsAnalysisOutput
from nifty_fno.ml.model_positioning import PositioningForecast, PositioningPredictor
from nifty_fno.ml.model_premium import OptionPremiumForecast, OptionPremiumPredictor
from nifty_fno.ml.model_regime import MarketRegimeClassifier, RegimeForecast
from nifty_fno.ml.model_volatility import VolatilityForecast, VolatilityForecaster

__all__ = [
    "BaselineRepeatYesterday",
    "CalibrationMetrics",
    "DirectionForecast",
    "DirectionPredictor",
    "EnsemblePipeline",
    "FinancialNewsAnalyzer",
    "HORIZONS",
    "HORIZON_CONFIGS",
    "HorizonSpec",
    "MarketRegimeClassifier",
    "NewsAnalysisOutput",
    "NoTradeBaseline",
    "OptionPremiumForecast",
    "OptionPremiumPredictor",
    "PositioningForecast",
    "PositioningPredictor",
    "RegimeForecast",
    "VolatilityForecast",
    "VolatilityForecaster",
    "build_horizon_dataset",
    "compute_calibration_metrics",
    "purged_walk_forward_splits",
]
