"""AI & ML forecasting package: Models A-G across 9 independent horizons + MLflow registry."""

from nifty_fno.ml.evaluation import (
    EvalProtocol,
    ModelMetadata,
    TemporalLeakageError,
    check_feature_leakage_canary,
    climatology_probs,
    evaluate_oos_predictions,
    evaluate_promotion_decision,
    expanding_walk_forward_folds,
    load_eval_protocol,
    moving_block_bootstrap_bss,
    multiclass_brier_sum,
    non_flat_binary_metrics,
    per_class_ece,
    verify_temporal_order,
)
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
from nifty_fno.ml.model_premium import BarrierHitEstimate, OptionPremiumForecast, OptionPremiumPredictor
from nifty_fno.ml.model_regime import MarketRegimeClassifier, RegimeForecast
from nifty_fno.ml.model_volatility import VolatilityForecast, VolatilityForecaster
from nifty_fno.ml.targets import (
    TargetEvalResult,
    build_realized_range_target,
    build_tradeable_move_labels,
    build_triple_barrier_labels,
    estimate_option_breakeven_return,
    evaluate_alternative_targets,
)
from nifty_fno.ml.short_term_trainer import (
    SHORT_TERM_FEATURES,
    SHORT_TERM_HORIZONS,
    SHORT_TERM_SCHEMA_HASH,
    compute_intraday_short_term_features,
    fetch_yahoo_nifty_intraday,
    predict_from_horizon_artifact,
    train_and_export_short_term_bundle,
    train_short_term_horizon,
)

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
    "SHORT_TERM_FEATURES",
    "SHORT_TERM_HORIZONS",
    "SHORT_TERM_SCHEMA_HASH",
    "VolatilityForecast",
    "VolatilityForecaster",
    "build_horizon_dataset",
    "compute_calibration_metrics",
    "compute_intraday_short_term_features",
    "fetch_yahoo_nifty_intraday",
    "predict_from_horizon_artifact",
    "purged_walk_forward_splits",
    "train_and_export_short_term_bundle",
    "train_short_term_horizon",
]
