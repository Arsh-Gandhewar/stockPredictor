"""Quantitative analytics engines: Greeks/Pricing, Technicals, Option Chain, Breadth & Features."""

from nifty_fno.analytics.breadth import BreadthMetrics, compute_market_breadth
from nifty_fno.analytics.chart_patterns import (
    CHART_PATTERN_FEATURE_NAMES,
    DetectedChartPattern,
    compute_chart_pattern_features,
    summarize_active_chart_patterns,
)
from nifty_fno.analytics.features import (
    FEATURE_VERSION,
    CausalFeatureScaler,
    FeatureBuildResult,
    build_feature_vector,
    compute_feature_drift_psi,
    verify_deletion_invariance,
)
from nifty_fno.analytics.greeks_pricing import (
    OptionGreeksResult,
    ScenarioPoint,
    benchmark_theoretical_vs_market,
    black76_greeks,
    bsm_greeks,
    compute_dte_years,
    compute_option_scenarios,
    solve_implied_volatility,
)
from nifty_fno.analytics.options_chain import (
    OptionChainAnalytics,
    analyze_option_chain,
)
from nifty_fno.analytics.technicals import (
    compute_range_volatility_estimators,
    compute_technical_indicators,
)

__all__ = [
    "BreadthMetrics",
    "CHART_PATTERN_FEATURE_NAMES",
    "CausalFeatureScaler",
    "DetectedChartPattern",
    "FEATURE_VERSION",
    "FeatureBuildResult",
    "OptionChainAnalytics",
    "OptionGreeksResult",
    "ScenarioPoint",
    "analyze_option_chain",
    "benchmark_theoretical_vs_market",
    "black76_greeks",
    "bsm_greeks",
    "build_feature_vector",
    "compute_chart_pattern_features",
    "compute_dte_years",
    "compute_feature_drift_psi",
    "compute_market_breadth",
    "compute_option_scenarios",
    "compute_range_volatility_estimators",
    "compute_technical_indicators",
    "solve_implied_volatility",
    "summarize_active_chart_patterns",
    "verify_deletion_invariance",
]
