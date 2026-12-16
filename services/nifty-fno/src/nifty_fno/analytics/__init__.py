"""Quantitative analytics engines: Greeks/Pricing, Technicals, Option Chain, Breadth & Features."""

from nifty_fno.analytics.breadth import BreadthMetrics, compute_market_breadth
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
    "CausalFeatureScaler",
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
    "compute_dte_years",
    "compute_feature_drift_psi",
    "compute_market_breadth",
    "compute_option_scenarios",
    "compute_range_volatility_estimators",
    "compute_technical_indicators",
    "solve_implied_volatility",
    "verify_deletion_invariance",
]
