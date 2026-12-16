"""Adapter factory choosing Replay, Demo, Groww, Upstox, DhanHQ, Kite, or Licensed NSE."""

from nifty_fno.adapters.base import MarketDataAdapter
from nifty_fno.adapters.demo_adapter import DemoMarketDataAdapter
from nifty_fno.adapters.dhanhq_adapter import DhanHQReadOnlyAdapter
from nifty_fno.adapters.groww_adapter import GrowwReadOnlyAdapter
from nifty_fno.adapters.kite_adapter import KiteReadOnlyAdapter
from nifty_fno.adapters.licensed_nse_adapter import LicensedNseFeedAdapter
from nifty_fno.adapters.replay_adapter import ReplayAdapter
from nifty_fno.adapters.upstox_adapter import UpstoxReadOnlyAdapter
from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.settings import AppSettings


def create_market_adapter(settings: AppSettings, rules: DatedRuleResolver) -> MarketDataAdapter:
    if settings.demo_mode or settings.data_provider == "demo":
        return DemoMarketDataAdapter(rules)
    if settings.data_provider == "groww":
        return GrowwReadOnlyAdapter(settings, rules)
    if settings.data_provider == "upstox":
        return UpstoxReadOnlyAdapter(settings, rules)
    if settings.data_provider == "dhanhq":
        return DhanHQReadOnlyAdapter(settings, rules)
    if settings.data_provider == "kite":
        return KiteReadOnlyAdapter(settings, rules)
    if settings.data_provider == "licensed_nse":
        return LicensedNseFeedAdapter(settings)
    return ReplayAdapter(settings.replay_data_dir, rules)
