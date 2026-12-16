"""Read-only market data adapters (Replay, Demo, Groww, Upstox, DhanHQ, Kite, Licensed NSE)."""

from nifty_fno.adapters.base import AdapterError, MarketDataAdapter
from nifty_fno.adapters.demo_adapter import DemoMarketDataAdapter
from nifty_fno.adapters.dhanhq_adapter import DhanHQReadOnlyAdapter
from nifty_fno.adapters.factory import create_market_adapter
from nifty_fno.adapters.groww_adapter import GrowwReadOnlyAdapter
from nifty_fno.adapters.kite_adapter import KiteReadOnlyAdapter
from nifty_fno.adapters.licensed_nse_adapter import LicensedNseFeedAdapter
from nifty_fno.adapters.replay_adapter import ReplayAdapter
from nifty_fno.adapters.upstox_adapter import UpstoxReadOnlyAdapter

__all__ = [
    "AdapterError",
    "DemoMarketDataAdapter",
    "DhanHQReadOnlyAdapter",
    "GrowwReadOnlyAdapter",
    "KiteReadOnlyAdapter",
    "LicensedNseFeedAdapter",
    "MarketDataAdapter",
    "ReplayAdapter",
    "UpstoxReadOnlyAdapter",
    "create_market_adapter",
]
