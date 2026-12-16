# API, Adapter & Database Architecture

## 1. REST & WebSocket Endpoints (`src/nifty_fno/api/main.py`)

All endpoints return explicit `data_mode` (`LIVE`, `REPLAY`, or `DEMO`) and never mislabel synthetic/replay frames as live exchange quotes.

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/health` | `GET` | Service readiness, provider mode, DB & cache health |
| `/api/v1/sources` | `GET` | Official source terms, URLs, and available/unavailable dataset matrix |
| `/api/events` | `GET` | Upcoming verified macro & market-moving event windows (`RBI`, `FOMC`, `CPI`, `Budget`) |
| `/api/market/overview` | `GET` | Spot, Futures basis, VIX, GIFT NIFTY status, regime, breadth & 5m candles |
| `/api/market/nifty` | `GET` | NIFTY underlying spot, futures, lot size, expiry & candles |
| `/api/market/breadth` | `GET` | Advancing/declining counts, A/D ratio, heavyweight contributions & `% > EMA20/VWAP` |
| `/api/options/chain` | `GET` | Strike ladder, CE/PE LTP, Bid/Ask, IV, Greeks, OI/dOI, ATM straddle, PCR & Max Pain (filters: `expiry`, `moneyness`, `strike_window`) |
| `/api/options/greeks` | `GET` | Black-76 Greeks, market quote mispricing basis, and spot/IV/time scenario table |
| `/api/options/volatility` | `GET` | India VIX, ATM IV, OTM skew, PCR, Range RVs vs GARCH/EGARCH/HAR-RV/LGBM quantiles & OI bar data |
| `/api/predictions` & `/api/predictions/{horizon}` | `GET` | Multi-horizon probabilistic forecasts (`1m`, `5m`, `15m`, `30m`, `60m`, `intraday`, `1d`, `3d`, `7d`) |
| `/api/signals` & `/api/signals/{signal_id}` | `GET` | Executable CE/PE signals or fail-closed `NO_TRADE` decisions with explicit invalidation rules |
| `/api/technicals` | `GET` | OHLC candles with EMA 9/20/50/100/200, VWAP, RSI, MACD, StochRSI, BB, PDH/PDL, ORB & MTF alignment |
| `/api/backtesting/results` | `GET` | Execution-cost-adjusted replay backtest summary, Wilson CI, slices (`horizon`, `regime`, `rule_period`, `expiry`) & trade ledger |
| `/api/models/performance` | `GET` | Per-horizon Brier score, log loss, ECE, `>75%` leakage flag, calibration gate & feature PSI drift |
| `/api/system/data-health` | `GET` | Provider stream connection state, reconnects, duplicates suppressed, out-of-order events, stale quotes & unavailable feeds |
| `/api/paper/status` & `/api/paper/kill-switch` | `GET` / `POST` | Paper-trading ledger equity, daily loss limit, 3%/5% gap stress limits & emergency kill switch |
| `/ws/live` | `WS` | Real-time JSON snapshot feed (Spot, Futures, VIX, ATM Straddle, Regime, Data Health) |

---

## 2. Interchangeable Market Data Adapters (`src/nifty_fno/adapters/`)

All adapters implement read-only `MarketDataAdapter` (`base.py`) with zero order-execution methods:

- `ReplayAdapter`: Deterministic historical dataset replay requiring zero credentials.
- `DemoMarketDataAdapter`: Clearly marked `is_demo=True`, `source="DEMO_MODE_SYNTHETIC"` generator when live feeds/archives are unconfigured.
- `GrowwReadOnlyAdapter`: Targets `https://api.groww.in/v1` (Bearer token; no order endpoints).
- `UpstoxReadOnlyAdapter`: Targets `https://api.upstox.com/v2` (`/option/chain`, `/market-quote/quotes`, `/historical-candle/...`).
- `DhanHQReadOnlyAdapter`: Targets `https://api.dhan.co/v2` (`POST /optionchain`, enforcing Dhan's 3-second polling cooldown per underlying/expiry).
- `KiteReadOnlyAdapter`: Targets `https://api.kite.trade` (`Authorization: token api_key:access_token`).
- `LicensedNseFeedAdapter`: Interface stub documenting commercial NSE Data & Analytics vendor license requirements.

---

## 3. Database Schema (20 Tables — `src/nifty_fno/db/schema.py` & `timescaledb.sql`)

Every market observation stores both `event_time` (exchange timestamp, IST normalized) and `known_at` (ingestion timestamp) without overwriting historical observations:

1. `market_ticks` *(hypertable)*
2. `ohlc_candles` *(hypertable)*
3. `option_chain_snapshots` *(hypertable)*
4. `options_contracts`
5. `contract_master`
6. `futures_data` *(hypertable)*
7. `market_features` *(hypertable)*
8. `technical_indicators` *(hypertable)*
9. `volatility_features` *(hypertable)*
10. `market_breadth`
11. `news_events`
12. `economic_events`
13. `model_predictions`
14. `generated_signals`
15. `signal_outcomes`
16. `paper_trades`
17. `backtest_results`
18. `model_registry`
19. `model_performance`
20. `data_quality_logs`

Historical tick & option-chain frames can also be archived to date-partitioned Parquet via `ParquetArchiveStore` (`src/nifty_fno/storage/parquet_store.py`).
