# NIFTY 50 Options & F&O Quantitative Decision-Support Platform (`services/nifty-fno`)

Institutional read-only analytics, multi-horizon probability forecasting, option-chain microstructure, conservative backtesting, and paper-trading simulation for **NIFTY 50 Index Derivatives (CE/PE & Futures)**.

> **Execution Restriction:** This service never implements automatic real order placement, modification, or cancellation (`place_order` / `modify_order` / `cancel_order` are explicitly prohibited). Every generated option signal enforces fail-closed checks (`NO_TRADE` when data is stale, bid/ask spreads are excessive, net expected return after dated charges is non-positive, or model calibration degrades).

---

## Verified NSE & SEBI Domain Rules (As of 2026-12-16)

All market rules live in dated YAML configurations under `config/rules/` (never hardcoded):

| Rule | Value / Effective Rule | Verified Reference |
| --- | --- | --- |
| Contract Lot Size | `65` units (`NIFTY`) | `NSE/FAOP/70616` (`config/rules/market_lot_sizes.yaml`) |
| Weekly / Monthly Expiry | Weekly every **Tuesday**; Monthly last Tuesday (Thursday before `2025-09-01`), shifted to preceding trading day on NSE holidays | `NSE/FAOP/68747`, `NSE/FAOP/71777` (`config/rules/expiry_and_sessions.yaml`, `nse_holidays.yaml`) |
| Securities Transaction Tax (STT) | Since `2026-04-01`: Futures sell `0.05%`, Options sell premium `0.15%`, exercised options `0.125%` (`Finance Act 2026`) | `config/rules/charges_schedule.yaml` |
| Closing Session Rules | Since `2026-12-07`: Expiring index derivatives stop at `15:30 IST`; non-expiring close `15:45 IST`; settlement on `15:00–15:30` constituent VWAP | `config/rules/expiry_and_sessions.yaml` |

---

## Architecture Overview

- **Backend API (`services/nifty-fno/`):** Python 3.12+, FastAPI, Pydantic v2, SQLAlchemy 2.0, PostgreSQL/TimescaleDB (SQLite fallback when Docker/Postgres is unavailable), Redis (in-memory TTL fallback), Parquet (`pyarrow`), MLflow (`sqlite:///./data/mlflow.db`).
- **ML & Quant Stack:** NumPy, Pandas, SciPy (Black-76/BSM Greeks + Brent IV solver), Scikit-Learn (Isotonic Calibration, Logistic Regression, Random Forest), LightGBM, XGBoost, `statsmodels` (HAR-RV), `arch` (`GARCH(1,1)` / `EGARCH(1,1)`), `hmmlearn` (Gaussian HMM regimes), optional FinBERT / lexicon fallback.
- **Frontend (`apps/web/src/app/fno/*`):** 9 dedicated pages in Next.js 15 + TypeScript + Tailwind CSS + TradingView `lightweight-charts` + Recharts + WebSocket `/ws/live`.

---

## Quick Start (Local Demo / Research Mode)

```powershell
# 1. Configure environment (never commit real secrets)
cd services\nifty-fno
copy .env.example .env

# 2. Install editable package and run full test suite (runs cleanly with zero broker credentials)
python -m pip install -e . --no-deps --no-build-isolation
python -m pytest -v

# 3. Start FastAPI backend on port 8000 (DEMO_MODE=true by default)
$env:DEMO_MODE = "true"
python -m uvicorn nifty_fno.api.main:app --host 127.0.0.1 --port 8000

# 4. In another terminal, start the Next.js frontend
cd ..\..\apps\web
npm run dev
# Visit http://localhost:3000/fno
```

### Optional PostgreSQL + TimescaleDB + Redis Stack

If Docker Compose is installed in your environment:

```bash
cd services/nifty-fno
docker compose up -d
# Apply hypertable DDL in db/timescaledb.sql on PostgreSQL startup via mounted initdb script
```

---

## Documentation Index

- [API & Database Reference](docs/ARCHITECTURE_API_DB.md)
- [ML Models, Feature Engineering & Backtesting](docs/MODELS_AND_BACKTESTING.md)
- [Root Implementation Status](../../IMPLEMENTATION_STATUS.md)
