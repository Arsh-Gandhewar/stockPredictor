# NIFTY 50 F&O Research & Paper-Trading Platform — Specification

> **Status:** Approved & Active  
> **Specification Locked:** 2026-12-16  
> **Service Workspace:** `services/nifty-fno/` (decoupled from existing equity `apps/api` and `apps/web`)  
> **Configured Read-Only Broker:** Groww Trade API (`api.groww.in/v1`) — strictly market data, **zero order placement**

---

## Standing Rules

- Read `docs/SPEC.md` before any task. Build only the phase I ask for.
- Never write code that places, changes or cancels a real order.
- Never invent data, results or API behaviour. Synthetic data is for tests only, clearly labelled.
- No look-ahead: features may use only data with `known_at <= decision_time`.
- Check broker APIs and NSE/SEBI rules in current official docs. Record URL and date.
- Lot size, expiries, holidays, session times and charges go in dated config, not code.
- Keys stay in `.env` (gitignored). Never print, log or commit them.
- Never weaken or delete a test to make it pass.
- Report failures and poor results plainly.

---

## GOAL

At **8:45 am IST** each trading day, forecast:
1. Nifty futures open-to-close move (`09:15 IST` simulated entry + slippage to session close / expiry settlement): probability of **up / flat / down** (`flat` = magnitude too small to cover round-trip costs + slippage).
2. Expected range and volatility, compared with implied volatility.

Say **"no trade"** unless expected edge after costs is positive. **Paper-trade futures only in v1.**

---

## STACK

Python 3.12, PostgreSQL + TimescaleDB in Docker (`docker-compose.yml`, plus SQLite local fallback for credential-free/Docker-free unit tests), FastAPI, `pandas`, `scikit-learn`, `lightgbm`, `arch`, `pytest`, `streamlit`.

---

## DATA

- NSE daily cash and F&O bhavcopy, India VIX, point-in-time Nifty constituents and weights, FII/DII flows, participant-wise OI, US indices, GIFT Nifty (if available), Brent, USD/INR, event calendar (RBI, Budget, Fed, CPI, major results).
- A **Groww** read-only market-data adapter, plus a **Replay** adapter that works without credentials.
- Store `event_time` and `known_at` on every record (timezone-aware UTC / `Asia/Kolkata`).
- Record each source's terms and what is unavailable (stored in `services/nifty-fno/config/rules/sources_registry.yaml`).

---

## MARKET RULES (Verified `2026-12-16` — Maintained in Dated Config)

1. **Lot Size & Expiry Schedule (`nseindia.com`):**
   - NIFTY lot size = `65` (NSE Circular `NSE/FAOP/70616`, `2025-10-03`, effective Jan 2026 contract series; dated historical lot sizes kept in `config/rules/market_lot_sizes.yaml`).
   - Weekly & monthly expiry = **Tuesday** (`NSE/FAOP/68747`, `2025-06-25` & `NSE/FAOP/68685`; **Thursday** prior to Sept 2025); trading holidays move expiry to the preceding trading day (`NSE/FAOP/71777` & `NSE/CMTR/71775` for 2026).
2. **Securities Transaction Tax (STT) (`Finance Act / Union Budget 2026`):**
   - Since **1 April 2026**: futures `0.05%` sell side (up from `0.02%`), option premium `0.15%` sell side (up from `0.10%`), option exercise `0.15%`. Dated historical rates maintained in `config/rules/charges_schedule.yaml`.
3. **Market Timings & VWAP Expiry Settlement (`sebi.gov.in`):**
   - Since **7 December 2026** (SEBI Circular `HO/47/11/11(3)2025-MRD-POD2/I/23843/2026`, `2026-10-15`): expiring index derivatives stop trading at **3:30 pm IST**, non-expiring index & stock F&O trade until **3:45 pm IST** (cash CAS `3:30–3:40 pm IST`); expiring index contracts settle on constituents' **3:00–3:30 pm IST VWAP**.

---

## FEATURES

Implied volatility and Greeks (**Black-76**), skew, term structure, IV percentile, implied minus realised volatility, OI change, futures basis, PCR and max pain (ablation-tested), trend, momentum, breadth, heavyweight contribution, flows, global cues, event and expiry flags, trend/volatility regime.

---

## MODELS

Baselines first (`no trade`, `repeat yesterday`, `logistic regression`). Then **LightGBM** for direction and **HAR / GARCH** (`arch`) for volatility using range-based estimates. Calibrate probabilities on a separate validation window.

---

## EVALUATION

Walk-forward with purging; hold out the latest **12 months** until the end. Include all charges by date, plus slippage. Report net P&L, expectancy, drawdown, hit rate, Brier score, and calibration by **year, regime, and rule period**. Treat a hit rate above **60%** as a suspected bug (potential lookahead/leakage).

---

## PHASES AND "DONE WHEN"

- **Phase 0:** Skeleton, config, replay adapter: tests run with no credentials.
- **Phase 1:** Data loaders and a 1-minute option chain recorder for later intraday work: report shows gaps and duplicates.
- **Phase 2:** Features: deleting data after decision time leaves features unchanged.
- **Phase 3:** Backtester: charges and P&L match hand-calculated trades.
- **Phase 4:** Models: report compares all with baselines, even if none wins.
- **Phase 5:** Paper ledger, position sizing, daily loss limit, 3% and 5% gap tests, kill switch: tests prove limits block trades.
- **Phase 6:** Dashboard (`Streamlit`: probabilities, range, drivers, data freshness, P&L, calibration) and forecast logging that switches to `"no trade"` if calibration degrades: browser check passes.
- **Phase 7:** News: an LLM tags headlines by event and sentiment, never predicts prices. Evaluate only on headlines collected from now on, because it may already know what followed older ones.
