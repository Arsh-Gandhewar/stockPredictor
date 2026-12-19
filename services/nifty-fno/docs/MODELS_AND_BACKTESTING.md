# Quantitative Analytics, ML Pipeline & Backtesting Design

## 1. Point-in-Time & Zero Lookahead Contract

- Every record carries IST-normalized `event_time` and `known_at` (`src/nifty_fno/models/time_contracts.py`).
- Feature generation filters strictly to `known_at <= decision_time`. Verified via deletion-invariance tests in `tests/test_phase3_analytics.py`: deleting or mutating all bars after `decision_time` leaves every computed feature mathematically identical.
- Multi-horizon training (`src/nifty_fno/ml/horizons.py`) covers **9 independent pipelines** (`1m`, `5m`, `15m`, `30m`, `60m`, `intraday`, `1d`, `3d`, `7d`) split strictly chronologically using `PurgedWalkForwardSplitter` (with embargo & separate final holdout), never random shuffles.

---

## 2. Analytical Engines (`src/nifty_fno/analytics/`)

- **Black-76 & BSM Pricing (`greeks_pricing.py`):** Computes theoretical price, Delta, Gamma, Theta/day, Vega/1%, Rho/1%, log-moneyness, Brent root-finding IV solver, scenario shock grids, and theoretical-vs-market bid/ask benchmark.
- **Technical Indicators (`technicals.py`):** EMA 9/20/50/100/200, SMA, VWAP, RSI(14), MACD, StochRSI, ROC, ATR/ATR%, Bollinger Bands, Close-to-Close / Parkinson / Garman-Klass / Yang-Zhang Realized Volatility, Relative Volume, OBV price-volume divergence, PDH/PDL, ORB levels, S/R levels, breakout/false-breakout flags, and multi-timeframe alignment.
- **Options Chain Microstructure (`options_chain.py`):** ATM straddle identification, OI buildup/unwinding classification combining price + OI + volume, PCR (OI & volume), Max Pain, Delta/Gamma-weighted OI proxies, OTM IV skew (`PE - CE`), and nearest-vs-next expiry term structure.
- **Causal Normalization & Drift (`features.py`):** `CausalFeatureScaler` fits only on the training fold and monitors live Population Stability Index (`PSI`) drift.

---

## 3. Specialized Ensemble Models (`src/nifty_fno/ml/`)

- **Model A (`model_direction.py`):** Logistic Regression, Random Forest, XGBoost, and LightGBM 3-class directional predictors (Up / Flat / Down), benchmarked against naive no-trade and repeat-yesterday baselines.
- **Model B (`model_positioning.py`):** LightGBM + XGBoost + CUSUM change-point detector forecasting CE/PE unwinding & strike support/resistance transitions.
- **Model C (`model_volatility.py`):** `GARCH(1,1)` and `EGARCH(1,1)` (`arch`), OLS `HAR-RV` (`statsmodels`), and LightGBM P10/P50/P90 quantile regressors predicting realized volatility, range, expansion/contraction, and tail-move risk.
- **Model D (`model_premium.py`):** Option premium & expected % return regressor combining underlying forecast, IV, Greeks, spread, liquidity, and DTE.
- **Model E (`model_regime.py`):** Gaussian HMM (`hmmlearn`) + KMeans + LightGBM classifier labeling `BULLISH_TRENDING`, `BEARISH_TRENDING`, `SIDEWAYS`, `HIGH_VOLATILITY`, `LOW_VOLATILITY`, or `TRANSITIONING`.
- **Model F (`model_news.py`):** Optional FinBERT classifier (`transformers`) with explicit `financial_lexicon_v1` fallback when local HuggingFace weights are unavailable; strictly excludes any text published after `decision_time` (`max_article_time` guardrail).
- **Model G (`model_ensemble.py`):** Chronologically trained stacking meta-learner + out-of-fold Isotonic probability calibrator, tracked to MLflow (`sqlite:///./data/mlflow.db`) with champion promotion gate and automatic `suspected_leakage` alert whenever directional accuracy exceeds `60%` or `calibration_degraded` forces `NO_TRADE`.

---

## 4. Signal Selection, Backtesting & Paper Risk Controls

- **Fail-Closed Signals (`src/nifty_fno/signals/engine.py`):** Refuses to emit `BUY_CE` / `BUY_PE` and returns `NO_TRADE` if quotes are stale, liquidity/OI is below threshold, bid-ask spread exceeds cap, calibration has degraded, or net expected return after dated NSE/SEBI charges (`costs_calculator.py`) is non-positive.
- **Conservative Replay Backtester (`src/nifty_fno/backtest/engine.py`):** Enters at executable **Ask**, exits at **Bid**, breaks intrabar Stop-Loss vs Target conflicts conservatively in favor of Stop-Loss, applies dated brokerage/STT/exchange/stamp/GST schedules + spread slippage, and reports 95% Wilson confidence intervals plus slices by `horizon`, `regime`, `rule_period`, and `expiry`.
- **Paper Trading Ledger (`src/nifty_fno/paper/ledger.py`):** Automatically bounds contract lots by Stop-Loss budget AND 3% & 5% gap stress limits (`max_lots = min(lots_by_risk, lots_by_cap, lots_by_3pct_gap, lots_by_5pct_gap)`), enforces daily loss limits, and halts immediately on `kill_switch`.

---

## 5. Phase 3 Daily F&O PIT Dataset (`daily-fno-v1`, Python-Only)

- Built in `src/nifty_fno/ml/daily_fno_dataset.py` with **24 curated features** (`<= 25` cap): 6 price structure, 3 futures microstructure, 3 options-chain microstructure, 3 India VIX, 3 flows/participant OI, 3 calendar (`DTE`, expiry day, macro event within 48h), and 3 overnight global cues (`^GSPC`, `INR=X`, `BZ=F`).
- Strict PIT timing: decision time is `08:45 IST` on `D+1` after day `D` EOD releases (`18:30–19:00 IST`) and US close; entry is **`OPEN[D+1]`**, label is **`CLOSE[D+k] / OPEN[D+1] - 1`**. No forward-fill beyond 1 trading day (`ffill(limit=1)`); missing entries remain `NaN` with explicit `*_missing` indicator columns.
- Exported Parquet + JSON manifest (`date_start`, `date_end`, `row_count`, `missing_pct_by_col`, `source_hashes`, `coverage_notes`) to `data/parquet/daily_fno_v1/` and walk-forward comparison to `docs/daily_fno_eval_report.json`.
- **TS/Vercel parity:** Daily F&O models are marked `python_only: true` (`UNAVAILABLE` on serverless TS when Python backend is unreachable).
- **2021-12-20 -> 2026-12-18 (1,235 sessions) empirical result:** `price_only`, `price_plus_fno`, and `price_plus_fno_plus_patterns` all scored **`NO_SKILL`** (`BSS < -0.13` across `1d`/`3d`/`7d`; NSE F&O bhavcopy, FII/DII, and participant OI archives were not cached locally, leaving those columns `NaN` until supplied).
