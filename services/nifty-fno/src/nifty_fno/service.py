"""Platform Orchestrator uniting adapters, analytics, Models A-G, signals, backtest & paper ledger."""

from datetime import date, datetime, timedelta
import json
import logging
import math
from pathlib import Path
from typing import Any, Literal, Optional
import numpy as np
import pandas as pd

from nifty_fno.adapters import DemoMarketDataAdapter, ReplayAdapter, create_market_adapter
from nifty_fno.analytics import (
    analyze_option_chain,
    benchmark_theoretical_vs_market,
    black76_greeks,
    build_feature_vector,
    compute_dte_years,
    compute_feature_drift_psi,
    compute_market_breadth,
    compute_option_scenarios,
    compute_technical_indicators,
    summarize_active_chart_patterns,
)
from nifty_fno.analytics.breadth import ConstituentTickInput
from nifty_fno.analytics.pit_validation import validate_ohlcv_pit_frame
from nifty_fno.backtest import HistoricalOptionBar, OptionsBacktestEngine, SimulatedOptionSignal
from nifty_fno.calendar_rules import NSEExpiryCalendar
from nifty_fno.chat import ModelPredictionChatbot
from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.db.session import create_db_engine, init_db
from nifty_fno.recorder.chain_recorder import OptionChainRecorder
from nifty_fno.storage.parquet_store import ParquetArchiveStore
from nifty_fno.storage.prediction_log import (
    ModelIdentity,
    PredictionLogStore,
    PredictionValidationError,
    canonical_target_end_time,
    make_prediction_id,
    validate_model_identity,
)
from nifty_fno.loaders.events_loader import load_dated_macro_events
from nifty_fno.ml import (
    FinancialNewsAnalyzer,
    HORIZONS,
    HORIZON_CONFIGS,
    MarketRegimeClassifier,
    PositioningPredictor,
    SHORT_TERM_FEATURES,
    SHORT_TERM_HORIZONS,
    VolatilityForecaster,
    build_horizon_dataset,
    compute_calibration_metrics,
    compute_intraday_short_term_features,
    predict_from_horizon_artifact,
    train_and_export_short_term_bundle,
)
from nifty_fno.ml.model_direction import DirectionForecast, DirectionPredictor
from nifty_fno.models.market_records import GlobalCueRecord, OptionChainMinuteRecord
from nifty_fno.models.time_contracts import IST, ensure_ist
from nifty_fno.paper import PaperTradingLedger
from nifty_fno.settings import AppSettings
from nifty_fno.signals import GeneratedSignal, SignalEngine
from nifty_fno.storage import RedisCacheClient
from nifty_fno.stream import LiveStreamManager


class PlatformOrchestrator:
    """Modular monolithic coordinator connecting data, quant, ML, signals, paper & API layers."""

    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self.rules = DatedRuleResolver(settings.rules_dir)
        self.calendar = NSEExpiryCalendar(self.rules)
        self.engine = create_db_engine(settings.database_url)
        init_db(self.engine)

        self.cache = RedisCacheClient(settings.redis_url)
        self.adapter = create_market_adapter(settings, self.rules)
        self.is_demo = settings.demo_mode or settings.data_provider == "demo"
        self.data_mode: Literal["DEMO", "REPLAY", "LIVE"] = (
            "DEMO" if self.is_demo else ("REPLAY" if settings.data_provider == "replay" else "LIVE")
        )
        self.data_provenance: Literal["SYNTHETIC_DEMO", "REPLAY", "AUTHORIZED_HISTORICAL", "LIVE", "UNAVAILABLE"] = (
            "SYNTHETIC_DEMO" if self.is_demo else ("REPLAY" if settings.data_provider == "replay" else "LIVE")
        )
        self.stream = LiveStreamManager(provider=self.adapter.adapter_name, is_demo=self.is_demo)
        self.signal_engine = SignalEngine(rules=self.rules)
        self.paper_ledger = PaperTradingLedger(rules=self.rules)
        self.backtest_engine = OptionsBacktestEngine(rules=self.rules)
        self.news_analyzer = FinancialNewsAnalyzer(enable_finbert=False)
        self.chatbot = ModelPredictionChatbot(
            gemini_api_key=settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else None,
            gemini_model=settings.gemini_model,
            local_llm_enabled=settings.local_llm_enabled,
            local_llm_url=settings.local_llm_url,
            local_llm_model=settings.local_llm_model,
            local_llm_timeout_sec=settings.local_llm_timeout_sec,
            local_llm_keep_alive=settings.local_llm_keep_alive,
        )

        self._latest_constituent_ticks: list[ConstituentTickInput] = []
        self._candles_df = self._bootstrap_historical_candles()
        if not self.is_demo and self._candles_df.empty:
            self.data_provenance = "UNAVAILABLE"
        self._indicators_df = (
            compute_technical_indicators(self._candles_df)
            if not self._candles_df.empty
            else pd.DataFrame(columns=["event_time", "known_at", "open", "high", "low", "close", "volume"])
        )
        self._short_term_bundle: Optional[dict[str, Any]] = self._load_short_term_bundle()
        self._short_term_15m_df: Optional[pd.DataFrame] = self._load_short_term_csv("nsei_15m_train_archive.csv")
        self._short_term_60m_df: Optional[pd.DataFrame] = self._load_short_term_csv("nsei_60m_train_archive.csv")
        self._regime_clf = MarketRegimeClassifier().fit(self._indicators_df) if len(self._indicators_df) >= 20 else MarketRegimeClassifier()
        self._vol_forecaster = VolatilityForecaster().fit(self._indicators_df) if len(self._indicators_df) >= 30 else VolatilityForecaster()
        self._pos_predictor = PositioningPredictor().fit(self._indicators_df) if len(self._indicators_df) >= 20 else PositioningPredictor()
        self._dir_models: dict[str, DirectionPredictor] = self._fit_horizon_models()
        self._signal_history: dict[str, GeneratedSignal] = {}
        self._calibration_degraded_override: dict[str, bool] = {}
        self.prediction_log_db_path: Path = settings.resolved_prediction_log_db_path()
        self._prediction_log_error: Optional[str] = None
        try:
            self.prediction_log: Optional[PredictionLogStore] = PredictionLogStore(self.prediction_log_db_path)
        except Exception as exc:
            self.prediction_log = None
            self._prediction_log_error = str(exc)
            logging.getLogger(__name__).error("Failed to initialize PredictionLogStore at %s: %s", self.prediction_log_db_path, exc)

    def _trained_artifacts_dir(self) -> Path:
        return self.settings.service_root / "data" / "trained"

    def _load_short_term_bundle(self) -> Optional[dict[str, Any]]:
        for candidate in (
            self.settings.model_artifacts_dir / "short_term_bundle.json",
            self._trained_artifacts_dir() / "short_term_bundle.json",
        ):
            if candidate.exists():
                try:
                    return json.loads(candidate.read_text(encoding="utf-8"))
                except Exception:
                    return None
        return None

    def _load_short_term_csv(self, filename: str) -> Optional[pd.DataFrame]:
        for base in (self.settings.model_artifacts_dir, self._trained_artifacts_dir()):
            p = base / filename
            if p.exists():
                try:
                    df = pd.read_csv(p)
                    df["event_time"] = pd.to_datetime(df["event_time"])
                    df["known_at"] = pd.to_datetime(df["known_at"])
                    return df.sort_values("event_time").reset_index(drop=True)
                except Exception:
                    return None
        return None

    def train_short_term_models(
        self,
        *,
        fetch_live: bool = False,
        output_dir: Optional[Path] = None,
    ) -> dict[str, Any]:
        """Train and activate 15m, 30m, 60m short-term stacked ensemble models."""
        target_dir = output_dir or self.settings.model_artifacts_dir
        if fetch_live:
            bundle = train_and_export_short_term_bundle(
                output_dir=target_dir,
                mlflow_tracking_uri=self.settings.mlflow_tracking_uri,
            )
            self._short_term_15m_df = self._load_short_term_csv("nsei_15m_train_archive.csv")
            self._short_term_60m_df = self._load_short_term_csv("nsei_60m_train_archive.csv")
        else:
            if self.data_provenance == "SYNTHETIC_DEMO" and not self.is_demo:
                raise RuntimeError("SYNTHETIC_DEMO data is blocked from non-demo model training.")
            if not self.is_demo and (self._short_term_15m_df is None or self._short_term_60m_df is None):
                raise RuntimeError("Real 15m/60m historical archives are required for non-demo short-term training.")
            src_15 = self._short_term_15m_df if (not self.is_demo and self._short_term_15m_df is not None and len(self._short_term_15m_df) >= 150) else self._candles_df
            src_60 = self._short_term_60m_df if (not self.is_demo and self._short_term_60m_df is not None and len(self._short_term_60m_df) >= 150) else self._candles_df
            bundle = train_and_export_short_term_bundle(
                output_dir=target_dir,
                mlflow_tracking_uri=self.settings.mlflow_tracking_uri,
                df_15m=src_15,
                df_60m=src_60,
            )
        self._short_term_bundle = bundle
        return bundle

    def _bootstrap_historical_candles(self) -> pd.DataFrame:
        """
        Load historical archive / replay bars if present; if demo mode is active, construct a
        deterministic labelled synthetic series strictly marked DEMO_MODE_SYNTHETIC for UI/API smoke runs.
        """
        parquet_df = pd.DataFrame()
        csv_path = self.settings.replay_data_dir / "futures_ticks_1m.csv"
        rows: list[dict[str, Any]] = []
        if csv_path.exists():
            raw = pd.read_csv(csv_path)
            for _, r in raw.iterrows():
                rows.append(
                    {
                        "event_time": ensure_ist(datetime.fromisoformat(str(r["event_time"]))),
                        "known_at": ensure_ist(datetime.fromisoformat(str(r["known_at"]))),
                        "open": float(r.get("open") or r["ltp"]),
                        "high": float(r.get("high") or r["ltp"]),
                        "low": float(r.get("low") or r["ltp"]),
                        "close": float(r.get("close") or r["ltp"]),
                        "volume": int(float(r.get("volume") or 50000)),
                    }
                )
        # Gate synthetic random-walk warm-up strictly on explicit demo mode
        if len(rows) < 90 and self.is_demo:
            rng = np.random.default_rng(42)
            base_px = rows[0]["open"] if rows else 24650.0
            start_dt = (
                rows[0]["event_time"] - timedelta(days=12)
                if rows
                else datetime(2026, 12, 1, 9, 15, tzinfo=IST)
            )
            synth: list[dict[str, Any]] = []
            px = base_px
            for i in range(100):
                ev = start_dt + timedelta(minutes=15 * i)
                kn = ev + timedelta(seconds=2)
                chg = float(rng.normal(1.2, 16.0))
                op = px
                cl = op + chg
                hi = max(op, cl) + float(abs(rng.normal(6.0, 4.0)))
                lo = min(op, cl) - float(abs(rng.normal(6.0, 4.0)))
                px = cl
                synth.append(
                    {
                        "event_time": ev,
                        "known_at": kn,
                        "open": round(op, 2),
                        "high": round(hi, 2),
                        "low": round(lo, 2),
                        "close": round(cl, 2),
                        "volume": int(45000 + rng.integers(1000, 15000)),
                    }
                )
            rows = synth + rows
        if not rows:
            return pd.DataFrame(columns=["event_time", "known_at", "open", "high", "low", "close", "volume"])
        df = pd.DataFrame(rows).drop_duplicates(subset=["event_time"]).sort_values("event_time").reset_index(drop=True)
        return df if parquet_df.empty else df

    @staticmethod
    def _df_matches_bar_interval(df: pd.DataFrame, target_interval: str) -> bool:
        """Phase 28: Verify candle DataFrame median spacing matches the horizon's required bar interval."""
        if df is None or df.empty or "event_time" not in df.columns or len(df) < 3:
            return False
        diffs_min = pd.to_datetime(df["event_time"]).sort_values().diff().dt.total_seconds().dropna() / 60.0
        diffs_min = diffs_min[diffs_min > 0]
        if diffs_min.empty:
            return False
        med = float(diffs_min.median())
        bounds = {
            "1m": (0.5, 2.0),
            "5m": (3.0, 7.5),
            "15m": (10.0, 20.0),
            "30m": (22.0, 40.0),
            "60m": (45.0, 80.0),
            "1d": (720.0, 4320.0),
        }
        lo, hi = bounds.get(target_interval, (0.0, 0.0))
        return lo <= med <= hi

    def _fit_horizon_models(self) -> dict[str, DirectionPredictor]:
        models: dict[str, DirectionPredictor] = {}
        fcols = [
            "dist_ema_9",
            "dist_ema_20",
            "dist_vwap",
            "rsi_14",
            "macd_hist",
            "atr_pct",
            "bb_width",
            "rvol",
            "mtf_trend_alignment",
        ]
        min_rows = 25 if self.is_demo else 120
        for h in HORIZONS:
            spec = HORIZON_CONFIGS[h]
            if self.is_demo:
                src_df = self._indicators_df if self._df_matches_bar_interval(self._indicators_df, spec.bar_interval) else pd.DataFrame()
            elif self.settings.data_provider != "replay" and spec.bar_interval == "15m" and self._short_term_15m_df is not None and len(self._short_term_15m_df) >= min_rows and self._df_matches_bar_interval(self._short_term_15m_df, "15m"):
                src_df = compute_technical_indicators(self._short_term_15m_df)
            elif self.settings.data_provider != "replay" and spec.bar_interval == "60m" and self._short_term_60m_df is not None and len(self._short_term_60m_df) >= min_rows and self._df_matches_bar_interval(self._short_term_60m_df, "60m"):
                src_df = compute_technical_indicators(self._short_term_60m_df)
            elif self.settings.data_provider == "replay" and not self._indicators_df.empty and len(self._indicators_df) >= min_rows and self._df_matches_bar_interval(self._indicators_df, spec.bar_interval):
                src_df = self._indicators_df
            else:
                src_df = pd.DataFrame()
            if src_df.empty or len(src_df) < min_rows:
                continue
            ds = build_horizon_dataset(src_df, horizon=h)
            if len(ds) >= min_rows:
                m = DirectionPredictor(horizon=h, model_kind="lightgbm", feature_cols=fcols)
                m.fit(ds.iloc[:-5])
                models[h] = m
        return models

    def _current_context(self) -> tuple[datetime, date, list[OptionChainMinuteRecord], float, float]:
        if isinstance(self.adapter, ReplayAdapter):
            times = self.adapter.list_available_chain_poll_times()
            as_of = times[-1] if times else datetime(2026, 12, 16, 9, 18, 5, tzinfo=IST)
            expiry = self.calendar.get_active_monthly_expiry(as_of.date())
        else:
            if isinstance(self.adapter, DemoMarketDataAdapter):
                self.adapter.step_tick()
            as_of = datetime.now(tz=IST)
            expiry = self.calendar.get_weekly_expiry(as_of.date())

        chain = self.adapter.fetch_option_chain(expiry, as_of=as_of)
        fut = self.adapter.fetch_futures_quote(expiry, as_of=as_of)
        self.stream.process_tick(symbol_key=fut.trading_symbol, event_time=fut.event_time, known_at=fut.known_at)
        spot_px = (
            fut.spot_price
            if fut.spot_price is not None
            else (float(self._indicators_df["close"].iloc[-1]) if not self._indicators_df.empty else fut.ltp)
        )
        return as_of, expiry, chain, spot_px, fut.ltp

    def get_market_overview(self) -> dict[str, Any]:
        as_of, expiry, chain, spot_px, fut_px = self._current_context()
        prev_close = float(self._indicators_df["close"].iloc[-2]) if len(self._indicators_df) >= 2 else spot_px
        vix_rec = self.adapter.fetch_vix(as_of=as_of)
        gift_rec = self.adapter.check_gift_nifty(as_of=as_of)
        reg = self._regime_clf.predict_latest(self._indicators_df)
        chain_ana = analyze_option_chain(chain, as_of_ist=as_of) if chain else None

        constituents = [c for c in self._latest_constituent_ticks if c.known_at <= as_of]
        breadth = compute_market_breadth(constituents, as_of_ist=as_of, expected_count=50, max_age_sec=300.0)
        events = load_dated_macro_events(self.rules, decision_time=as_of)

        candles = [
            {
                "time": int(ensure_ist(pd.Timestamp(r["event_time"]).to_pydatetime()).timestamp()),
                "open": float(r["open"]),
                "high": float(r["high"]),
                "low": float(r["low"]),
                "close": float(r["close"]),
                "volume": int(r["volume"]),
            }
            for _, r in self._indicators_df.tail(80).iterrows()
        ]
        payload = {
            "as_of_ist": as_of.isoformat(),
            "data_mode": self.data_mode,
            "is_demo": self.is_demo,
            "nifty": {
                "spot": round(spot_px, 2),
                "futures": round(fut_px, 2),
                "futures_basis": round(fut_px - spot_px, 2),
                "change": round(spot_px - prev_close, 2),
                "change_pct": round(((spot_px - prev_close) / max(prev_close, 1e-6)) * 100.0, 3),
                "expiry_date": expiry.isoformat(),
                "lot_size": self.rules.get_lot_size_rule(as_of.date()).lot_size,
            },
            "india_vix": vix_rec.close if vix_rec else None,
            "gift_nifty": gift_rec.model_dump(mode="json"),
            "regime": {
                "label": reg.label,
                "confidence": reg.confidence,
                "volatility_quantile": reg.volatility_quantile,
                "trend_score": reg.trend_score,
            },
            "breadth": {
                "status": breadth.status,
                "coverage_count": breadth.coverage_count,
                "expected_count": breadth.expected_count,
                "advancing": breadth.advancing,
                "declining": breadth.declining,
                "unchanged": breadth.unchanged,
                "ad_ratio": breadth.ad_ratio,
                "pct_above_ema20": breadth.pct_above_ema20,
                "pct_above_vwap": breadth.pct_above_vwap,
                "heavyweight_contributions_pct": breadth.heavyweight_contributions_pct,
                "sector_returns_pct": breadth.sector_returns_pct,
                "note": (
                    "No authentic constituent ticks available; breadth marked UNAVAILABLE."
                    if breadth.status == "UNAVAILABLE"
                    else f"Partial constituent coverage ({breadth.coverage_count}/{breadth.expected_count})"
                    if breadth.status == "DEGRADED"
                    else "Full constituent feed"
                ),
            },
            "options_summary": {
                "atm_strike": chain_ana.atm_strike if chain_ana else None,
                "atm_straddle": chain_ana.atm_straddle_premium if chain_ana else None,
                "pcr_oi": chain_ana.pcr_oi if chain_ana else None,
                "max_pain": chain_ana.max_pain_strike if chain_ana else None,
            },
            "candles": candles,
            "upcoming_events": [e.model_dump(mode="json") for e in events[:8]],
            "global_cues": [
                {"symbol": "^GSPC", "name": "S&P 500", "status": self.data_mode},
                {"symbol": "USDINR=X", "name": "USD/INR", "status": self.data_mode},
                {"symbol": "BZ=F", "name": "Brent Crude", "status": self.data_mode},
            ],
        }
        self.cache.set_json("fno:overview", payload, ttl_seconds=5)
        return payload

    def get_technicals_payload(self) -> dict[str, Any]:
        last = self._indicators_df.iloc[-1]
        cols = [
            "ema_9", "ema_20", "ema_50", "ema_100", "ema_200", "sma_20", "sma_50", "vwap",
            "rsi_14", "macd_line", "macd_signal", "macd_hist", "stoch_rsi", "roc_10", "momentum_10",
            "atr_14", "atr_pct", "bb_upper", "bb_lower", "bb_width", "rvol", "volume_zscore",
            "vp_divergence", "pdh", "pdl", "orb_high", "orb_low", "orb_breakout_dir",
            "resistance_20", "support_20", "breakout_flag", "false_breakout_flag", "mtf_trend_alignment",
        ]
        latest_vals = {
            c: (round(float(last[c]), 4) if c in last.index and pd.notna(last[c]) else None)
            for c in cols
        }
        series = [
            {
                "time": ensure_ist(pd.Timestamp(r["event_time"]).to_pydatetime()).isoformat(),
                "close": round(float(r["close"]), 2),
                "vwap": round(float(r["vwap"]), 2) if pd.notna(r["vwap"]) else None,
                "ema_20": round(float(r["ema_20"]), 2) if pd.notna(r["ema_20"]) else None,
                "ema_50": round(float(r["ema_50"]), 2) if pd.notna(r["ema_50"]) else None,
                "rsi_14": round(float(r["rsi_14"]), 2) if pd.notna(r["rsi_14"]) else None,
                "macd_hist": round(float(r["macd_hist"]), 2) if pd.notna(r["macd_hist"]) else None,
                "bb_upper": round(float(r["bb_upper"]), 2) if pd.notna(r["bb_upper"]) else None,
                "bb_lower": round(float(r["bb_lower"]), 2) if pd.notna(r["bb_lower"]) else None,
                "volume": int(r["volume"]),
            }
            for _, r in self._indicators_df.tail(50).iterrows()
        ]
        active_patterns = summarize_active_chart_patterns(self._indicators_df, lookback_bars=8)
        return {
            "data_mode": self.data_mode,
            "is_demo": self.is_demo,
            "latest": latest_vals,
            "series": series,
            "active_patterns": active_patterns,
        }

    def get_options_chain_payload(
        self,
        *,
        moneyness: str = "ALL",
        strike_min: Optional[float] = None,
        strike_max: Optional[float] = None,
    ) -> dict[str, Any]:
        as_of, expiry, chain, spot_px, fut_px = self._current_context()
        ana = analyze_option_chain(chain, as_of_ist=as_of) if chain else None
        atm = ana.atm_strike if ana else round(spot_px / 50.0) * 50.0

        by_strike: dict[float, dict[str, Any]] = {}
        for row in chain:
            if strike_min is not None and row.strike < strike_min:
                continue
            if strike_max is not None and row.strike > strike_max:
                continue
            entry = by_strike.setdefault(row.strike, {"strike": row.strike, "CE": None, "PE": None})
            entry[row.option_type] = {
                "ltp": row.ltp,
                "bid": row.bid,
                "ask": row.ask,
                "oi": row.open_interest,
                "oi_change": row.oi_change,
                "volume": row.volume,
                "iv": row.iv,
                "delta": row.delta,
                "gamma": row.gamma,
                "theta": row.theta,
                "vega": row.vega,
            }

        rows_out: list[dict[str, Any]] = []
        for k in sorted(by_strike.keys()):
            if moneyness == "ATM" and abs(k - atm) > 100:
                continue
            if moneyness == "ITM" and not (k < atm):
                continue
            if moneyness == "OTM" and not (k > atm):
                continue
            item = by_strike[k]
            item["is_atm"] = abs(k - atm) < 25
            rows_out.append(item)

        return {
            "as_of_ist": as_of.isoformat(),
            "expiry_date": expiry.isoformat(),
            "data_mode": self.data_mode,
            "is_demo": self.is_demo,
            "spot_price": spot_px,
            "futures_price": fut_px,
            "atm_strike": atm,
            "analytics": {
                "pcr_oi": ana.pcr_oi if ana else None,
                "max_pain": ana.max_pain_strike if ana else None,
                "atm_straddle": ana.atm_straddle_premium if ana else None,
                "top_call_resistance": ana.top_call_resistance_strike if ana else None,
                "top_put_support": ana.top_put_support_strike if ana else None,
                "iv_skew_otm": ana.iv_skew_otm if ana else None,
                "positioning_regime": ana.positioning_regime_summary if ana else None,
            },
            "rows": rows_out,
        }

    def get_greeks_and_scenarios(self, strike: Optional[float] = None, option_type: Literal["CE", "PE"] = "CE") -> dict[str, Any]:
        as_of, expiry, chain, spot_px, fut_px = self._current_context()
        target_strike = strike or float(round(spot_px / 50.0) * 50.0)
        match = next((r for r in chain if r.strike == target_strike and r.option_type == option_type), None)
        if match is None and chain:
            match = min(
                [r for r in chain if r.option_type == option_type] or chain,
                key=lambda r: abs(r.strike - target_strike),
            )
            target_strike = match.strike

        dte_days, t_yr = compute_dte_years(as_of, expiry)
        if not match or match.iv is None or match.iv <= 0:
            return {
                "as_of_ist": as_of.isoformat(),
                "available": False,
                "status": "INSUFFICIENT_DATA",
                "reason": "Missing authentic implied volatility; model will not fabricate IV=0.14.",
                "strike": target_strike,
                "option_type": option_type,
                "expiry_date": expiry.isoformat(),
                "dte_days": round(dte_days, 3),
                "iv": None,
                "greeks": None,
                "benchmark_vs_market": None,
                "scenarios": [],
            }
        iv = float(match.iv)
        greeks = black76_greeks(
            futures_price=fut_px,
            strike=target_strike,
            t_years=t_yr,
            rate=0.065,
            sigma=iv,
            option_type=option_type,
        )
        entry_px = match.ltp if match and match.ltp else greeks.theoretical_price
        scenarios = compute_option_scenarios(
            entry_price=entry_px,
            underlying_price=fut_px,
            strike=target_strike,
            t_years=t_yr,
            rate=0.065,
            base_iv=iv,
            option_type=option_type,
        )
        bench = benchmark_theoretical_vs_market(
            market_ltp=entry_px,
            market_bid=match.bid if match else None,
            market_ask=match.ask if match else None,
            theoretical_price=greeks.theoretical_price,
        )
        return {
            "as_of_ist": as_of.isoformat(),
            "strike": target_strike,
            "option_type": option_type,
            "expiry_date": expiry.isoformat(),
            "dte_days": round(dte_days, 3),
            "iv": iv,
            "greeks": greeks.__dict__,
            "benchmark_vs_market": bench,
            "scenarios": [s.__dict__ for s in scenarios],
        }

    def get_volatility_payload(self) -> dict[str, Any]:
        as_of, expiry, chain, _, _ = self._current_context()
        vix_rec = self.adapter.fetch_vix(as_of=as_of)
        ana = analyze_option_chain(chain, as_of_ist=as_of) if chain else None
        ret_s = self._indicators_df["close"].pct_change().dropna()
        rv_s = self._indicators_df["rv_garman_klass"].dropna()
        vol_fc = self._vol_forecaster.predict(
            returns_history=ret_s,
            rv_history=rv_s,
            latest_row=self._indicators_df.iloc[[-1]],
            implied_vol=ana.atm_iv if ana else None,
        )
        last_rv = self._indicators_df.iloc[-1]
        return {
            "as_of_ist": as_of.isoformat(),
            "data_mode": self.data_mode,
            "is_demo": self.is_demo,
            "india_vix": vix_rec.close if vix_rec else None,
            "atm_iv": ana.atm_iv if ana else None,
            "iv_skew_otm": ana.iv_skew_otm if ana else None,
            "pcr_oi": ana.pcr_oi if ana else None,
            "atm_straddle": ana.atm_straddle_premium if ana else None,
            "realized_vol": {
                "close_to_close": round(float(last_rv["rv_cc"]), 4) if pd.notna(last_rv["rv_cc"]) else None,
                "parkinson": round(float(last_rv["rv_parkinson"]), 4) if pd.notna(last_rv["rv_parkinson"]) else None,
                "garman_klass": round(float(last_rv["rv_garman_klass"]), 4) if pd.notna(last_rv["rv_garman_klass"]) else None,
                "yang_zhang": round(float(last_rv["rv_yang_zhang"]), 4) if pd.notna(last_rv["rv_yang_zhang"]) else None,
            },
            "forecasts": vol_fc.__dict__,
            "oi_distribution": [
                {"strike": row.strike, "ce_oi": row.ce_oi, "pe_oi": row.pe_oi, "ce_doi": row.ce_oi_change, "pe_doi": row.pe_oi_change}
                for row in (ana.strike_ladder if ana else [])
            ],
        }

    def _extract_reference_bar_meta(
        self,
        bar_df: Optional[pd.DataFrame],
        fallback_spot: float,
    ) -> dict[str, Any]:
        if bar_df is None or bar_df.empty:
            return {
                "reference_event_time": None,
                "reference_known_at": None,
                "source_observation_time": None,
                "spot": float(fallback_spot) if fallback_spot and math.isfinite(fallback_spot) and fallback_spot > 0 else None,
            }
        last_row = bar_df.iloc[-1]
        ref_ev: Optional[str] = None
        ref_kn: Optional[str] = None
        if "event_time" in last_row.index and pd.notna(last_row["event_time"]):
            ref_ev = ensure_ist(pd.Timestamp(last_row["event_time"]).to_pydatetime()).isoformat()
        if "known_at" in last_row.index and pd.notna(last_row["known_at"]):
            ref_kn = ensure_ist(pd.Timestamp(last_row["known_at"]).to_pydatetime()).isoformat()
        raw_px = last_row["close"] if "close" in last_row.index and pd.notna(last_row["close"]) else fallback_spot
        spot_val: Optional[float] = None
        try:
            fv = float(raw_px)
            if math.isfinite(fv) and fv > 0.0:
                spot_val = round(fv, 4)
        except Exception:
            spot_val = None
        return {
            "reference_event_time": ref_ev,
            "reference_known_at": ref_kn,
            "source_observation_time": ref_kn or ref_ev,
            "spot": spot_val,
        }

    def _build_horizon_model_meta(
        self,
        *,
        horizon: str,
        st_art: Optional[dict[str, Any]],
        model: Optional[DirectionPredictor],
        model_ver: str,
        fallback_feature_hash: str,
        bar_df: Optional[pd.DataFrame],
        fallback_spot: float,
        as_of: datetime,
        data_is_stale: bool,
    ) -> dict[str, Any]:
        bar_meta = self._extract_reference_bar_meta(bar_df, fallback_spot)
        if st_art is not None:
            bundle_meta = self._short_term_bundle or {}
            artifact_checksum = st_art.get("artifact_checksum")
            feature_schema_version = st_art.get("feature_schema_version") or bundle_meta.get("schema_version")
            feature_hash = st_art.get("feature_schema_hash") or bundle_meta.get("feature_schema_hash")
            flat_thresh = st_art.get("flat_threshold_return")
            train_clim = st_art.get("train_class_frequencies")
            protocol_ver = st_art.get("evaluation_protocol_version")
            data_manifest_hash = st_art.get("data_manifest_hash")
            skill_verdict = st_art.get("skill_verdict")
        elif model is not None:
            m_meta = model.get_metadata()
            artifact_checksum = m_meta.get("artifact_checksum")
            feature_schema_version = m_meta.get("feature_schema_version")
            feature_hash = fallback_feature_hash
            flat_thresh = m_meta.get("flat_threshold_return")
            train_clim = m_meta.get("train_class_frequencies")
            protocol_ver = m_meta.get("evaluation_protocol_version")
            data_manifest_hash = m_meta.get("data_manifest_hash")
            skill_verdict = "NO_SKILL"
        else:
            artifact_checksum = None
            feature_schema_version = None
            feature_hash = None
            flat_thresh = None
            train_clim = None
            protocol_ver = None
            data_manifest_hash = None
            skill_verdict = "NO_SKILL"

        missing_fields: list[str] = []
        for k, v in (
            ("artifact_checksum", artifact_checksum),
            ("feature_schema_version", feature_schema_version),
            ("feature_hash", feature_hash),
            ("evaluation_protocol_version", protocol_ver),
            ("data_manifest_hash", data_manifest_hash),
            ("skill_verdict", skill_verdict),
            ("reference_event_time", bar_meta["reference_event_time"]),
            ("reference_known_at", bar_meta["reference_known_at"]),
            ("spot", bar_meta["spot"]),
            ("flat_threshold_return", flat_thresh),
            ("train_class_frequencies", train_clim),
        ):
            if v is None or (isinstance(v, str) and not v.strip()):
                missing_fields.append(k)

        identity: Optional[ModelIdentity] = None
        if all(
            isinstance(x, str) and x.strip()
            for x in (model_ver, artifact_checksum, feature_schema_version, data_manifest_hash, protocol_ver)
        ):
            try:
                identity = validate_model_identity(
                    ModelIdentity(
                        horizon=horizon,
                        model_version=str(model_ver),
                        artifact_checksum=str(artifact_checksum),
                        feature_schema_version=str(feature_schema_version),
                        data_manifest_hash=str(data_manifest_hash),
                        evaluation_protocol_version=str(protocol_ver),
                        data_provenance=str(self.data_provenance),
                    )
                )
            except PredictionValidationError as exc:
                missing_fields.append(f"model_identity({exc})")

        resolves_at_iso: Optional[str] = None
        if bar_meta["reference_event_time"]:
            ref_ev_dt = ensure_ist(datetime.fromisoformat(str(bar_meta["reference_event_time"])))
            try:
                resolves_at_iso = canonical_target_end_time(
                    horizon,
                    ref_ev_dt,
                    calendar=self.calendar,
                ).isoformat()
            except Exception as exc:
                missing_fields.append(f"resolves_at({exc})")

        dq_status = "STALE" if data_is_stale else ("OK" if not missing_fields else "INCOMPLETE_METADATA")
        pred_id = (
            make_prediction_id(horizon=horizon, decision_time=as_of, model_identity=identity)
            if identity is not None
            else f"pred-{horizon}-{as_of.strftime('%Y%m%dT%H%M%SZ')}-incomplete"
        )
        return {
            "prediction_id": pred_id,
            "model_identity": identity,
            "model_version": model_ver,
            "artifact_checksum": artifact_checksum,
            "feature_schema_version": feature_schema_version,
            "feature_hash": feature_hash,
            "flat_threshold_return": float(flat_thresh) if isinstance(flat_thresh, (int, float)) and math.isfinite(float(flat_thresh)) else None,
            "train_class_frequencies": train_clim if isinstance(train_clim, dict) else None,
            "evaluation_protocol_version": protocol_ver,
            "data_manifest_hash": data_manifest_hash,
            "skill_verdict": skill_verdict,
            "reference_event_time": bar_meta["reference_event_time"],
            "reference_known_at": bar_meta["reference_known_at"],
            "source_observation_time": bar_meta["source_observation_time"],
            "spot": bar_meta["spot"],
            "provider": self.adapter.adapter_name,
            "data_quality_status": dq_status,
            "holding_interval": HORIZON_CONFIGS[horizon].holding_label,
            "resolves_at": resolves_at_iso,
            "metadata_complete": len(missing_fields) == 0 and identity is not None,
            "missing_metadata_fields": missing_fields,
        }

    def _compute_live_oos_safe(
        self,
        identity: Optional[ModelIdentity],
        *,
        as_of: datetime,
        missing_fields: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        if self.prediction_log is None:
            return {
                "status": "UNAVAILABLE",
                "evaluation_scope": "UNAVAILABLE",
                "live_oos_eligible": False,
                "n_live": 0,
                "n_eff": 0.0,
                "min_required": self.settings.live_oos_min_samples,
                "min_eff_required": self.settings.live_oos_min_eff_samples,
                "rolling_bss": None,
                "bss_ci_low": None,
                "bss_ci_high": None,
                "block_len": None,
                "excluded_count": 0,
                "reason": f"Prediction log store unavailable: {self._prediction_log_error}",
            }
        if identity is None:
            return {
                "status": "INVALID_DATA",
                "evaluation_scope": "UNAVAILABLE",
                "live_oos_eligible": False,
                "n_live": 0,
                "n_eff": 0.0,
                "min_required": self.settings.live_oos_min_samples,
                "min_eff_required": self.settings.live_oos_min_eff_samples,
                "rolling_bss": None,
                "bss_ci_low": None,
                "bss_ci_high": None,
                "block_len": None,
                "excluded_count": 0,
                "reason": f"Incomplete model identity metadata (missing={missing_fields or []}).",
            }
        try:
            from nifty_fno.ml.registry import count_lineage_candidates

            reg_path = self.settings.service_root / "docs" / "candidate_registry.json"
            lineage = "intraday_nsei" if identity.horizon in ("1m", "5m", "15m", "30m", "60m", "intraday") else "daily_nsei"
            n_cand = max(1, count_lineage_candidates(reg_path, lineage)) if reg_path.exists() else 1
            return self.prediction_log.compute_live_oos(
                identity,
                as_of=as_of,
                rolling_window_days=self.settings.live_oos_rolling_window_days,
                max_staleness_hours=self.settings.live_oos_max_staleness_hours,
                min_live_samples=self.settings.live_oos_min_samples,
                min_eff_samples=self.settings.live_oos_min_eff_samples,
                n_candidates_tried=n_cand,
            )
        except Exception as exc:
            logging.getLogger(__name__).error("live_oos evaluation failed for %s: %s", identity.horizon, exc)
            return {
                "status": "UNAVAILABLE",
                "evaluation_scope": "UNAVAILABLE",
                "live_oos_eligible": False,
                "n_live": 0,
                "n_eff": 0.0,
                "min_required": self.settings.live_oos_min_samples,
                "min_eff_required": self.settings.live_oos_min_eff_samples,
                "rolling_bss": None,
                "bss_ci_low": None,
                "bss_ci_high": None,
                "block_len": None,
                "excluded_count": 0,
                "reason": f"live_oos evaluation error: {exc}",
            }

    def get_predictions_and_signals(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        as_of, expiry, chain, spot_px, _ = self._current_context()
        ana = analyze_option_chain(chain, as_of_ist=as_of) if chain else None
        reg = self._regime_clf.predict_latest(self._indicators_df)
        ret_s = self._indicators_df["close"].pct_change().dropna()
        rv_s = self._indicators_df["rv_garman_klass"].dropna()
        vol_fc = self._vol_forecaster.predict(
            returns_history=ret_s,
            rv_history=rv_s,
            latest_row=self._indicators_df.iloc[[-1]],
            implied_vol=ana.atm_iv if ana else None,
        )
        feat = build_feature_vector(
            decision_time=as_of,
            horizon="multi",
            candles_df=self._indicators_df,
            chain_analytics=ana,
        )
        pos_fc = self._pos_predictor.predict(feat.features)
        data_is_stale = self.stream.metrics.stale_quotes_detected > 0 and self.stream.metrics.accepted_events == 0

        predictions_out: list[dict[str, Any]] = []
        signals_out: list[dict[str, Any]] = []
        latest_row = self._indicators_df.iloc[[-1]]

        for h in HORIZONS:
            st_art = (
                (self._short_term_bundle or {}).get("horizons", {}).get(h)
                if h in SHORT_TERM_HORIZONS
                else None
            )
            bar_df_used: Optional[pd.DataFrame] = self._candles_df
            model_used: Optional[DirectionPredictor] = None
            if st_art is not None:
                bar_df = self._candles_df
                if not self.is_demo:
                    cand = self._short_term_60m_df if h == "60m" else self._short_term_15m_df
                    if cand is not None and len(cand) >= 40:
                        bar_df = cand
                bar_df_used = bar_df
                feat_df = compute_intraday_short_term_features(
                    bar_df, annual_periods=float(st_art.get("annual_periods", 252 * 25))
                )
                X_last = feat_df[list(SHORT_TERM_FEATURES)].iloc[[-1]].to_numpy(dtype=float)
                probs, pred_ret, pred_rng = predict_from_horizon_artifact(st_art, X_last)
                dir_fc = DirectionForecast(
                    horizon=h,
                    model_family="lgbm-logreg-iso",
                    prob_up=round(float(probs[0, 2]), 6),
                    prob_down=round(float(probs[0, 0]), 6),
                    prob_sideways=round(float(probs[0, 1]), 6),
                    expected_return=round(float(pred_ret[0]), 6),
                    expected_range_pct=round(float(pred_rng[0]), 6),
                    feature_importances=st_art.get("feature_importances", {}),
                )
                model_ver = str(st_art.get("model_version", f"{h}-lgbm-logreg-iso-v1"))
                default_degraded = bool((st_art.get("metrics", {}).get("test", {})).get("calibration_degraded", False))
                pred_available = True
            else:
                model_used = self._dir_models.get(h)
                if model_used is not None:
                    dir_fc = model_used.predict(latest_row)[0]
                    model_ver = f"{h}-{dir_fc.model_family}-v1"
                    default_degraded = False
                    pred_available = True
                else:
                    dir_fc = None
                    model_ver = f"{h}-unavailable"
                    default_degraded = True
                    pred_available = False

            degraded = self._calibration_degraded_override.get(h, default_degraded)
            meta = self._build_horizon_model_meta(
                horizon=h,
                st_art=st_art,
                model=model_used,
                model_ver=model_ver,
                fallback_feature_hash=feat.feature_hash,
                bar_df=bar_df_used,
                fallback_spot=spot_px,
                as_of=as_of,
                data_is_stale=data_is_stale,
            )
            pred_id = str(meta["prediction_id"])
            live_oos = self._compute_live_oos_safe(
                meta["model_identity"],
                as_of=as_of,
                missing_fields=meta["missing_metadata_fields"],
            )

            if not pred_available or dir_fc is None:
                predictions_out.append(
                    {
                        "prediction_id": pred_id,
                        "horizon": h,
                        "holding_label": HORIZON_CONFIGS[h].holding_label,
                        "holding_interval": meta["holding_interval"],
                        "decision_time": as_of.isoformat(),
                        "reference_event_time": meta["reference_event_time"],
                        "reference_known_at": meta["reference_known_at"],
                        "source_observation_time": meta["source_observation_time"],
                        "resolves_at": meta["resolves_at"],
                        "spot": meta["spot"],
                        "available": False,
                        "status": "INSUFFICIENT_DATA",
                        "prob_up": None,
                        "prob_down": None,
                        "prob_sideways": None,
                        "expected_return": None,
                        "expected_range_pct": None,
                        "expected_range_pts": None,
                        "volatility_forecast": vol_fc.blended_annual_vol,
                        "confidence": None,
                        "regime": reg.label,
                        "model_version": model_ver,
                        "artifact_checksum": meta["artifact_checksum"],
                        "feature_schema_version": meta["feature_schema_version"],
                        "feature_hash": meta["feature_hash"],
                        "flat_threshold_return": meta["flat_threshold_return"],
                        "train_class_frequencies": meta["train_class_frequencies"],
                        "evaluation_protocol_version": meta["evaluation_protocol_version"],
                        "data_manifest_hash": meta["data_manifest_hash"],
                        "skill_verdict": meta["skill_verdict"],
                        "provider": meta["provider"],
                        "data_quality_status": meta["data_quality_status"],
                        "metadata_complete": False,
                        "missing_metadata_fields": meta["missing_metadata_fields"],
                        "live_oos": live_oos,
                        "calibration_degraded": True,
                        "data_mode": self.data_mode,
                        "data_provenance": self.data_provenance,
                        "is_demo": self.is_demo,
                    }
                )
                signals_out.append(
                    {
                        "signal_id": f"sig-insuff-{h}-{as_of.strftime('%Y%m%dT%H%M%SZ')}",
                        "prediction_id": pred_id,
                        "decision_time": as_of.isoformat(),
                        "expires_at": (as_of + timedelta(minutes=max(5, HORIZON_CONFIGS[h].minutes))).isoformat(),
                        "horizon": h,
                        "action": "NO_TRADE",
                        "underlying_price": spot_px,
                        "instrument": None,
                        "option_type": None,
                        "strike": None,
                        "expiry_date": None,
                        "entry_low": None,
                        "entry_high": None,
                        "stop_loss": None,
                        "target_1": None,
                        "target_2": None,
                        "holding_period_label": HORIZON_CONFIGS[h].holding_label,
                        "prob_up": None,
                        "prob_down": None,
                        "prob_sideways": None,
                        "prob_target_before_sl": None,
                        "expected_gross_return": None,
                        "expected_net_return": 0.0,
                        "estimated_costs_inr": 0.0,
                        "max_capital_exposure_inr": 0.0,
                        "regime": reg.label,
                        "iv_condition": vol_fc.vol_regime_signal,
                        "confidence": None,
                        "model_version": model_ver,
                        "feature_hash": meta["feature_hash"] or feat.feature_hash,
                        "live_oos": live_oos,
                        "reasons": ["INSUFFICIENT_DATA: No trained model available for this horizon bar interval."],
                        "invalidation_conditions": ["Train validated model with sufficient real historical bars."],
                        "is_demo": self.is_demo,
                        "data_mode": self.data_mode,
                    }
                )
                continue

            predictions_out.append(
                {
                    "prediction_id": pred_id,
                    "horizon": h,
                    "holding_label": HORIZON_CONFIGS[h].holding_label,
                    "holding_interval": meta["holding_interval"],
                    "decision_time": as_of.isoformat(),
                    "reference_event_time": meta["reference_event_time"],
                    "reference_known_at": meta["reference_known_at"],
                    "source_observation_time": meta["source_observation_time"],
                    "resolves_at": meta["resolves_at"],
                    "spot": meta["spot"],
                    "available": True,
                    "status": "AVAILABLE",
                    "prob_up": dir_fc.prob_up,
                    "prob_down": dir_fc.prob_down,
                    "prob_sideways": dir_fc.prob_sideways,
                    "expected_return": dir_fc.expected_return,
                    "expected_range_pct": dir_fc.expected_range_pct,
                    "expected_range_pts": round(spot_px * dir_fc.expected_range_pct, 2),
                    "volatility_forecast": vol_fc.blended_annual_vol,
                    "confidence": max(dir_fc.prob_up, dir_fc.prob_down, dir_fc.prob_sideways),
                    "regime": reg.label,
                    "model_version": model_ver,
                    "artifact_checksum": meta["artifact_checksum"],
                    "feature_schema_version": meta["feature_schema_version"],
                    "feature_hash": meta["feature_hash"],
                    "flat_threshold_return": meta["flat_threshold_return"],
                    "train_class_frequencies": meta["train_class_frequencies"],
                    "evaluation_protocol_version": meta["evaluation_protocol_version"],
                    "data_manifest_hash": meta["data_manifest_hash"],
                    "skill_verdict": meta["skill_verdict"],
                    "provider": meta["provider"],
                    "data_quality_status": meta["data_quality_status"],
                    "metadata_complete": meta["metadata_complete"],
                    "missing_metadata_fields": meta["missing_metadata_fields"],
                    "live_oos": live_oos,
                    "calibration_degraded": degraded,
                    "data_mode": self.data_mode,
                    "data_provenance": self.data_provenance,
                    "is_demo": self.is_demo,
                }
            )

            sig = self.signal_engine.generate_signal(
                prediction_id=pred_id,
                decision_time=as_of,
                horizon=h,
                underlying_price=spot_px,
                direction=dir_fc,
                volatility=vol_fc,
                regime=reg,
                positioning=pos_fc,
                chain=chain,
                chain_analytics=ana,
                model_version=model_ver,
                feature_hash=str(meta["feature_hash"] or feat.feature_hash),
                data_is_stale=data_is_stale,
                calibration_degraded=degraded,
                skill_verdict=str(meta["skill_verdict"] or "NO_SKILL"),
                barrier_estimate=None,
                live_oos_n=int(live_oos["n_live"]) if live_oos.get("n_live") is not None else None,
                live_oos_bss_ci_low=(
                    float(live_oos["bss_ci_low"]) if live_oos.get("bss_ci_low") is not None else None
                ),
                live_oos_eligible=bool(live_oos.get("live_oos_eligible", False)),
                live_oos_n_eff=(
                    float(live_oos["n_eff"]) if live_oos.get("n_eff") is not None else None
                ),
                live_oos_status=str(live_oos.get("status") or "UNAVAILABLE"),
                live_oos_min_samples=self.settings.live_oos_min_samples,
                live_oos_min_eff_samples=self.settings.live_oos_min_eff_samples,
                is_demo=self.is_demo,
            )
            self._signal_history[sig.signal_id] = sig
            signals_out.append(
                {
                    "signal_id": sig.signal_id,
                    "prediction_id": sig.prediction_id,
                    "decision_time": sig.decision_time.isoformat(),
                    "expires_at": sig.expires_at.isoformat(),
                    "horizon": sig.horizon,
                    "action": sig.action,
                    "underlying_price": sig.underlying_price,
                    "instrument": sig.instrument,
                    "option_type": sig.option_type,
                    "strike": sig.strike,
                    "expiry_date": sig.expiry_date.isoformat() if sig.expiry_date else None,
                    "entry_low": sig.entry_low,
                    "entry_high": sig.entry_high,
                    "stop_loss": sig.stop_loss,
                    "target_1": sig.target_1,
                    "target_2": sig.target_2,
                    "holding_period_label": sig.holding_period_label,
                    "prob_up": sig.prob_up,
                    "prob_down": sig.prob_down,
                    "prob_sideways": sig.prob_sideways,
                    "prob_target_before_sl": sig.prob_target_before_sl,
                    "expected_gross_return": sig.expected_gross_return,
                    "expected_net_return": sig.expected_net_return,
                    "estimated_costs_inr": sig.estimated_costs_inr,
                    "max_capital_exposure_inr": sig.max_capital_exposure_inr,
                    "regime": sig.regime,
                    "iv_condition": sig.iv_condition,
                    "confidence": sig.confidence,
                    "model_version": sig.model_version,
                    "feature_hash": sig.feature_hash,
                    "live_oos": live_oos,
                    "reasons": sig.reasons,
                    "invalidation_conditions": sig.invalidation_conditions,
                    "is_demo": sig.is_demo,
                    "skill_verdict": sig.skill_verdict,
                    "expected_value_inr": sig.expected_value_inr,
                    "ev_lower_bound_inr": sig.ev_lower_bound_inr,
                    "data_mode": self.data_mode,
                }
            )
        return predictions_out, signals_out

    def get_backtesting_summary(self) -> dict[str, Any]:
        """Run a clearly labelled replay/demo backtest sample across recent historical windows."""
        t0 = datetime(2026, 12, 8, 10, 0, tzinfo=IST)
        exp = date(2026, 12, 15)
        samples: list[SimulatedOptionSignal] = []
        closes = self._indicators_df["close"].tail(20).tolist()
        for idx in range(min(5, len(closes) // 3)):
            base_px = 120.0 + idx * 5.0
            dt_sig = t0 + timedelta(days=idx)
            bars = [
                HistoricalOptionBar(
                    dt_sig + timedelta(minutes=5 * b),
                    dt_sig + timedelta(minutes=5 * b),
                    base_px - 4 + b * 4,
                    base_px + 6 + b * 6,
                    base_px - 8 + b * 3,
                    base_px + 2 + b * 5,
                    base_px - 3 + b * 4,
                    base_px + 7 + b * 6,
                    base_px - 7 + b * 3,
                    base_px + 3 + b * 5,
                )
                for b in range(1, 4)
            ]
            samples.append(
                SimulatedOptionSignal(
                    signal_id=f"bt-sample-{idx}",
                    decision_time=dt_sig,
                    horizon="15m",
                    instrument="NIFTY-15DEC26-24800-CE",
                    expiry_date=exp,
                    lots=1,
                    stop_loss=base_px - 22.0,
                    target_1=base_px + 18.0 if idx % 2 == 0 else base_px + 35.0,
                    max_hold_bars=3,
                    regime="BULLISH_TRENDING" if idx % 2 == 0 else "SIDEWAYS",
                    predicted_dir_prob=0.58,
                    bars_after_entry=bars,
                )
            )
        rep = self.backtest_engine.run(samples, mode="SYNTHETIC_TEST")
        return {
            "data_mode": "SYNTHETIC_TEST",
            "backtest_mode": rep.mode,
            "is_demo": True,
            "warning": "SYNTHETIC_TEST only: evaluated on constructed sample bars for software verification; attach verified historical option-chain archive for HISTORICAL_OPTION_REPLAY validation.",
            "summary": {
                "trades_count": rep.trades_count,
                "win_rate": rep.win_rate,
                "win_rate_ci_95": rep.win_rate_ci_95,
                "avg_win_inr": rep.avg_win_inr,
                "avg_loss_inr": rep.avg_loss_inr,
                "profit_factor": rep.profit_factor,
                "expectancy_inr": rep.expectancy_inr,
                "total_net_pnl_inr": rep.total_net_pnl_inr,
                "max_drawdown_pct": rep.max_drawdown_pct,
                "avg_holding_minutes": rep.avg_holding_minutes,
                "sharpe_ratio": rep.sharpe_ratio,
                "sortino_ratio": rep.sortino_ratio,
            },
            "by_timeframe": rep.by_timeframe,
            "by_regime": rep.by_regime,
            "by_rule_period": rep.by_rule_period,
            "by_expiry": rep.by_expiry,
            "by_dte_bucket": rep.by_dte_bucket,
            "by_delta_bucket": rep.by_delta_bucket,
            "trades": [
                {
                    "signal_id": t.signal_id,
                    "instrument": t.instrument,
                    "horizon": t.horizon,
                    "regime": t.regime,
                    "rule_period": t.rule_period,
                    "entry_time": t.entry_time.isoformat(),
                    "exit_time": t.exit_time.isoformat(),
                    "entry_ask": t.entry_price_ask,
                    "exit_bid": t.exit_price_bid,
                    "charges_inr": t.charges_only_inr,
                    "slippage_inr": t.slippage_inr,
                    "net_pnl_inr": t.net_pnl_inr,
                    "exit_reason": t.exit_reason,
                }
                for t in rep.trades
            ],
        }

    def get_model_performance_payload(self) -> dict[str, Any]:
        as_of, _, _, spot_px, _ = self._current_context()
        items: list[dict[str, Any]] = []
        psi_rsi = compute_feature_drift_psi(
            self._indicators_df["rsi_14"].iloc[:50],
            self._indicators_df["rsi_14"].iloc[50:],
        )
        for h in HORIZONS:
            st_art = (
                (self._short_term_bundle or {}).get("horizons", {}).get(h)
                if h in SHORT_TERM_HORIZONS
                else None
            )
            if st_art is not None:
                test_m = (st_art.get("metrics") or {}).get("test") or {}
                degraded = self._calibration_degraded_override.get(h, bool(test_m.get("calibration_degraded", False)))
                model_ver = str(st_art.get("model_version", f"{h}-lgbm-logreg-iso"))
                bar_df = self._candles_df
                if not self.is_demo:
                    cand = self._short_term_60m_df if h == "60m" else self._short_term_15m_df
                    if cand is not None and len(cand) >= 40:
                        bar_df = cand
                meta = self._build_horizon_model_meta(
                    horizon=h,
                    st_art=st_art,
                    model=None,
                    model_ver=model_ver,
                    fallback_feature_hash="",
                    bar_df=bar_df,
                    fallback_spot=spot_px,
                    as_of=as_of,
                    data_is_stale=False,
                )
                live_oos = self._compute_live_oos_safe(
                    meta["model_identity"],
                    as_of=as_of,
                    missing_fields=meta["missing_metadata_fields"],
                )
                items.append(
                    {
                        "horizon": h,
                        "model_version": model_ver,
                        "sample_count": int(test_m.get("sample_count", 0)),
                        "directional_accuracy": float(test_m.get("directional_accuracy", 0.0)),
                        "brier_score": float(test_m.get("brier_score", 0.3)),
                        "log_loss": float(test_m.get("log_loss", 1.1)),
                        "ece": float(test_m.get("ece", 0.0)),
                        "suspected_leakage": bool(test_m.get("suspected_leakage", False)),
                        "calibration_degraded": degraded,
                        "feature_importances": st_art.get("feature_importances", {}),
                        "live_oos": live_oos,
                    }
                )
                continue

            m = self._dir_models.get(h)
            eval_df = build_horizon_dataset(self._indicators_df, horizon=h).tail(25) if not self._indicators_df.empty else pd.DataFrame()
            if m is not None and len(eval_df) >= 5:
                probs = m.predict_proba_ordered(eval_df)
                y_dir = eval_df["target_direction"].astype(int).to_numpy()
                cal = compute_calibration_metrics(y_dir, probs)
                imps = m.get_feature_importances()
            else:
                cal = compute_calibration_metrics(np.array([], dtype=int), np.empty((0, 3)))
                imps = {}
            degraded = self._calibration_degraded_override.get(h, cal.calibration_degraded)
            model_ver = f"{h}-{m.model_kind if m else 'baseline'}-v1"
            meta = self._build_horizon_model_meta(
                horizon=h,
                st_art=None,
                model=m,
                model_ver=model_ver,
                fallback_feature_hash="",
                bar_df=self._indicators_df,
                fallback_spot=spot_px,
                as_of=as_of,
                data_is_stale=False,
            )
            live_oos = self._compute_live_oos_safe(
                meta["model_identity"],
                as_of=as_of,
                missing_fields=meta["missing_metadata_fields"],
            )
            items.append(
                {
                    "horizon": h,
                    "model_version": model_ver,
                    "sample_count": cal.sample_count,
                    "directional_accuracy": cal.directional_accuracy,
                    "brier_score": cal.brier_score,
                    "log_loss": cal.log_loss_val,
                    "ece": cal.ece,
                    "suspected_leakage": cal.suspected_leakage,
                    "calibration_degraded": degraded,
                    "feature_importances": imps,
                    "live_oos": live_oos,
                }
            )
        ops_status = (
            self.prediction_log.get_ops_status()
            if self.prediction_log is not None
            else {
                "db_path": str(self.prediction_log_db_path),
                "last_successful_collection_utc": None,
                "last_successful_resolution_utc": None,
                "last_collection_status": "ERROR",
                "last_resolution_status": "ERROR",
                "last_collection_error": self._prediction_log_error,
                "last_resolution_error": self._prediction_log_error,
                "unresolved_count": 0,
                "unresolved_by_reason": {},
            }
        )
        return {
            "data_mode": self.data_mode,
            "is_demo": self.is_demo,
            "prediction_log_db_path": str(self.prediction_log_db_path),
            "prediction_log_ops": ops_status,
            "feature_drift_psi": {"rsi_14": psi_rsi},
            "models": items,
        }

    def get_data_health_payload(self) -> dict[str, Any]:
        m = self.stream.metrics
        total = max(1, m.total_events_received)
        missing_pct = round((m.missing_gaps_detected / total) * 100.0, 2)
        pit = validate_ohlcv_pit_frame(self._candles_df)
        rec_stats = OptionChainRecorder.get_recorded_session_stats(ParquetArchiveStore(self.settings.parquet_data_dir))
        return {
            "provider": m.provider,
            "data_mode": self.data_mode,
            "data_provenance": self.data_provenance,
            "is_demo": m.is_demo,
            "connection_state": m.connection_state,
            "reconnect_count": m.reconnect_count,
            "last_event_time_ist": m.last_event_time_ist.isoformat() if m.last_event_time_ist else None,
            "last_known_at_ist": m.last_known_at_ist.isoformat() if m.last_known_at_ist else None,
            "missing_data_pct": missing_pct,
            "duplicates_suppressed": m.duplicates_suppressed,
            "out_of_order_events": m.out_of_order_events,
            "stale_quotes_detected": m.stale_quotes_detected,
            "recorded_sessions": rec_stats["recorded_sessions"],
            "first_recorded_date": rec_stats["first_recorded_date"],
            "last_recorded_date": rec_stats["last_recorded_date"],
            "intraday_fno_features_trainable": rec_stats["intraday_fno_features_trainable"],
            "intraday_feature_set": rec_stats["intraday_feature_set"],
            "pit_validation": {
                "valid": pit.valid,
                "row_count": pit.row_count,
                "duplicates": pit.duplicates_count,
                "out_of_order": pit.out_of_order_count,
                "invalid_ohlc": pit.invalid_ohlc_count,
                "issues": pit.issues,
            },
            "bar_counts_by_interval": {
                "base": int(len(self._candles_df)),
                "15m": int(len(self._short_term_15m_df)) if self._short_term_15m_df is not None else 0,
                "60m": int(len(self._short_term_60m_df)) if self._short_term_60m_df is not None else 0,
            },
            "database_backend": "sqlite" if self.settings.database_url.startswith("sqlite") else "postgresql",
            "cache_backend": self.cache.backend_name,
            "model_inference_status": "READY" if len(self._dir_models) > 0 else "DEGRADED",
            "unavailable_feeds": ["GIFT NIFTY (NSE IX commercial license)", "Multi-year historical 1m option chain archive"],
            "limitations": m.limitations,
        }

    def answer_prediction_question(
        self,
        *,
        question: str,
        horizon_hint: Optional[str] = None,
        use_local_llm: bool = False,
    ) -> dict[str, Any]:
        """Answer user questions strictly grounded in live QuantX NIFTY 50 model outputs."""
        preds, sigs = self.get_predictions_and_signals()
        context = {
            "overview": self.get_market_overview(),
            "chain": self.get_options_chain_payload(),
            "volatility": self.get_volatility_payload(),
            "technicals": self.get_technicals_payload(),
            "predictions": preds,
            "signals": sigs,
            "performance": self.get_model_performance_payload(),
            "backtest": self.get_backtesting_summary(),
        }
        return self.chatbot.answer(
            question=question,
            context=context,
            horizon_hint=horizon_hint,
            use_local_llm=use_local_llm,
        ).to_dict()

    # ── Phase 32: Local-Only Paper-Trade View (zero order placement) ─────────
    def get_paper_trade_view(self, *, horizon: str = "15m", log_view: bool = True) -> dict[str, Any]:
        from nifty_fno.backtest.option_bhavcopy_replay import resolve_slippage_from_spread_model
        from nifty_fno.ml.touch_prob import predict_latest_touch_probs
        from nifty_fno.storage.trade_view_log import TradeViewLogStore
        from nifty_fno.trade_view.card import build_paper_trade_card

        h = horizon if horizon in ("15m", "30m", "60m", "1d") else "15m"
        as_of, _, chain, spot_px, _ = self._current_context()
        preds, _ = self.get_predictions_and_signals()
        pred = next((p for p in preds if p.get("horizon") == h), None)

        spec_map = {
            "15m": (1, True, self._short_term_15m_df),
            "30m": (2, True, self._short_term_15m_df),
            "60m": (1, True, self._short_term_60m_df),
            "1d": (1, False, self._candles_df),
        }
        k_bars, is_intra, src_df = spec_map[h]
        bar_df = src_df if (src_df is not None and not src_df.empty) else self._candles_df
        touch = predict_latest_touch_probs(
            bar_df,
            bars_ahead=k_bars,
            is_intraday=is_intra,
            vol_window=20,
            min_vol_obs=10,
            sigma_mult=1.0,
        )

        store = TradeViewLogStore(self.settings.trade_view_log_db_path, rules=self.rules)
        summary = store.summarize_outcomes(h)
        _, slip_label = resolve_slippage_from_spread_model(
            self.settings.service_root / "docs" / "spread_model.json",
            min_sessions=60,
            fallback_pct=0.01,
        )

        # In demo/replay mode do NOT pass synthetic/replay quotes as a fresh live chain for premium pricing.
        fresh_chain = chain if (self.data_provenance == "LIVE" and not self.is_demo) else None
        wf_verdict = str((pred or {}).get("skill_verdict") or "NO_SKILL")
        live_oos_status = str(((pred or {}).get("live_oos") or {}).get("status") or "INSUFFICIENT_DATA")
        card = build_paper_trade_card(
            horizon=h,
            as_of_ist=as_of,
            spot=spot_px,
            prob_up=(pred or {}).get("prob_up") if (pred and pred.get("available")) else None,
            prob_sideways=(pred or {}).get("prob_sideways") if (pred and pred.get("available")) else None,
            prob_down=(pred or {}).get("prob_down") if (pred and pred.get("available")) else None,
            touch_up_prob=touch.get("touch_up_prob"),
            touch_down_prob=touch.get("touch_down_prob"),
            barrier_pts=touch.get("barrier_pts"),
            chain=fresh_chain,
            rules=self.rules,
            walk_forward_verdict=wf_verdict,
            live_oos_status=live_oos_status,
            measured_hit_rate=summary.get("measured_hit_rate"),
            sample_size=int(summary.get("sample_size", 0)),
            min_prob_gap=0.05,
            max_quote_age_sec=300.0,
            lots=1,
            slippage_bps_per_side=100.0,
            slippage_label=slip_label,
            data_provenance=self.data_provenance,
        )
        if log_view:
            store.log_view(card)
        return card

    def reword_paper_trade_view(self, *, horizon: str = "15m") -> dict[str, Any]:
        from nifty_fno.trade_view.card import reword_paper_trade_card

        card = self.get_paper_trade_view(horizon=horizon, log_view=True)
        rewriter = self.chatbot._local_rewriter if self.settings.local_llm_enabled else None
        reworded = reword_paper_trade_card(card, rewriter=rewriter)
        return {"card": card, **reworded}

    def get_paper_trade_view_history(self, *, horizon: Optional[str] = None, limit: int = 50) -> dict[str, Any]:
        from nifty_fno.storage.trade_view_log import TradeViewLogStore

        store = TradeViewLogStore(self.settings.trade_view_log_db_path, rules=self.rules)
        return {
            "summary": store.summarize_outcomes(horizon),
            "items": store.list_recent(limit=limit),
        }
