"""FastAPI REST & WebSocket server for NIFTY 50 Options Research & Signal Generation."""

import asyncio
from datetime import date, datetime
import os
from typing import Literal, Optional
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from nifty_fno.adapters.groww_adapter import SlidingWindowRateLimiter
from nifty_fno.db.session import session_scope
from nifty_fno.loaders.events_loader import load_dated_macro_events
from nifty_fno.ml import HORIZONS
from nifty_fno.models.market_records import DataQualityReport
from nifty_fno.models.time_contracts import IST, ensure_ist
from nifty_fno.paper import RiskLimitBlockedError
from nifty_fno.recorder.quality_report import generate_data_quality_report
from nifty_fno.service import PlatformOrchestrator
from nifty_fno.settings import AppSettings, get_settings


class PaperTradeRequest(BaseModel):
    instrument: str
    instrument_kind: Literal["OPTIDX", "FUTIDX"] = "OPTIDX"
    entry_price: float = Field(..., gt=0)
    stop_loss: float = Field(..., gt=0)
    target_1: float = Field(..., gt=0)
    delta: float = Field(0.5, ge=-1.0, le=1.0)
    underlying_price: float = Field(..., gt=0)
    lots: Optional[int] = Field(None, ge=1, le=50)
    signal_id: Optional[str] = None


class KillSwitchRequest(BaseModel):
    active: bool
    reason: str = "Manual operator toggle"


class ChatQueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    horizon: Optional[str] = Field(default=None)
    use_local_llm: bool = Field(default=False)


class TradeViewRewordRequest(BaseModel):
    horizon: str = Field(default="15m")


def create_app(custom_settings: AppSettings | None = None) -> FastAPI:
    settings = custom_settings or get_settings()
    orch = PlatformOrchestrator(settings)

    app = FastAPI(
        title="NIFTY 50 F&O Research & Signal Platform API",
        version="0.2.0",
        description="Institutional read-only analysis, multi-horizon AI forecasts, options signals, backtesting & paper simulation.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in os.getenv("FNO_CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000,https://stock-predictor-quantx.vercel.app").split(",") if o.strip()],
        allow_origin_regex=r"https://.*\.vercel\.app",
        allow_credentials=True,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )
    app.state.settings = settings
    app.state.rules = orch.rules
    app.state.calendar = orch.calendar
    app.state.db_engine = orch.engine
    app.state.orchestrator = orch
    rate_limiter = SlidingWindowRateLimiter(max_calls=180, period_seconds=60.0)

    # ── Health, Rules & Data Quality ─────────────────────────────────────────
    @app.get("/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "config": settings.safe_summary(),
            "data_mode": orch.data_mode,
        }

    @app.get("/api/system/live-evidence")
    def get_live_evidence() -> dict[str, object]:
        """Phase 23 (G1): Live OOS evidence telemetry (logged/resolved per horizon, last_run, staleness, next_checkpoint)."""
        from pathlib import Path
        from nifty_fno.storage.prediction_log import PredictionLogStore

        store = PredictionLogStore(Path(__file__).resolve().parents[3] / "data" / "prediction_log.db")
        ops = store.get_ops_status()
        horizons_out: dict[str, dict[str, int]] = {}
        with store._connect() as conn:
            for h in ("15m", "30m", "60m", "1d"):
                logged_n = int(conn.execute("SELECT COUNT(*) FROM predictions_log WHERE horizon = ?", (h,)).fetchone()[0])
                resolved_n = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM predictions_log p JOIN prediction_outcomes o ON p.prediction_id = o.prediction_id "
                        "WHERE p.horizon = ? AND o.status = 'RESOLVED'",
                        (h,),
                    ).fetchone()[0]
                )
                horizons_out[h] = {"logged": logged_n, "resolved": resolved_n, "pending": max(0, logged_n - resolved_n)}
        return {
            "horizons": horizons_out,
            "last_run": ops.get("last_collect_utc") or ops.get("last_resolve_utc"),
            "staleness_hours": ops.get("staleness_hours"),
            "next_checkpoint": 250,
            "checkpoints": [250, 500, 1000],
        }

    @app.get("/api/v1/rules/{trade_date}")
    def get_rules_for_date(trade_date: date) -> dict[str, object]:
        lot_rule = orch.rules.get_lot_size_rule(trade_date)
        return {
            "as_of_date": trade_date.isoformat(),
            "is_trading_day": orch.calendar.is_trading_day(trade_date),
            "is_expiry_day": orch.calendar.is_expiry_day(trade_date),
            "active_weekly_expiry": orch.calendar.get_weekly_expiry(trade_date).isoformat(),
            "active_monthly_expiry": orch.calendar.get_active_monthly_expiry(trade_date).isoformat(),
            "lot_size": lot_rule.lot_size,
            "strike_step": lot_rule.strike_step,
            "expiry_rule": orch.rules.get_expiry_rule(trade_date).__dict__,
            "session_rule": orch.rules.get_session_rule(trade_date).__dict__,
            "charges_rule": orch.rules.get_charges_rule(trade_date).__dict__,
        }

    @app.get("/api/v1/sources")
    def get_sources_registry() -> dict[str, object]:
        return orch.rules.get_sources_registry()

    @app.get("/api/v1/data/quality-report", response_model=DataQualityReport)
    def get_data_quality_report(
        start: str = Query(..., description="ISO-8601 IST start timestamp"),
        end: str = Query(..., description="ISO-8601 IST end timestamp"),
        contract_kind: str = Query("non_expiring_fno"),
    ) -> DataQualityReport:
        if contract_kind not in ("expiring_index", "non_expiring_fno", "cash"):
            raise HTTPException(status_code=400, detail="Invalid contract_kind")
        try:
            start_ist = ensure_ist(datetime.fromisoformat(start))
            end_ist = ensure_ist(datetime.fromisoformat(end))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid ISO timestamp") from exc

        with session_scope(orch.engine) as session:
            return generate_data_quality_report(
                session=session,
                calendar=orch.calendar,
                start_ist=start_ist,
                end_ist=end_ist,
                contract_kind=contract_kind,  # type: ignore[arg-type]
            )

    # ── Section 15 Institutional Market, Chain, Predictions, Signals & Backtest APIs ─
    @app.get("/api/market/overview")
    def api_market_overview() -> dict[str, object]:
        rate_limiter.acquire()
        return orch.get_market_overview()

    @app.get("/api/market/nifty")
    def api_market_nifty() -> dict[str, object]:
        overview = orch.get_market_overview()
        return {
            "data_mode": overview["data_mode"],
            "is_demo": overview["is_demo"],
            "nifty": overview["nifty"],
            "candles": overview["candles"],
        }

    @app.get("/api/market/breadth")
    def api_market_breadth() -> dict[str, object]:
        overview = orch.get_market_overview()
        tech = orch.get_technicals_payload()
        return {
            "data_mode": overview["data_mode"],
            "is_demo": overview["is_demo"],
            "breadth": overview["breadth"],
            "technicals": tech,
        }

    @app.get("/api/options/chain")
    def api_options_chain(
        moneyness: str = Query("ALL", pattern="^(ALL|ITM|ATM|OTM)$"),
        strike_min: Optional[float] = Query(None),
        strike_max: Optional[float] = Query(None),
    ) -> dict[str, object]:
        return orch.get_options_chain_payload(
            moneyness=moneyness, strike_min=strike_min, strike_max=strike_max
        )

    @app.get("/api/options/greeks")
    def api_options_greeks(
        strike: Optional[float] = Query(None),
        option_type: Literal["CE", "PE"] = Query("CE"),
    ) -> dict[str, object]:
        return orch.get_greeks_and_scenarios(strike=strike, option_type=option_type)

    @app.get("/api/options/volatility")
    def api_options_volatility() -> dict[str, object]:
        return orch.get_volatility_payload()

    @app.get("/api/predictions")
    def api_predictions() -> dict[str, object]:
        preds, _ = orch.get_predictions_and_signals()
        return {"data_mode": orch.data_mode, "is_demo": orch.is_demo, "predictions": preds}

    @app.get("/api/predictions/{horizon}")
    def api_prediction_by_horizon(horizon: str) -> dict[str, object]:
        if horizon not in HORIZONS:
            raise HTTPException(status_code=404, detail=f"Unknown horizon '{horizon}'")
        preds, _ = orch.get_predictions_and_signals()
        item = next((p for p in preds if p["horizon"] == horizon), None)
        if item is None:
            raise HTTPException(status_code=404, detail="Prediction unavailable")
        return item

    @app.get("/api/signals")
    def api_signals(
        horizon: Optional[str] = Query(None),
        action: Optional[str] = Query(None),
    ) -> dict[str, object]:
        _, signals = orch.get_predictions_and_signals()
        if horizon:
            signals = [s for s in signals if s["horizon"] == horizon]
        if action:
            signals = [s for s in signals if s["action"] == action]
        return {"data_mode": orch.data_mode, "is_demo": orch.is_demo, "signals": signals}

    @app.get("/api/signals/{signal_id}")
    def api_signal_by_id(signal_id: str) -> dict[str, object]:
        sig = orch._signal_history.get(signal_id)
        if sig is None:
            raise HTTPException(status_code=404, detail="Signal not found")
        return {
            "signal_id": sig.signal_id,
            "prediction_id": sig.prediction_id,
            "decision_time": sig.decision_time.isoformat(),
            "horizon": sig.horizon,
            "action": sig.action,
            "instrument": sig.instrument,
            "stop_loss": sig.stop_loss,
            "target_1": sig.target_1,
            "target_2": sig.target_2,
            "model_version": sig.model_version,
            "feature_hash": sig.feature_hash,
            "reasons": sig.reasons,
            "invalidation_conditions": sig.invalidation_conditions,
        }

    @app.get("/api/backtesting/results")
    def api_backtesting_results() -> dict[str, object]:
        return orch.get_backtesting_summary()

    @app.get("/api/models/performance")
    def api_models_performance() -> dict[str, object]:
        return orch.get_model_performance_payload()

    @app.post("/api/models/train-short-term")
    def api_train_short_term_models(fetch_live: bool = Query(False)) -> dict[str, object]:
        rate_limiter.acquire()
        bundle = orch.train_short_term_models(fetch_live=fetch_live)
        return {
            "status": "TRAINED",
            "schema_version": bundle["schema_version"],
            "generated_at_ist": bundle["generated_at_ist"],
            "horizons": {
                h: {
                    "model_version": info["model_version"],
                    "promoted": info["promoted"],
                    "promotion_reason": info["promotion_reason"],
                    "test": info["metrics"]["test"],
                    "holdout": info["metrics"]["holdout"],
                }
                for h, info in bundle["horizons"].items()
            },
        }

    @app.get("/api/system/data-health")
    def api_system_data_health() -> dict[str, object]:
        return orch.get_data_health_payload()

    @app.get("/api/events")
    def api_events() -> dict[str, object]:
        now_ist = datetime.now(tz=IST)
        macro = load_dated_macro_events(orch.rules, decision_time=now_ist)
        sample_news = orch.news_analyzer.analyze_headline(
            news_id="NEWS-POLICY-NOTE",
            headline="RBI MPC keeps stance calibrated on inflation trajectory",
            event_time=now_ist,
            known_at=now_ist,
        )
        return {
            "macro_events": [m.model_dump(mode="json") for m in macro],
            "news_events": [sample_news.__dict__],
        }

    # ── Simulated Paper-Trading Controls (Never executes live orders) ────────
    @app.get("/api/paper/portfolio")
    def api_paper_portfolio() -> dict[str, object]:
        return {
            "capital_inr": orch.paper_ledger.capital_inr,
            "kill_switch_active": orch.paper_ledger.kill_switch_active,
            "kill_switch_reason": orch.paper_ledger.kill_switch_reason,
            "positions": [
                {
                    "trade_id": p.trade_id,
                    "signal_id": p.signal_id,
                    "instrument": p.instrument,
                    "lots": p.lots,
                    "lot_size": p.lot_size,
                    "entry_price": p.entry_price,
                    "exit_price": p.exit_price,
                    "stop_loss": p.stop_loss,
                    "target_1": p.target_1,
                    "net_pnl_inr": p.net_pnl_inr,
                    "status": p.status,
                }
                for p in orch.paper_ledger.positions
            ],
        }

    @app.post("/api/paper/trades")
    def api_paper_open_trade(req: PaperTradeRequest) -> dict[str, object]:
        try:
            pos = orch.paper_ledger.open_paper_trade(
                opened_at=datetime.now(tz=IST),
                instrument=req.instrument,
                instrument_kind=req.instrument_kind,
                entry_price=req.entry_price,
                stop_loss=req.stop_loss,
                target_1=req.target_1,
                delta=req.delta,
                underlying_price=req.underlying_price,
                lots=req.lots,
                signal_id=req.signal_id,
                is_demo=orch.is_demo,
            )
        except RiskLimitBlockedError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"status": "OPENED_PAPER_ONLY", "trade_id": pos.trade_id, "lots": pos.lots, "lot_size": pos.lot_size}

    @app.post("/api/paper/kill-switch")
    def api_paper_kill_switch(req: KillSwitchRequest) -> dict[str, object]:
        if req.active:
            orch.paper_ledger.activate_kill_switch(req.reason)
        else:
            orch.paper_ledger.deactivate_kill_switch()
        return {
            "kill_switch_active": orch.paper_ledger.kill_switch_active,
            "reason": orch.paper_ledger.kill_switch_reason,
        }

    # ── Grounded Model-Only Prediction Chatbot ───────────────────────────────
    @app.get("/api/chat/capabilities")
    def api_chat_capabilities() -> dict[str, object]:
        return {
            "local_llm_enabled": settings.local_llm_enabled,
            "local_llm_model": settings.local_llm_model,
            "local_llm_fallback_model": settings.local_llm_fallback_model,
            "trade_view_enabled": settings.trade_view_enabled,
        }

    # ── Phase 32: Local-Only Paper-Trade View (strictly off by default) ──────
    def _require_trade_view_enabled() -> None:
        if not settings.trade_view_enabled:
            raise HTTPException(
                status_code=403,
                detail="Paper-trade view is disabled (TRADE_VIEW_ENABLED=false).",
            )

    @app.get("/api/trade-view")
    def api_trade_view(horizon: str = Query("15m")) -> dict[str, object]:
        _require_trade_view_enabled()
        rate_limiter.acquire()
        return orch.get_paper_trade_view(horizon=horizon, log_view=True)

    @app.get("/api/trade-view/history")
    def api_trade_view_history(
        horizon: Optional[str] = Query(None),
        limit: int = Query(50, ge=1, le=200),
    ) -> dict[str, object]:
        _require_trade_view_enabled()
        return orch.get_paper_trade_view_history(horizon=horizon, limit=limit)

    @app.post("/api/trade-view/reword")
    def api_trade_view_reword(req: TradeViewRewordRequest) -> dict[str, object]:
        _require_trade_view_enabled()
        rate_limiter.acquire()
        return orch.reword_paper_trade_view(horizon=req.horizon)

    @app.post("/api/chat")
    def api_prediction_chat(req: ChatQueryRequest) -> dict[str, object]:
        rate_limiter.acquire()
        return orch.answer_prediction_question(
            question=req.question,
            horizon_hint=req.horizon,
            use_local_llm=req.use_local_llm,
        )

    # ── WebSocket Live Updates Hub ───────────────────────────────────────────
    @app.websocket("/ws/live")
    async def ws_live(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            while True:
                overview = orch.get_market_overview()
                preds, sigs = orch.get_predictions_and_signals()
                health_info = orch.get_data_health_payload()
                await websocket.send_json(
                    {
                        "timestamp_ist": overview["as_of_ist"],
                        "data_mode": overview["data_mode"],
                        "is_demo": overview["is_demo"],
                        "nifty": overview["nifty"],
                        "india_vix": overview["india_vix"],
                        "regime": overview["regime"],
                        "options_summary": overview["options_summary"],
                        "predictions": preds,
                        "signals": sigs,
                        "data_health": health_info,
                    }
                )
                await asyncio.sleep(2.0)
        except WebSocketDisconnect:
            return

    return app


app = create_app()
