"""Read-only FastAPI endpoints for Phase 0/1 rules, sources, and data quality reporting."""

from datetime import date, datetime
from fastapi import FastAPI, HTTPException, Query

from nifty_fno.calendar_rules import NSEExpiryCalendar
from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.db.session import create_db_engine, init_db, session_scope
from nifty_fno.models.market_records import DataQualityReport
from nifty_fno.models.time_contracts import ensure_ist
from nifty_fno.recorder.quality_report import generate_data_quality_report
from nifty_fno.settings import AppSettings, get_settings


def create_app(custom_settings: AppSettings | None = None) -> FastAPI:
    settings = custom_settings or get_settings()
    rules = DatedRuleResolver(settings.rules_dir)
    calendar = NSEExpiryCalendar(rules)
    engine = create_db_engine(settings.database_url)
    init_db(engine)

    app = FastAPI(
        title="NIFTY 50 F&O Research & Decision-Support API",
        version="0.1.0",
        description="Read-only research, ingestion audit, and paper-trading analytics API.",
    )
    app.state.settings = settings
    app.state.rules = rules
    app.state.calendar = calendar
    app.state.db_engine = engine

    @app.get("/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "config": settings.safe_summary(),
        }

    @app.get("/api/v1/rules/{trade_date}")
    def get_rules_for_date(trade_date: date) -> dict[str, object]:
        lot_rule = rules.get_lot_size_rule(trade_date)
        exp_rule = rules.get_expiry_rule(trade_date)
        sess_rule = rules.get_session_rule(trade_date)
        chg_rule = rules.get_charges_rule(trade_date)
        return {
            "as_of_date": trade_date.isoformat(),
            "is_trading_day": calendar.is_trading_day(trade_date),
            "is_expiry_day": calendar.is_expiry_day(trade_date),
            "active_weekly_expiry": calendar.get_weekly_expiry(trade_date).isoformat(),
            "active_monthly_expiry": calendar.get_active_monthly_expiry(trade_date).isoformat(),
            "lot_size": lot_rule.lot_size,
            "strike_step": lot_rule.strike_step,
            "expiry_rule": exp_rule.__dict__,
            "session_rule": sess_rule.__dict__,
            "charges_rule": chg_rule.__dict__,
        }

    @app.get("/api/v1/sources")
    def get_sources_registry() -> dict[str, object]:
        return rules.get_sources_registry()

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
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        with session_scope(engine) as session:
            return generate_data_quality_report(
                session=session,
                calendar=calendar,
                start_ist=start_ist,
                end_ist=end_ist,
                contract_kind=contract_kind,  # type: ignore[arg-type]
            )

    return app


app = create_app()
