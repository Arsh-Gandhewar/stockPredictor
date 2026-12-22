"""Phase 23 TDD tests (G1):
- `daily-job` logs predictions for EVERY horizon on a trading day (including NO_SKILL models)
  and exits non-zero if 0 predictions are logged on a trading day.
- `GET /api/system/live-evidence` returns logged/resolved per horizon, last_run, staleness, next_checkpoint.
- `estimate_spread_model` computes spread % of mid by moneyness/time/DTE; replay/loader uses it ONLY
  when `recorded_sessions >= 60`, else keeps 1% labeled `"ASSUMED"`.
"""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
import json

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from nifty_fno.api.main import create_app
from nifty_fno.backtest.option_bhavcopy_replay import resolve_slippage_from_spread_model
from nifty_fno.models.time_contracts import IST
from nifty_fno.ops.daily_job import ensure_daily_job_logged_on_trading_day


def test_daily_job_nonzero_exit_when_zero_logged_on_trading_day() -> None:
    with pytest.raises(RuntimeError, match="0 predictions logged"):
        ensure_daily_job_logged_on_trading_day(
            trade_date=date(2026, 12, 18),  # Friday trading day
            is_trading_day=True,
            logged_count=0,
        )
    # Non-trading day or >= 1 logged does not raise
    ensure_daily_job_logged_on_trading_day(trade_date=date(2026, 12, 19), is_trading_day=False, logged_count=0)
    ensure_daily_job_logged_on_trading_day(trade_date=date(2026, 12, 18), is_trading_day=True, logged_count=4)


def test_live_evidence_endpoint_returns_per_horizon_telemetry() -> None:
    app = create_app()
    client = TestClient(app)
    resp = client.get("/api/system/live-evidence")
    assert resp.status_code == 200
    body = resp.json()
    assert "horizons" in body
    assert "last_run" in body
    assert "next_checkpoint" in body
    for h in ("15m", "30m", "60m", "1d"):
        assert h in body["horizons"]
        assert "logged" in body["horizons"][h]
        assert "resolved" in body["horizons"][h]


def test_spread_model_gate_60_sessions(tmp_path: Path) -> None:
    p_low = tmp_path / "spread_low.json"
    p_low.write_text(json.dumps({"recorded_sessions": 12, "overall_median_half_spread_pct": 0.004}), encoding="utf-8")
    slip_low, label_low = resolve_slippage_from_spread_model(p_low, min_sessions=60, fallback_pct=0.01)
    assert slip_low == pytest.approx(0.01)
    assert label_low == "ASSUMED"

    p_ok = tmp_path / "spread_ok.json"
    p_ok.write_text(json.dumps({"recorded_sessions": 65, "overall_median_half_spread_pct": 0.0042}), encoding="utf-8")
    slip_ok, label_ok = resolve_slippage_from_spread_model(p_ok, min_sessions=60, fallback_pct=0.01)
    assert slip_ok == pytest.approx(0.0042)
    assert label_ok == "MEASURED_QUOTES"
