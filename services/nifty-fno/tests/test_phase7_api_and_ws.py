"""Integration tests for all Section 15 REST endpoints, paper controls, and WS /ws/live."""

from pathlib import Path
from fastapi.testclient import TestClient

from nifty_fno.api.main import create_app
from nifty_fno.settings import AppSettings


SERVICE_ROOT = Path(__file__).resolve().parents[1]
RULES_DIR = SERVICE_ROOT / "config" / "rules"
REPLAY_DIR = Path(__file__).resolve().parent / "fixtures" / "synthetic_replay"


def test_all_section15_rest_and_websocket_endpoints(tmp_path: Path) -> None:
    settings = AppSettings(
        rules_dir=RULES_DIR,
        replay_data_dir=REPLAY_DIR,
        data_provider="demo",
        demo_mode=True,
        database_url=f"sqlite:///{(tmp_path / 'api_full.db').as_posix()}",
    )
    app = create_app(settings)
    client = TestClient(app)

    for path in (
        "/api/market/overview",
        "/api/market/nifty",
        "/api/market/breadth",
        "/api/options/chain",
        "/api/options/greeks",
        "/api/options/volatility",
        "/api/predictions",
        "/api/predictions/15m",
        "/api/signals",
        "/api/backtesting/results",
        "/api/models/performance",
        "/api/system/data-health",
        "/api/events",
        "/api/paper/portfolio",
    ):
        res = client.get(path)
        assert res.status_code == 200, f"{path} failed: {res.text}"

    preds = client.get("/api/predictions").json()["predictions"]
    assert len(preds) == 9
    assert {p["horizon"] for p in preds} == {
        "1m", "5m", "15m", "30m", "60m", "intraday", "1d", "3d", "7d"
    }

    # Verify demo mode honesty: never labelled LIVE
    health_data = client.get("/api/system/data-health").json()
    assert health_data["is_demo"] is True
    assert health_data["data_mode"] == "DEMO"

    # Paper trade endpoint opens cleanly and kill switch blocks
    open_res = client.post(
        "/api/paper/trades",
        json={
            "instrument": "NIFTY-22DEC26-24800-CE",
            "instrument_kind": "OPTIDX",
            "entry_price": 140.0,
            "stop_loss": 112.0,
            "target_1": 180.0,
            "delta": 0.5,
            "underlying_price": 24800.0,
            "lots": 1,
        },
    )
    assert open_res.status_code == 200
    assert open_res.json()["status"] == "OPENED_PAPER_ONLY"

    client.post("/api/paper/kill-switch", json={"active": True, "reason": "API test lock"})
    blk_res = client.post(
        "/api/paper/trades",
        json={
            "instrument": "NIFTY-22DEC26-24800-CE",
            "instrument_kind": "OPTIDX",
            "entry_price": 140.0,
            "stop_loss": 112.0,
            "target_1": 180.0,
            "delta": 0.5,
            "underlying_price": 24800.0,
            "lots": 1,
        },
    )
    assert blk_res.status_code == 400 and "Kill switch" in blk_res.json()["detail"]

    # WebSocket live frame verification
    with client.websocket_connect("/ws/live") as ws:
        msg = ws.receive_json()
        assert msg["is_demo"] is True
        assert "nifty" in msg and len(msg["predictions"]) == 9 and len(msg["signals"]) == 9
