"""Tests for Phase 0 adapters, credential-free replay, zero-lookahead, and read-only safety."""

from datetime import date, datetime
import json
from pathlib import Path
import httpx
import pytest

from nifty_fno.adapters.base import AdapterError, MarketDataAdapter
from nifty_fno.adapters.groww_adapter import GrowwReadOnlyAdapter, SlidingWindowRateLimiter
from nifty_fno.adapters.replay_adapter import ReplayAdapter
from nifty_fno.api.main import create_app
from nifty_fno.config_loader import DatedRuleResolver
from nifty_fno.models.time_contracts import (
    IST,
    LookaheadViolationError,
    PointInTimeRecord,
    assert_no_lookahead,
    filter_known_at,
)
from nifty_fno.settings import AppSettings


SERVICE_ROOT = Path(__file__).resolve().parents[1]
RULES_DIR = SERVICE_ROOT / "config" / "rules"
REPLAY_DIR = Path(__file__).resolve().parent / "fixtures" / "synthetic_replay"


def test_replay_adapter_works_without_credentials() -> None:
    rules = DatedRuleResolver(RULES_DIR)
    adapter = ReplayAdapter(REPLAY_DIR, rules)

    as_of = datetime.fromisoformat("2026-12-16T09:16:10+05:30")
    fut = adapter.fetch_futures_quote(date(2026, 12, 29), as_of=as_of)
    chain = adapter.fetch_option_chain(date(2026, 12, 29), as_of=as_of)
    vix = adapter.fetch_vix(as_of=as_of)

    assert fut.ltp == pytest.approx(24868.0)
    assert fut.event_time <= as_of
    assert fut.known_at <= as_of
    assert len(chain) == 2
    assert all(row.known_at <= as_of for row in chain)
    # 2026-12-16 EOD VIX known_at is 18:00 IST, so at 09:16 IST we only see 2026-12-15!
    assert vix is not None
    assert vix.trade_date == date(2026, 12, 15)


def test_temporal_contracts_reject_naive_and_lookahead() -> None:
    with pytest.raises(ValueError, match="Naive datetime"):
        PointInTimeRecord(
            event_time=datetime(2026, 12, 16, 9, 15),
            known_at=datetime(2026, 12, 16, 9, 16),
        )

    with pytest.raises(ValueError, match="cannot precede event_time"):
        PointInTimeRecord(
            event_time=datetime.fromisoformat("2026-12-16T09:20:00+05:30"),
            known_at=datetime.fromisoformat("2026-12-16T09:19:00+05:30"),
        )

    rec_early = PointInTimeRecord(
        event_time=datetime.fromisoformat("2026-12-16T08:00:00+05:30"),
        known_at=datetime.fromisoformat("2026-12-16T08:30:00+05:30"),
    )
    rec_future = PointInTimeRecord(
        event_time=datetime.fromisoformat("2026-12-16T09:15:00+05:30"),
        known_at=datetime.fromisoformat("2026-12-16T09:15:05+05:30"),
    )
    decision_time = datetime.fromisoformat("2026-12-16T08:45:00+05:30")
    kept = filter_known_at([rec_early, rec_future], decision_time)
    assert kept == [rec_early]

    with pytest.raises(LookaheadViolationError):
        assert_no_lookahead([rec_early, rec_future], decision_time)


def test_zero_order_placement_methods_and_secret_masking(tmp_path: Path) -> None:
    forbidden_tokens = ("place_order", "modify_order", "cancel_order", "submit_order")
    for cls in (MarketDataAdapter, ReplayAdapter, GrowwReadOnlyAdapter):
        attrs = " ".join(dir(cls)).lower()
        for tok in forbidden_tokens:
            assert tok not in attrs

    settings = AppSettings(
        rules_dir=RULES_DIR,
        replay_data_dir=REPLAY_DIR,
        database_url=f"sqlite:///{(tmp_path / 'safe.db').as_posix()}",
        groww_access_token="super-secret-token-value-123",
    )
    summary_str = json.dumps(settings.safe_summary())
    assert "super-secret-token-value-123" not in summary_str

    app = create_app(settings)
    paths = [getattr(r, "path", "") for r in app.routes]
    assert not any("order" in p.lower() for p in paths)


def test_groww_adapter_mocked_http_parsing_rate_limit_and_429() -> None:
    calls: list[str] = []
    attempt_counter = {"chain": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path.endswith("/option-chain/exchange/NSE/underlying/NIFTY"):
            attempt_counter["chain"] += 1
            if attempt_counter["chain"] == 1:
                return httpx.Response(429, headers={"Retry-After": "0.0"})
            return httpx.Response(
                200,
                json={
                    "status": "SUCCESS",
                    "payload": {
                        "timestamp": 1797400500000,
                        "underlying_ltp": 24820.5,
                        "futures_ltp": 24872.0,
                        "strikes": {
                            "24850": {
                                "CE": {
                                    "ltp": 144.0,
                                    "bid_price": 143.5,
                                    "ask_price": 144.5,
                                    "open_interest": 4500000,
                                    "oi_change": 125000,
                                    "volume": 65000,
                                    "greeks": {"iv": 0.132, "delta": 0.52, "gamma": 0.001, "theta": -9.1, "vega": 11.2},
                                },
                                "PE": {
                                    "ltp": 128.0,
                                    "open_interest": 4100000,
                                },
                            }
                        },
                    },
                },
            )
        if request.url.path.endswith("/instrument.csv"):
            return httpx.Response(
                200,
                text="exchange,exchange_token,trading_symbol,groww_symbol,instrument_type\n"
                "NSE,12345,NIFTY26DECFUT,NSE-NIFTY-29Dec26-FUT,FUTIDX\n",
            )
        return httpx.Response(404)

    clock_val = {"t": 100.0}
    sleeps: list[float] = []
    limiter = SlidingWindowRateLimiter(
        max_calls=2,
        period_seconds=60.0,
        clock=lambda: clock_val["t"],
        sleeper=lambda s: sleeps.append(s),
    )
    settings = AppSettings(
        rules_dir=RULES_DIR,
        data_provider="groww",
        groww_access_token="mock-token-only",
    )
    client = httpx.Client(transport=httpx.MockTransport(handler))
    adapter = GrowwReadOnlyAdapter(settings, DatedRuleResolver(RULES_DIR), client=client, rate_limiter=limiter)

    chain = adapter.fetch_option_chain(date(2026, 12, 29), as_of=datetime(2026, 12, 16, 11, 25, tzinfo=IST))
    assert len(chain) == 2
    assert chain[0].lot_size == 65
    assert chain[0].spot_price == pytest.approx(24820.5)
    assert any(c.option_type == "CE" and c.iv == pytest.approx(0.132) for c in chain)
    assert any(c.option_type == "PE" and c.iv is None for c in chain)

    gift = adapter.check_gift_nifty(as_of=datetime(2026, 12, 16, 11, 25, tzinfo=IST))
    assert gift.status == "UNAVAILABLE"
    assert "absent" in (gift.unavailable_reason or "").lower()
    # Third acquire within same monotonic clock triggered rate-limiter wait cleanly
    assert len(sleeps) >= 1


def test_groww_adapter_requires_credentials_when_called_live() -> None:
    settings = AppSettings(rules_dir=RULES_DIR, groww_access_token=None, groww_api_key=None)
    adapter = GrowwReadOnlyAdapter(settings, DatedRuleResolver(RULES_DIR))
    with pytest.raises(AdapterError, match="credentials missing"):
        adapter.fetch_spot_quote()
