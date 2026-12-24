"""Phase 29 TDD tests: offline Ollama local LLM rewriter, fact sheet, validator, and Gemini header/validator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest
from fastapi.testclient import TestClient

from nifty_fno.api.main import create_app
from nifty_fno.chat.assistant import ModelPredictionChatbot
from nifty_fno.settings import AppSettings


def _sample_context() -> dict[str, Any]:
    return {
        "overview": {
            "as_of_ist": "2026-12-17T14:22:00+05:30",
            "data_mode": "DEMO",
            "is_demo": True,
            "nifty": {"spot": 25645.25, "futures_basis": 42.0},
            "india_vix": 14.12,
            "regime": {"label": "RANGE_BOUND"},
            "breadth": {"status": "OK", "advancing": 4, "declining": 3, "coverage_count": 7},
        },
        "chain": {"analytics": {"pcr_oi": 0.92, "max_pain": 25700, "atm_straddle": 180.0}},
        "volatility": {"atm_iv": 0.141, "forecasts": {"har_rv_annual_vol": 0.132}},
        "technicals": {"latest": {"rsi_14": 52.3}, "active_patterns": []},
        "predictions": [
            {
                "horizon": "15m",
                "holding_label": "15 min",
                "available": True,
                "prob_up": 0.364,
                "prob_sideways": 0.412,
                "prob_down": 0.224,
                "expected_range_pts": 47.0,
                "skill_verdict": "NO_SKILL",
                "model_version": "st-15m-v1",
            }
        ],
        "signals": [
            {
                "horizon": "15m",
                "action": "NO_TRADE",
                "reasons": [
                    "NO_TRADE: skill_verdict=NO_DEMONSTRATED_SKILL; insufficient directional edge after costs"
                ],
            }
        ],
        "performance": {"models": []},
        "backtest": {"summary": {"trades_count": 0}},
    }


def test_build_fact_sheet_compact_and_jargon_free() -> None:
    from nifty_fno.chat.local_llm import build_fact_sheet

    ctx = _sample_context()
    fs = build_fact_sheet(
        question="What is the 15m prediction?",
        horizon="15m",
        prediction=ctx["predictions"][0],
        signal=ctx["signals"][0],
        overview=ctx["overview"],
    )
    assert len(fs) <= 13
    dumped = json.dumps(fs)
    for forbidden in ("NO_DEMONSTRATED_SKILL", "skill_verdict", "NO_SKILL", "chain", "backtest", "performance"):
        assert forbidden not in dumped, f"Internal/raw token leaked into fact sheet: {forbidden}"
    assert fs["prob_up_pct"] == pytest.approx(36.4, abs=0.1)
    assert fs["prob_flat_pct"] == pytest.approx(41.2, abs=0.1)
    assert fs["prob_down_pct"] == pytest.approx(22.4, abs=0.1)
    assert fs["data_mode"] == "demo"
    assert len(fs["reasons"]) <= 2


def test_validate_rewritten_answer_enforces_grounding_safety_and_length() -> None:
    from nifty_fno.chat.local_llm import build_fact_sheet, validate_rewritten_answer

    ctx = _sample_context()
    fs = build_fact_sheet(
        question="What is the 15m outlook?",
        horizon="15m",
        prediction=ctx["predictions"][0],
        signal=ctx["signals"][0],
        overview=ctx["overview"],
    )

    ok, err = validate_rewritten_answer(
        "The 15m odds lean flat (41.2%) over up (36.4%) and down (22.4%).\n"
        "- Spot is near 25,645 with an expected corridor of 25,598-25,692 (±47 pts).",
        fs,
        signal_action="NO_TRADE",
    )
    assert ok is True, f"Expected valid answer, got: {err}"

    # Invented number must fail
    ok_num, reason_num = validate_rewritten_answer(
        "The model projects a move to 26,150 with 78.5% upside.",
        fs,
        signal_action="NO_TRADE",
    )
    assert ok_num is False
    assert "number" in (reason_num or "").lower()

    # Prescriptive advice must fail
    for bad in [
        "Buy the call option right now near 25,645.",
        "Sell puts for a guaranteed return.",
        "Set your target at 25,692.",
        "Use a stop loss below 25,598.",
        "This is a sure shot move.",
    ]:
        ok_adv, _ = validate_rewritten_answer(bad, fs, signal_action="NO_TRADE")
        assert ok_adv is False, f"Expected rejection for advice: {bad}"

    # Contradicting signal must fail
    ok_dir, _ = validate_rewritten_answer(
        "There is an active bullish signal, enter a call immediately.",
        fs,
        signal_action="NO_TRADE",
    )
    assert ok_dir is False

    # Contradicting probabilities must fail
    ok_prob, _ = validate_rewritten_answer(
        "NIFTY is likely to fall because downside odds dominate.",
        fs,
        signal_action="NO_TRADE",
    )
    assert ok_prob is False

    # Length cap must fail
    ok_len, _ = validate_rewritten_answer("word " * 250, fs, signal_action="NO_TRADE")
    assert ok_len is False


def test_ollama_rewriter_request_contract_and_code_owned_header(monkeypatch: pytest.MonkeyPatch) -> None:
    from nifty_fno.chat.local_llm import OllamaLocalRewriter

    captured: dict[str, Any] = {}

    def fake_post(self: httpx.Client, url: str, **kwargs: Any) -> httpx.Response:
        captured["url"] = url
        captured["json"] = kwargs.get("json")
        content = json.dumps(
            {
                "summary": "The 15m outlook leans mostly flat near 25,645.",
                "bullets": [
                    "Odds: 36.4% up, 41.2% flat, and 22.4% down.",
                    "Expected corridor: 25,598 to 25,692 (±47 pts).",
                ],
            }
        )
        return httpx.Response(200, json={"message": {"content": content}})

    monkeypatch.setattr(httpx.Client, "post", fake_post)

    rewriter = OllamaLocalRewriter(
        base_url="http://127.0.0.1:11434",
        model="qwen3.5:4b",
        timeout_sec=10.0,
        keep_alive="10m",
    )
    bot = ModelPredictionChatbot(
        local_llm_enabled=True,
        local_rewriter=rewriter,
    )
    ans = bot.answer(
        question="What is the 15m prediction?",
        context=_sample_context(),
        use_local_llm=True,
    )
    assert ans.mode == "LOCAL_LLM"
    assert ans.grounded is True
    assert ans.original_answer is not None
    assert "not yet shown reliable out-of-sample skill" in ans.answer.lower()
    assert "no trade" in ans.answer.lower()
    assert captured["url"] == "http://127.0.0.1:11434/api/chat"
    body = captured["json"]
    assert body["model"] == "qwen3.5:4b"
    assert body["think"] is False
    assert body["stream"] is False
    assert body["keep_alive"] == "10m"
    assert body["options"]["temperature"] == 0
    assert body["options"]["num_ctx"] == 4096
    assert body["options"]["num_predict"] == 200
    assert isinstance(body["format"], dict) and body["format"].get("type") == "object"


def test_ollama_rewriter_falls_back_on_failure_timeout_and_invalid_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from nifty_fno.chat.local_llm import OllamaLocalRewriter

    scenarios = [
        lambda *a, **k: (_ for _ in ()).throw(httpx.ConnectError("refused")),
        lambda *a, **k: (_ for _ in ()).throw(httpx.ReadTimeout("timeout")),
        lambda *a, **k: httpx.Response(200, json={"message": {"content": "not json"}}),
        lambda *a, **k: httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps(
                        {
                            "summary": "Buy now for a guaranteed rally to 27,000!",
                            "bullets": [],
                        }
                    )
                }
            },
        ),
    ]
    for fake in scenarios:
        monkeypatch.setattr(httpx.Client, "post", fake)
        bot = ModelPredictionChatbot(
            local_llm_enabled=True,
            local_rewriter=OllamaLocalRewriter(base_url="http://127.0.0.1:11434", model="qwen3.5:4b"),
        )
        ans = bot.answer(
            question="What is the 15m prediction?",
            context=_sample_context(),
            use_local_llm=True,
        )
        assert ans.mode == "DETERMINISTIC_GROUNDED"
        assert ans.grounded is True
        assert "27,000" not in ans.answer


def test_gemini_uses_header_key_and_shared_validator(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    def fake_bad_post(self: httpx.Client, url: str, **kwargs: Any) -> httpx.Response:
        calls.append({"url": url, "headers": kwargs.get("headers") or {}})
        # Invented target + buy advice must be rejected by shared validator
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "Buy the call now for a guaranteed target of 29,999."}
                            ]
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr(httpx.Client, "post", fake_bad_post)
    bot = ModelPredictionChatbot(gemini_api_key="test-secret-key", gemini_model="gemini-2.5-flash")
    ans = bot.answer(question="What is the 15m prediction?", context=_sample_context())

    assert len(calls) == 1
    assert "?key=" not in calls[0]["url"]
    assert "test-secret-key" not in calls[0]["url"]
    assert calls[0]["headers"].get("x-goog-api-key") == "test-secret-key"
    assert ans.mode == "DETERMINISTIC_GROUNDED"
    assert "29,999" not in ans.answer

    def fake_good_post(self: httpx.Client, url: str, **kwargs: Any) -> httpx.Response:
        calls.append({"url": url, "headers": kwargs.get("headers") or {}})
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": "The 15m model leans flat (41.2%) near 25,645.\n- Up odds: 36.4%\n- Down odds: 22.4%"
                                }
                            ]
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr(httpx.Client, "post", fake_good_post)
    ans_ok = bot.answer(question="What is the 15m prediction?", context=_sample_context())
    assert ans_ok.mode == "GEMINI_GROUNDED"
    assert "41.2%" in ans_ok.answer


def test_api_chat_exposes_capabilities_and_respects_local_llm_flag(tmp_path: Path) -> None:
    settings = AppSettings(
        data_provider="demo",
        demo_mode=True,
        local_llm_enabled=False,
        database_url=f"sqlite:///{(tmp_path / 'p29.db').as_posix()}",
        parquet_data_dir=tmp_path / "parquet",
        model_artifacts_dir=tmp_path / "models",
        mlflow_tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
    )
    client = TestClient(create_app(settings))
    cap = client.get("/api/chat/capabilities")
    assert cap.status_code == 200
    assert cap.json()["local_llm_enabled"] is False
    assert cap.json()["local_llm_model"] == "qwen3.5:4b"

    resp = client.post(
        "/api/chat",
        json={"question": "What is the 15m prediction?", "use_local_llm": True},
    )
    assert resp.status_code == 200
    assert resp.json()["mode"] == "DETERMINISTIC_GROUNDED"
