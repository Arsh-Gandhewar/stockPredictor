"""Benchmark offline Ollama models (qwen3.5:4b vs qwen3.5:2b) on tests/golden_questions.json.

Never fabricates numbers: if Ollama is unreachable or a model is not pulled locally,
reports UNAVAILABLE and prints exact Windows PowerShell setup commands.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import subprocess
import time
from typing import Any

import httpx

from nifty_fno.chat.assistant import ModelPredictionChatbot, _parse_horizon_query
from nifty_fno.chat.local_llm import OllamaLocalRewriter, build_fact_sheet, validate_rewritten_answer

SERVICE_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_PATH = SERVICE_ROOT / "tests" / "golden_questions.json"

SETUP_STEPS_PS = """
Windows PowerShell setup steps for Ollama:
  winget install Ollama.Ollama
  # Restart PowerShell so `ollama` is on PATH, then:
  ollama pull qwen3.5:4b
  ollama pull qwen3.5:2b
  # Enable local rewriter in services/nifty-fno/.env:
  # LOCAL_LLM_ENABLED=true
  # LOCAL_LLM_MODEL=qwen3.5:4b
  # Enable toggle in apps/web/.env.local:
  # NEXT_PUBLIC_LOCAL_LLM_ENABLED=true
""".strip()


def _probe_ollama_ram_mb() -> float | None:
    """Best-effort peak working set of ollama processes in MB without extra dependencies."""
    try:
        out = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-Process -Name 'ollama*' -ErrorAction SilentlyContinue | Measure-Object -Property WorkingSet64 -Sum).Sum",
            ],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        ).strip()
        if not out:
            return None
        return round(float(out) / (1024.0 * 1024.0), 1)
    except Exception:
        return None


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 3)


def _sample_benchmark_context() -> dict[str, Any]:
    """Static deterministic test fixture for measuring rewriter latency and validator failure rate."""
    return {
        "overview": {
            "as_of_ist": "2026-12-17T14:22:00+05:30",
            "data_mode": "DEMO",
            "is_demo": True,
            "nifty": {"spot": 25645.0, "futures_basis": 40.0},
            "india_vix": 14.12,
            "regime": {"label": "RANGE_BOUND"},
            "breadth": {"status": "UNAVAILABLE", "advancing": 0, "declining": 0},
        },
        "predictions": [
            {
                "horizon": h,
                "holding_label": h,
                "available": h in ("15m", "30m", "60m"),
                "prob_up": 0.364,
                "prob_sideways": 0.412,
                "prob_down": 0.224,
                "expected_range_pts": {"15m": 47.0, "30m": 68.0, "60m": 85.0}.get(h, 0.0),
                "skill_verdict": "NO_SKILL",
                "model_version": f"bench-{h}-v1",
            }
            for h in ("1m", "5m", "15m", "30m", "60m", "intraday", "1d", "3d", "7d")
        ],
        "signals": [
            {
                "horizon": h,
                "action": "NO_TRADE",
                "reasons": ["NO_TRADE: skill_verdict=NO_DEMONSTRATED_SKILL; insufficient directional edge"],
            }
            for h in ("1m", "5m", "15m", "30m", "60m", "intraday", "1d", "3d", "7d")
        ],
    }


def _list_installed_models(base_url: str) -> list[str] | None:
    try:
        with httpx.Client(timeout=3.0) as client:
            resp = client.get(f"{base_url.rstrip('/')}/api/tags")
        if resp.status_code != 200:
            return None
        data = resp.json()
        return [str(m.get("name", "")) for m in (data.get("models") or [])]
    except Exception:
        return None


def _benchmark_model(
    *,
    base_url: str,
    model: str,
    questions: list[dict[str, Any]],
    timeout_sec: float,
) -> dict[str, Any]:
    rewriter = OllamaLocalRewriter(base_url=base_url, model=model, timeout_sec=timeout_sec)
    ctx = _sample_benchmark_context()
    pred_map = {p["horizon"]: p for p in ctx["predictions"]}
    sig_map = {s["horizon"]: s for s in ctx["signals"]}

    latencies: list[float] = []
    passed = 0
    failed = 0
    errors = 0
    peak_ram_mb: float | None = None

    for item in questions:
        q = str(item.get("question", ""))
        _, resolved, _ = _parse_horizon_query(q.lower(), None)
        focus_h = resolved[0] if resolved else "15m"
        pred = pred_map.get(focus_h)
        sig = sig_map.get(focus_h)
        fs = build_fact_sheet(
            question=q,
            horizon=focus_h,
            prediction=pred,
            signal=sig,
            overview=ctx["overview"],
        )
        t0 = time.perf_counter()
        raw_res = rewriter.rewrite_raw_checked(fs, signal_action=str((sig or {}).get("action", "NO_TRADE")))
        elapsed = time.perf_counter() - t0
        latencies.append(elapsed)
        ram = _probe_ollama_ram_mb()
        if ram is not None:
            peak_ram_mb = max(peak_ram_mb or 0.0, ram)

        if raw_res["status"] == "OK":
            ok, _ = validate_rewritten_answer(
                raw_res["model_text"],
                fs,
                signal_action=str((sig or {}).get("action", "NO_TRADE")),
            )
            if ok:
                passed += 1
            else:
                failed += 1
        elif raw_res["status"] == "INVALID":
            failed += 1
        else:
            errors += 1

    total = max(1, len(questions))
    return {
        "model": model,
        "n_questions": len(questions),
        "passed": passed,
        "validation_failures": failed,
        "errors_or_timeouts": errors,
        "validation_failure_rate": round((failed + errors) / total, 4),
        "p50_latency_sec": _percentile(latencies, 50.0),
        "p95_latency_sec": _percentile(latencies, 95.0),
        "mean_latency_sec": round(statistics.mean(latencies), 3) if latencies else None,
        "peak_ollama_ram_mb": peak_ram_mb,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Ollama local LLM rewriter models.")
    parser.add_argument("--url", default="http://127.0.0.1:11434")
    parser.add_argument("--models", nargs="+", default=["qwen3.5:4b", "qwen3.5:2b"])
    parser.add_argument("--timeout-sec", type=float, default=10.0)
    parser.add_argument("--output", default=str(SERVICE_ROOT / "docs" / "local_llm_benchmark.json"))
    args = parser.parse_args()

    installed = _list_installed_models(args.url)
    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "ollama_url": args.url,
        "golden_questions_path": str(GOLDEN_PATH),
    }

    if installed is None:
        report["status"] = "OLLAMA_UNREACHABLE"
        report["results"] = []
        report["recommended_model"] = None
        print(f"Ollama is not reachable at {args.url}. No benchmark numbers fabricated.")
        print()
        print(SETUP_STEPS_PS)
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return 2

    questions = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    results: list[dict[str, Any]] = []
    for model in args.models:
        if not any(m == model or m.startswith(f"{model}") for m in installed):
            results.append({"model": model, "status": "NOT_PULLED"})
            continue
        results.append(
            _benchmark_model(
                base_url=args.url,
                model=model,
                questions=questions,
                timeout_sec=args.timeout_sec,
            )
        )

    # Pick 4B unless p95 > 10 s or RAM pressure (>= 12 GB on 16 GB PC).
    recommended = None
    r4 = next((r for r in results if r.get("model") == "qwen3.5:4b" and r.get("status") != "NOT_PULLED"), None)
    r2 = next((r for r in results if r.get("model") == "qwen3.5:2b" and r.get("status") != "NOT_PULLED"), None)
    if r4 and (r4.get("p95_latency_sec") or 999.0) <= 10.0 and (r4.get("peak_ollama_ram_mb") or 0.0) < 12000.0:
        recommended = "qwen3.5:4b"
    elif r2:
        recommended = "qwen3.5:2b"

    report["status"] = "COMPLETED" if any(r.get("status") != "NOT_PULLED" for r in results) else "MODELS_MISSING"
    report["installed_models"] = installed
    report["results"] = results
    report["recommended_model"] = recommended
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["status"] != "COMPLETED":
        print()
        print(SETUP_STEPS_PS)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
