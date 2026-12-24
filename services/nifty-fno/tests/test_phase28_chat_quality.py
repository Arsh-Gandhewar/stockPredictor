"""Phase 28 TDD tests — Correct the chat before adding any AI:
1. Different horizons never silently share one output (non-matching bar-interval horizons say unavailable).
2. Available ranges grow sensibly with horizon (5m < 15m < 30m <= 60m).
3. Degenerate/empty fields are hidden or explained (no `0 up / 0 down`, no `Support 24,800 / Resistance 24,800`).
4. First sentence states reliability in plain words when skill is not verified.
5. Internal codes (`NO_DEMONSTRATED_SKILL`, `skill_verdict`) never leak into chat answers.
6. All 50 golden questions in `tests/golden_questions.json` pass required/forbidden checks.
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from nifty_fno.api.main import create_app
from nifty_fno.settings import AppSettings

TESTS_DIR = Path(__file__).resolve().parent


def _build_client(tmp_path: Path) -> TestClient:
    settings = AppSettings(
        data_provider="demo",
        demo_mode=True,
        database_url=f"sqlite:///{(tmp_path / 'p28_chat.db').as_posix()}",
        parquet_data_dir=tmp_path / "parquet",
        model_artifacts_dir=tmp_path / "models",
        mlflow_tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
    )
    return TestClient(create_app(settings))


def test_horizons_never_share_one_model_output_and_ranges_grow(tmp_path: Path) -> None:
    client = _build_client(tmp_path)
    preds = {p["horizon"]: p for p in client.get("/api/predictions").json()["predictions"]}

    # No two available horizons may silently share identical (prob_up, prob_sideways, prob_down, expected_range_pts)
    seen: dict[tuple, str] = {}
    avail_ranges: dict[str, float] = {}
    for h, p in preds.items():
        if not p["available"]:
            continue
        sig = (p["prob_up"], p["prob_sideways"], p["prob_down"], p["expected_range_pts"])
        assert sig not in seen, f"Horizon {h} silently shares exact output with {seen[sig]}: {sig}"
        seen[sig] = h
        if p["expected_range_pts"] is not None:
            avail_ranges[h] = float(p["expected_range_pts"])

    # Among matched intraday short-term models, expected ranges must grow sensibly with horizon
    for h_lo, h_hi in (("15m", "30m"), ("30m", "60m")):
        if h_lo in avail_ranges and h_hi in avail_ranges:
            assert avail_ranges[h_lo] <= avail_ranges[h_hi] * 1.05, (
                f"Expected {h_lo} range ({avail_ranges[h_lo]}) <= {h_hi} range ({avail_ranges[h_hi]})"
            )
    if "5m" in avail_ranges and "15m" in avail_ranges:
        assert avail_ranges["5m"] < avail_ranges["15m"]
    # Daily horizon without daily bars MUST be marked unavailable, NOT share 5m ±27pt output!
    assert preds["1d"]["available"] is False


def test_golden_questions_and_plain_english_reliability(tmp_path: Path) -> None:
    client = _build_client(tmp_path)
    golden = json.loads((TESTS_DIR / "golden_questions.json").read_text(encoding="utf-8"))
    assert len(golden) >= 50

    for item in golden:
        resp = client.post("/api/chat", json={"question": item["question"]})
        assert resp.status_code == 200, f"{item['id']} HTTP {resp.status_code}"
        body = resp.json()
        ans = body["answer"]
        assert body["grounded"] is item["expected_grounded"], f"{item['id']} grounded mismatch: {ans}"
        for req in item["required_phrases"]:
            assert req.lower() in ans.lower(), f"{item['id']} missing '{req}' in: {ans}"
        for forb in item["forbidden_phrases"]:
            assert forb.lower() not in ans.lower(), f"{item['id']} leaked forbidden '{forb}' in: {ans}"

    # Verify degenerate same-strike OI support/resistance is explained, not printed as "Support X / Resistance X"
    r_ctx = client.post("/api/chat", json={"question": "What are support and resistance levels?"}).json()["answer"]
    assert "24,800 / Resistance **24,800**" not in r_ctx
    assert "24,850 / Resistance **24,850**" not in r_ctx

    # Verify first sentence states reliability in plain English when skill is unverified
    r15 = client.post("/api/chat", json={"question": "What is the 15m prediction?"}).json()["answer"]
    first_line = r15.split("\n")[0].lower()
    assert ("not" in first_line and "reliable" in first_line) or ("unverified" in first_line)
