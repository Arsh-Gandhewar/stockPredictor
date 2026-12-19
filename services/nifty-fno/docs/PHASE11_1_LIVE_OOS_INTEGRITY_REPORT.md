# Phase 11.1 — Live Out-of-Sample Evaluation & Prediction Logging Integrity Report

**Branch:** `fix/fno-eval-integrity`  
**Reference commit audited:** `d164a7b32cb26d683f82ee208656d8ac27503f60`  
**Scope:** `services/nifty-fno` only (no new ML models, indicators, strategies, or live order execution; `apps/web` untouched because its TS fallback already reports `live_oos: 'unavailable'`).  
**Date:** `2026-12-19`

> **Evidence Notice:** All controlled demonstration numbers in Section 9 come from an isolated temporary SQLite database populated with synthetic test fixtures solely to verify isolation, gating, resolution, and baseline math. They do **not** represent real market observations or demonstrated live predictive skill. Under current real evidence, **all directional horizons remain `NO_SKILL` / `NO_TRADE`**.

---

## 1. Problems Discovered & Root Causes

| Priority | Defect in `d164a7b` | Root Cause | Impact |
|---|---|---|---|
| **P0** | Signal engine live OOS gate disconnected | `PlatformOrchestrator.get_predictions_and_signals()` omitted `live_oos_n` and `live_oos_bss_ci_low` when calling `SignalEngine.generate_signal()` | Even valid live evidence could never reach the gate; unit tests only passed values manually |
| **P0** | Fabricated CLI metadata defaults | `cli.py` hardcoded `artifact_checksum="none"`, `feature_hash="none"`, `spot=0.0`, `flat_threshold_return=0.001`, uniform `1/3` climatology, and `"NO_SKILL"` | Corrupted baseline, model identity, and return denominator inside the append-only log |
| **P0** | No model-version or provenance isolation | `compute_live_oos(horizon)` queried `WHERE p.horizon = ?` only | Model B inherited Model A's history; `REPLAY`/`SYNTHETIC_DEMO` rows mixed into production live scoring |
| **P0** | Hardcoded uniform `1/3` climatology | Trainers (`short_term_trainer.py`, `model_direction.py`) did not persist empirical training-fold class frequencies | Brier Skill Score compared live predictions against an arbitrary prior instead of the artifact's actual training distribution |
| **P0** | Unsafe outcome resolution & daily horizon math | `resolve_outcomes()` used a 60s nearest-timestamp fallback (`iloc[0]`), ignored `known_at <= decision_time`/`as_of`, used candle close instead of stored `spot`, and `cli.py` added calendar minutes for `1d`/`3d`/`7d` | Ambiguous/delayed/incomplete bars and weekend/holiday shifts could silently corrupt resolved outcomes |
| **P1** | Overlapping rows counted as independent | Gate checked `n_live >= 250` only | 1m-cadence forecasts on a 15m horizon produce 15× overlap (`260` rows ≈ `17.3` effective observations) |
| **P1** | Weak validation & DB constraints | No pre-insert prob-sum/finiteness/placeholder checks, no SQLite `CHECK` constraints, no `BEFORE UPDATE`/`BEFORE DELETE` triggers on `prediction_outcomes` | Invalid probabilities, fabricated skipped returns, or direct DB edits could corrupt evaluation |
| **P1** | Operational reliability & DB path drift | Minute-only `prediction_id`, no conflict detection, CLI defaulted to relative `data/prediction_log.db` while `service.py` used `parquet_data_dir.parent / "prediction_log.db"`, no worker or op log | Duplicate-key errors, CWD-dependent DB split-brain, silent failures |
| **P1** | Ambiguous evaluation status | `compute_live_oos()` returned `status: "AVAILABLE"` even when `n_live == 0` | Misleading status on dashboards/clients |
| **P1 (found in Phase 11.1)** | Windows SQLite connection leak | `PredictionLogStore._connect()` returned raw `sqlite3.connect()` whose context manager commits without calling `conn.close()` | `WinError 32` file locks and leaked descriptors on long-running workers/API processes |

---

## 2. Files Modified / Added

### Modified
- [`services/nifty-fno/src/nifty_fno/settings.py`](../src/nifty_fno/settings.py) — Added canonical `prediction_log_db_path`, `resolved_prediction_log_db_path()`, `live_oos_rolling_window_days` (`90`), `live_oos_max_staleness_hours` (`72.0`), `live_oos_min_samples` (`250`, `ge=250`), `live_oos_min_eff_samples` (`100`, `ge=1`), and exposed them in `safe_summary()`.
- [`services/nifty-fno/src/nifty_fno/calendar_rules.py`](../src/nifty_fno/calendar_rules.py) — Added `NSEExpiryCalendar.add_trading_days(d, n)` skipping weekends and `nse_holidays.yaml` closed sessions.
- [`services/nifty-fno/src/nifty_fno/ml/short_term_trainer.py`](../src/nifty_fno/ml/short_term_trainer.py) — Stored `feature_schema_version="short-term-v1"` and empirical `train_class_frequencies` (`DOWN`, `SIDEWAYS`, `UP` strictly from `full_tr_df` using `full_thresh`) on trained artifacts.
- [`services/nifty-fno/src/nifty_fno/ml/model_direction.py`](../src/nifty_fno/ml/model_direction.py) — Recorded empirical `train_class_frequencies`, `flat_threshold_return` (only when `flat_threshold_used` exists and is positive), and deterministic SHA256 `artifact_checksum` inside `fit()` / `get_metadata()`.
- [`services/nifty-fno/src/nifty_fno/storage/prediction_log.py`](../src/nifty_fno/storage/prediction_log.py) — Hardened schema, triggers, `CHECK` constraints, `ModelIdentity`, deterministic `make_prediction_id()`, `canonical_target_end_time()`, strict pre-insert validator, idempotency + conflict detection, strict PIT resolver, overlap-aware `compute_live_oos()`, append-only revision & ops logs, explicit statuses, and `@contextmanager` connection closing.
- [`services/nifty-fno/src/nifty_fno/storage/__init__.py`](../src/nifty_fno/storage/__init__.py) — Exported Phase 11.1 prediction-log types and exceptions.
- [`services/nifty-fno/src/nifty_fno/signals/engine.py`](../src/nifty_fno/signals/engine.py) — Extended `generate_signal()` to enforce `live_oos_eligible`, `live_oos_status`, `live_oos_n >= max(250, min_samples)`, finite `live_oos_bss_ci_low > 0.0`, and `live_oos_n_eff >= min_eff_samples` (failing closed whenever absent/invalid/false).
- [`services/nifty-fno/src/nifty_fno/service.py`](../src/nifty_fno/service.py) — Initialized `PredictionLogStore` once from `settings.resolved_prediction_log_db_path()` (capturing DB errors fail-closed), exported complete metadata per horizon, computed `live_oos` strictly `< as_of`, passed all live OOS metrics directly into `SignalEngine.generate_signal()`, and exposed `prediction_log_db_path` + `prediction_log_ops` in `get_model_performance_payload()`.
- [`services/nifty-fno/src/nifty_fno/cli.py`](../src/nifty_fno/cli.py) — Removed all hardcoded placeholder defaults; defaulted `--log-db` to `settings.resolved_prediction_log_db_path()`; rejected incomplete records loudly (exit code `2`); passed `calendar` to `resolve_outcomes()`; logged every `COLLECT`/`RESOLVE` run into `prediction_ops_log`.
- [`services/nifty-fno/tests/test_phase11_prediction_log.py`](../tests/test_phase11_prediction_log.py) — Updated `_sample_rec` and `compute_live_oos` calls to the stricter Phase 11.1 `PredictionLogRecord` and `ModelIdentity` API (justification: Phase 11.1 intentionally forbids incomplete metadata and horizon-only OOS queries; assertions were strengthened to check `status == "EVALUATING"` and `"INSERTED"` return tag).

### Added
- [`services/nifty-fno/scripts/run_prediction_logger.py`](../scripts/run_prediction_logger.py) — Automated one-shot / `--loop --interval-sec 60` worker running `log-predictions` + `resolve-outcomes` with structured logging and no silent failures.
- [`services/nifty-fno/tests/test_phase11_1_live_oos_integrity.py`](../tests/test_phase11_1_live_oos_integrity.py) — End-to-end critical integration tests **A–J** plus legacy non-empty schema migration rejection test.
- [`services/nifty-fno/docs/PHASE11_1_LIVE_OOS_INTEGRITY_REPORT.md`](PHASE11_1_LIVE_OOS_INTEGRITY_REPORT.md) — This report.

---

## 3. Database & Schema Integrity Changes

SQLite tables enforced in `PredictionLogStore`:
1. **`predictions_log`** (append-only; `BEFORE UPDATE` / `BEFORE DELETE` ABORT triggers):
   - 27 `NOT NULL` columns covering identity, forecast, reference observation, frozen baseline, provenance, provider, quality status, skill verdict, holding interval, and `resolves_at`.
   - `CHECK` constraints enforcing valid `horizon`, valid `data_provenance` (`LIVE`, `AUTHORIZED_HISTORICAL`, `REPLAY`, `SYNTHETIC_DEMO`), `spot > 0`, `flat_threshold_return > 0`, all 6 probabilities in `[0, 1]`, probability sums within `1e-4` of `1.0`, and non-empty non-placeholder identifiers (`none`, `null`, `unknown`, `na`, `n/a`, `missing`, `unavailable`, `unset`).
   - Composite index `idx_pred_identity` on the 7-field `ModelIdentity` + `decision_time`.
2. **`prediction_outcomes`** (immutable; `BEFORE UPDATE` / `BEFORE DELETE` ABORT triggers):
   - Allowed `status`: `RESOLVED`, `SKIPPED_SESSION_BOUNDARY`, `SKIPPED_AMBIGUOUS`, `SKIPPED_MISSING_REFERENCE`, `SKIPPED_INCOMPLETE_WINDOW`, `SKIPPED_DELAYED_KNOWN_AT`, `SKIPPED_INVALID_DATA`.
   - `y_dir IN (-1, 0, 1)` or `NULL`.
   - Cross-column `CHECK`: `RESOLVED` requires non-null `realized_return`, `y_dir`, `reference_price_used`, `target_event_time`, `target_known_at`, and `target_close_price`; every `SKIPPED_*` row requires `realized_return IS NULL`, `y_dir IS NULL`, and `target_close_price IS NULL`.
3. **`prediction_outcome_revisions`** (append-only audit trail; `BEFORE UPDATE` / `BEFORE DELETE` triggers):
   - Captures formal restatements via `record_outcome_revision()` without silently overwriting `prediction_outcomes`.
4. **`prediction_ops_log`** (append-only; `BEFORE UPDATE` / `BEFORE DELETE` triggers):
   - Records `COLLECT` / `RESOLVE` start/finish UTC timestamps, status (`OK`, `PARTIAL`, `ERROR`), counts JSON, and error details.
5. **Legacy schema guard:** Empty pre-Phase-11.1 tables are cleanly replaced; non-empty incompatible tables raise `SchemaMigrationError` rather than fabricating backfilled metadata.
6. **Connection hygiene:** `_connect()` uses `@contextmanager` to commit/rollback and deterministically close every connection (`conn.close()`).

---

## 4. Model Identity & Climatology Baseline

- **`ModelIdentity`** uniquely binds:
  `(horizon, model_version, artifact_checksum, feature_schema_version, data_manifest_hash, evaluation_protocol_version, data_provenance)`.
- **`make_prediction_id()`** hashes `horizon`, exact UTC `decision_time` (including seconds/microseconds), and all 7 `ModelIdentity` fields into `pred-<horizon>-<UTCstamp>-<sha256_16>`.
- Re-logging the exact same payload returns `"DUPLICATE_IDEMPOTENT"`. Reusing a `prediction_id` with any differing field raises `PredictionConflictError`.
- **Climatology baseline:** Empirical `[DOWN, SIDEWAYS, UP]` class frequencies from the exact training population (`full_tr_df` for short-term artifacts, `train_df` for `DirectionPredictor`), frozen on the prediction row at log time. Reproducing the training baseline yields `rolling_bss = 0.0`, `bss_ci_low = 0.0`, `live_oos_eligible = False`.
- Pre-insert validation rejects `NaN`/`Inf`, values outside `[0, 1]`, or probability sums off by `> 1e-4` **without silently renormalizing**.

---

## 5. Outcome Resolution Methodology

- **Exact reference match only:** Removed the unsafe 60-second nearest-timestamp fallback. Missing exact `reference_event_time` after window end logs `SKIPPED_MISSING_REFERENCE`.
- **Ambiguity & validity:** Duplicate timestamps on reference/target/window log `SKIPPED_AMBIGUOUS`. Invalid OHLC (`<= 0`, non-finite, `high < low`) logs `SKIPPED_INVALID_DATA`.
- **Strict point-in-time:** `reference_known_at > decision_time` logs `SKIPPED_DELAYED_KNOWN_AT`. Targets whose `event_time > as_of` or `known_at > as_of` remain `pending` (never resolved early).
- **Intraday horizons:** Require exact `bars_ahead` bar index strictly within the same IST session date and exact expected elapsed duration (missing intermediate bar logs `SKIPPED_INCOMPLETE_WINDOW`; session date change logs `SKIPPED_SESSION_BOUNDARY`).
- **Daily horizons (`1d`, `3d`, `7d`):** Target dates advance via `NSEExpiryCalendar.add_trading_days()` (`1`, `3`, `5` active NSE trading sessions skipping weekends and `nse_holidays.yaml` holidays), never calendar minutes.
- **Preserved reference price:** `realized_return = (target_close / stored_prediction_spot) - 1.0`.

---

## 6. Overlap-Aware Effective Sample Size & Eligibility Rules

- `window_minutes = HORIZON_CONFIGS[horizon].minutes`.
- For intraday horizons, spacing is the median positive delta between consecutive `decision_time` values within the same IST session. For daily horizons, spacing scales calendar-day deltas to trading-equivalent minutes (`days * 375`).
- `overlap_factor = max(1.0, window_minutes / median_spacing_minutes)`.
- `n_eff = min(n_live / overlap_factor, n_live / bars_ahead)` (conservative minimum of cadence overlap and horizon-bar overlap).
- Circular moving-block bootstrap sets `min_b = max(protocol.min_block_length, ceil(overlap_factor), bars_ahead)` and evaluates `b`, `2b`, and `4b` (where `n_live >= 2 * mult_b`), taking the **minimum (most conservative)** lower confidence bound across evaluated block lengths.
- **Explicit statuses:** `UNAVAILABLE`, `INSUFFICIENT_DATA`, `EVALUATING`, `INSUFFICIENT_EFFECTIVE_SAMPLE`, `STALE`, `INVALID_DATA`, `INELIGIBLE`, `ELIGIBLE`.
- **`live_oos_eligible = True` ONLY when ALL hold:**
  1. `data_provenance == "LIVE"` (`SYNTHETIC_DEMO` → `SYNTHETIC_DEMO_EXCLUDED`; `REPLAY` → `RESEARCH_REPLAY`; `AUTHORIZED_HISTORICAL` → `HISTORICAL_EVAL`).
  2. All stored forecast & climatology vectors pass strict probability validation.
  3. Latest resolved target is within `live_oos_max_staleness_hours` (`72.0h`) of `as_of`.
  4. `n_live >= max(250, live_oos_min_samples)` strictly inside the `90`-day rolling window ending `< as_of`.
  5. `n_eff >= live_oos_min_eff_samples` (`100`) and `n_live >= 2 * block_len`.
  6. Conservative `bss_ci_low > 0.0` across all evaluated block lengths.

---

## 7. Automated Operations & Scheduling

Run one cycle via cron, Windows Task Scheduler, or Render Cron Job:
```powershell
cd services/nifty-fno
python scripts/run_prediction_logger.py
```
Or run continuously without external scheduler dependencies:
```powershell
python scripts/run_prediction_logger.py --loop --interval-sec 60
```
**Observed worker smoke test (against existing pre-11.1 `data/trained/short_term_bundle.json`, temp DB):**
- Exited cleanly with code `2` (no silent failure, no Windows `WinError 32` lock on cleanup).
- Explicitly rejected `15m`, `30m`, and `60m` with `"incomplete_metadata: ['data_manifest_hash', 'train_class_frequencies']"` rather than fabricating `"none"` or `1/3`.
- Recorded `last_collection_status: "PARTIAL"`, `last_collection_error`, `last_resolution_status: "OK"`, and `db_path` inside `prediction_ops_log`.

---

## 8. Tests Executed & Exact Results

| Suite | Command | Result |
|---|---|---|
| Phase 11 & 11.1 targeted | `python -m pytest tests/test_phase11_prediction_log.py tests/test_phase11_1_live_oos_integrity.py -v` | **`14 passed, 1 warning in 40.86s`** |
| Full `services/nifty-fno` suite | `python -m pytest -q` | **`104 passed, 3 warnings in 135.06s`** (baseline: `93 passed`; `+11` new tests, `0` failed, `0` skipped, `0` xfailed) |

Tests A–J verified in [`test_phase11_1_live_oos_integrity.py`](../tests/test_phase11_1_live_oos_integrity.py):
- **Test A:** Real `PlatformOrchestrator` exports full metadata, CLI logs valid row, and legacy incomplete artifact exits `2` with `0` rows inserted.
- **Test B:** `DirectionPredictor` stores exact imbalanced `[0.15, 0.25, 0.60]` training frequencies; reproducing climatology yields `rolling_bss == 0.0`, `live_oos_eligible == False`.
- **Test C:** `300` `LIVE` rows for Model A (`ELIGIBLE`) never leak into Model B (different checksum, schema version, or protocol version → `n_live == 0`, `identity_mismatch == 300`).
- **Test D:** `REPLAY` and `SYNTHETIC_DEMO` rows (`520` total) cannot qualify for `LIVE` (`provenance_excluded == 520`, `live_oos_eligible == False`).
- **Test E:** Exact matching (no 60s fallback), duplicate candles, delayed `known_at`, missing intermediate `30m` bar, invalid OHLC, market-close crossing, target `known_at > as_of` pending, preserved reference `spot` return calculation, Friday→Monday and NSE holiday `1d` resolution, plus immutability triggers and SQLite `CHECK` constraints.
- **Test F:** `260` overlapping 1m-cadence `15m` rows give `overlap_factor=15.0`, `n_eff=17.33 < 100` → `INSUFFICIENT_EFFECTIVE_SAMPLE` (`False`), vs `260` non-overlapping 15m-cadence rows → `n_eff=260.0` → `ELIGIBLE`.
- **Test G:** Actual `PlatformOrchestrator` → `PredictionLogStore` → `compute_live_oos` → `SignalEngine.generate_signal()` (`NO_TRADE` on empty, `NO_TRADE` on negative CI, passes OOS gate on valid series while `skill_verdict="NO_SKILL"` still blocks independently). *(Uses test-only fake LIVE adapter & stubbed barrier estimator solely to isolate the OOS gate.)*
- **Test H:** DB outage (`UNAVAILABLE`), unnormalized/NaN/negative probs, placeholders, `spot=0.0`, `flat_threshold_return=0.0`, naive timestamps, look-ahead timestamps, and stale evidence (`STALE`) all fail closed.
- **Test I:** Deterministic IDs, idempotent repeated logging (`DUPLICATE_IDEMPOTENT`), payload conflict detection (`PredictionConflictError`), idempotent resolution, and append-only `prediction_outcome_revisions`.
- **Test J:** CLI and `PlatformOrchestrator.get_model_performance_payload()` resolve the exact same canonical DB path from an unrelated CWD.
- **Extra:** Non-empty legacy incompatible DB schema raises `SchemaMigrationError`.

---

## 9. Controlled Test-Dataset Evaluation Demonstration (Test-Only, NOT Live Evidence)

Executed against an isolated temporary SQLite DB (`seed=2026`, `n_boot=300`, `clim=(0.20, 0.30, 0.50)`):

| Scenario | Status | Scope | `n_live` | `n_eff` | Overlap | `rolling_bss` | `bss_ci_low` | `block_len` | `excluded` | Eligible |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Empty model | `INSUFFICIENT_DATA` | `PRODUCTION_LIVE` | 0 | 0.0 | 1.0 | `null` | `null` | `null` | 1560 | `false` |
| Climatology baseline | `INELIGIBLE` | `PRODUCTION_LIVE` | 260 | 260.0 | 1.0 | `0.0000` | `0.0000` | 5 | 1300 | `false` |
| Overlapping 1m cadence (15m) | `INSUFFICIENT_EFFECTIVE_SAMPLE` | `PRODUCTION_LIVE` | 260 | 17.33 | 15.0 | `0.8622` | `0.8560` | 15 | 1300 | `false` |
| Non-overlapping 15m cadence | `ELIGIBLE` | `PRODUCTION_LIVE` | 260 | 260.0 | 1.0 | `0.8548` | `0.8479` | 5 | 1300 | `true` |
| Negative edge | `INELIGIBLE` | `PRODUCTION_LIVE` | 260 | 260.0 | 1.0 | `-1.1445` | `-1.2579` | 5 | 1300 | `false` |
| Stale (>72h) | `STALE` | `PRODUCTION_LIVE` | 260 | 260.0 | 1.0 | `0.8548` | `0.8479` | 5 | 1300 | `false` |
| `REPLAY` provenance | `INELIGIBLE` | `RESEARCH_REPLAY` | 260 | 260.0 | 1.0 | `0.8608` | `0.8538` | 5 | 1300 | `false` |
| `SYNTHETIC_DEMO` provenance | `INELIGIBLE` | `SYNTHETIC_DEMO_EXCLUDED` | 260 | 0.0 | 1.0 | `null` | `null` | `null` | 1300 | `false` |

---

## 10. Remaining Limitations & Blockers

1. **No real live market observations accumulated yet:** `services/nifty-fno/data/prediction_log.db` has `0` rows. Real forward evidence requires live broker credentials and an active deployed scheduler running `scripts/run_prediction_logger.py`.
2. **Existing on-disk `short_term_bundle.json` is pre-Phase-11.1:** It was generated under protocol `1.0.0` before `train_class_frequencies` and `data_manifest_hash` were stored, so Phase 11.1 correctly rejects logging it (`exit 2`, `incomplete_metadata`). Retraining with manifest hashes under Phase 11.1 is required before collecting live forward predictions.
3. **`get_ops_status()` `last_successful_collection_utc` nuance:** Currently includes `status IN ('OK', 'PARTIAL')`, so a `PARTIAL` run where `inserted == 0` and all available horizons were rejected still advances `last_successful_collection_utc` (while `last_collection_status` truthfully reads `PARTIAL` and `last_collection_error` lists all rejections). Tightening this query to `status = 'OK'` is a minor follow-up if external alerting monitors that timestamp alone.
4. **Daily spacing approximation in `_compute_overlap_metrics()`:** Scales calendar-day gaps by `375 min/day` instead of counting exact NSE trading days via `NSEExpiryCalendar`, so weekend gaps slightly overestimate median spacing for daily horizons (though `min(n / overlap_factor, n / bars_ahead)` still enforces `n / bars_ahead` conservatively).
5. **No continuous production scheduler deployed yet:** `scripts/run_prediction_logger.py` is implemented and smoke-tested locally, but not yet wired to a live host cron / Render worker / Task Scheduler entry.
6. **Non-short-term `DirectionPredictor` models:** Still lack `evaluation_protocol_version` and `data_manifest_hash` (no pre-registered walk-forward validation yet), so they remain honestly rejected from production live OOS logging and stay `NO_SKILL` / `NO_TRADE`.
7. **System is NOT production-ready** for live trading: all directional models remain `NO_SKILL`, live option-chain/broker recording has `0` production forward observations, and the barrier-hit probability estimator remains intentionally unwired.
