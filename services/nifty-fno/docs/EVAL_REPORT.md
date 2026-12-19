# QuantX NIFTY 50 F&O — Honest Evaluation & Integrity Audit Report

**Branch:** `fix/fno-eval-integrity` (baseline commit `3c21f3f`)  
**Evaluation Protocol Version:** `1.0.0` (`services/nifty-fno/config/eval_protocol.yaml`)  
**Bonferroni Family Alpha:** `0.05 / 3 = 0.016667` (circular moving-block bootstrap, `1000` draws, seed `42`, block length `>= max(bars_ahead, 5)`)  
**Key Conclusion:** **Zero evaluated horizons demonstrate statistically verified directional skill.** All production signal paths fail closed to **`NO_TRADE`**. No profitability claims are made.

---

## 1. Before vs After — Short-Term Intraday Horizons (`15m`, `30m`, `60m`)

Baseline numbers are verbatim from `services/nifty-fno/docs/eval_baseline_pre_fix.json` (captured at commit `3c21f3f`). Post-fix numbers are verbatim from `apps/web/src/lib/short-term-artifact.json` (retrained after Phase 1–2 session-aware labeling, dynamic deadband, expanding 5-fold purged walk-forward, and strict climatology BSS gating).

| Horizon | Feature Set | Pre-Fix Status (`3c21f3f`) | Pre-Fix Test Brier (vs Uniform `0.222222`) | Pre-Fix Holdout Acc (`n`) | Post-Fix `n_oos` (`n_eff`) | Post-Fix BSS vs Climatology (Bonf. CI) | Positive Folds | Post-Fix Non-Flat UP/DOWN Acc (CI) | Post-Fix Holdout BSS (`n`) | Post-Fix Verdict & Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`15m`** (`15m`, `k=1`) | `price + tod + 22 patterns` (36) | `PROMOTED` (`true`) | `0.222883` (hold `0.223917`) | `30.46%` (`174`) | `1,136` (`1,136`) | **`-0.017592`** (`[-0.036069, +0.000666]`) | `1 / 5` | `48.44%` (`[44.23%, 52.66%]`, `n=799`) | `-0.005440` (`212`) | **`NO_SKILL`** (`promoted=false`) |
| **`30m`** (`15m`, `k=2`) | `price + tod + 22 patterns` (36) | `PROMOTED` (`true`) | `0.223426` (hold `0.223977`) | `25.43%` (`173`) | `1,086` (`543`) | **`-0.044587`** (`[-0.075283, -0.014064]`) | `1 / 5` | `49.43%` (`[45.17%, 53.69%]`, `n=783`) | `-0.005463` (`203`) | **`NO_SKILL`** (`promoted=false`) |
| **`60m`** (`60m`, `k=1`) | `price + tod + 22 patterns` (36) | `PROMOTED` (`true`) | `0.215927` (hold `0.223378`) | `38.25%` (`604`) | `3,621` (`3,621`) | **`+0.001869`** (`[-0.008723, +0.012963]`) | `3 / 5` | `47.09%` (`[44.64%, 49.56%]`, `n=2,353`) | `-0.007172` (`650`) | **`NO_SKILL`** (`promoted=false`) |

**Why the pre-fix models were wrongly `PROMOTED`:**
1. Pre-fix gate accepted `brier <= min(no_trade, repeat_last, uniform + 0.01)` — allowing models worse than chance (`0.2239` vs uniform `0.2222`).
2. Pre-fix labels used `shift(-k)` across the `15:30 -> 09:15` IST overnight gap.
3. Pre-fix evaluation used a single split with non-chronological internal stacking.

*(Note on `30m` holdout `non_flat`: `n=124`, `58.06%`, CI `[47.33%, 68.09%]` overlaps 50% and overall walk-forward BSS is `-0.0446`, CI `[-0.0753, -0.0141]` — holdout cannot override walk-forward rejection.)*

---

## 2. Daily Horizons (`1d`, `3d`, `7d`) — Phase 8 Fair Learners (`v1.1.0`, R1 & R5)

Built across **`1,235` trading sessions (`2021-12-20` -> `2026-12-18`)** from Yahoo Finance daily spot (`^NSEI`), India VIX (`^INDIAVIX`), S&P 500 (`^GSPC`), USD/INR (`INR=X`), and Brent (`BZ=F`), cached under `data/daily_raw/` with SHA256 manifests verified in `docs/manifests/`.

> **Important R5 Notice:** **Real NSE F&O microstructure has NOT yet been tested in Phase 8.** All 9 NSE-archive columns (futures basis/OI/buildup, PCR OI/volume, max pain distance, FII/DII net, FII index-futures L/S ratio) are 100% `NaN` locally. The middle feature set is accurately renamed **`price_plus_context`** (stationary VIX transforms `vix_pctile_252d`, `vix_chg_5d`, calendar, global cues); `price_plus_fno` is strictly reserved for Phase 9 runs containing real NSE columns (`>= 90%` coverage).

### Legacy v1.0.0 Numbers (Learner-Limited Overfit — SUPERSEDED)
Round 1 `compare_daily_feature_sets` fit an unregularized raw `DirectionPredictor(model_kind="lightgbm")` ignoring its validation block `va`. Those numbers (`-0.1377` to `-0.3636` BSS) reflected **learner overfitting**, NOT feature information (retained below as `legacy_lgbm [DIAGNOSTIC]`).

### Phase 8 Fair Nested Results (`config/daily_candidates.yaml`, commit `37702d0`, Protocol `v1.1.0`, `n_cand=42`, `alpha=0.001190`)
Source: `services/nifty-fno/docs/phase8_daily_fair_eval.json` (hyperparameters `C` and shrinkage `lambda` selected strictly on inner `va` by multiclass Brier; outer test scores 1 configuration; `python_only: true`).

| Horizon (`n_oos` / `n_eff`) | Feature Set (usable) | `logreg_l2` BSS (CI `1x` / `4x`) | `lgbm_small` BSS (CI `1x` / `4x`) | `legacy_lgbm` `[DIAG]` BSS | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`1d`** (`1,011` / `1,011`) | `price_only` (6) | **`+0.00955`** (`[-0.0004, +0.0200]` / `[-0.0017, +0.0257]`) | `-0.00060` (`[-0.0150, +0.0125]` / `[-0.0162, +0.0149]`) | `-0.13768` | **`NO_SKILL`** |
| **`1d`** (`1,011` / `1,011`) | `price_plus_context` (13) | `-0.01463` (`[-0.0344, +0.0056]` / `[-0.0328, +0.0030]`) | `-0.00210` (`[-0.0144, +0.0100]` / `[-0.0175, +0.0119]`) | `-0.14814` | **`NO_SKILL`** |
| **`1d`** (`1,011` / `1,011`) | `price_plus_context_raw_vix_dte` (15) | `-0.00464` (`[-0.0241, +0.0144]` / `[-0.0247, +0.0133]`) | `-0.00136` (`[-0.0156, +0.0115]` / `[-0.0186, +0.0134]`) | `-0.22900` | **`NO_SKILL`** |
| **`1d`** (`1,011` / `1,011`) | `price_plus_context_plus_patterns` (35) | `-0.01990` (`[-0.0397, -0.0011]` / `[-0.0464, +0.0037]`) | `-0.00122` (`[-0.0120, +0.0107]` / `[-0.0163, +0.0119]`) | `-0.13380` | **`NO_SKILL`** |
| **`3d`** (`997` / `332`) | `price_only` (6) | `-0.00396` (`[-0.0154, +0.0070]` / `[-0.0161, +0.0060]`) | `-0.01259` (`[-0.0337, +0.0004]` / `[-0.0412, +0.0028]`) | `-0.18777` | **`NO_SKILL`** |
| **`3d`** (`997` / `332`) | `price_plus_context` (13) | `-0.00025` (`[-0.0080, +0.0080]` / `[-0.0080, +0.0096]`) | `-0.01066` (`[-0.0244, +0.0006]` / `[-0.0256, +0.0010]`) | `-0.30803` | **`NO_SKILL`** |
| **`3d`** (`997` / `332`) | `price_plus_context_raw_vix_dte` (15) | `-0.00030` (`[-0.0117, +0.0107]` / `[-0.0101, +0.0090]`) | `-0.00709` (`[-0.0209, +0.0043]` / `[-0.0247, +0.0056]`) | `-0.32206` | **`NO_SKILL`** |
| **`3d`** (`997` / `332`) | `price_plus_context_plus_patterns` (35) | `+0.00059` (`[-0.0133, +0.0123]` / `[-0.0136, +0.0133]`) | `-0.00861` (`[-0.0214, +0.0023]` / `[-0.0229, +0.0024]`) | `-0.23462` | **`NO_SKILL`** |
| **`7d`** (`992` / `198`) | `price_only` (6) | `-0.00103` (`[-0.0141, +0.0145]` / `[-0.0129, +0.0156]`) | `-0.00506` (`[-0.0122, +0.0025]` / `[-0.0123, +0.0027]`) | `-0.22224` | **`INSUFFICIENT_SAMPLES`** |
| **`7d`** (`992` / `198`) | `price_plus_context` (13) | `-0.00478` (`[-0.0191, +0.0093]` / `[-0.0217, +0.0116]`) | `-0.00558` (`[-0.0129, +0.0020]` / `[-0.0128, +0.0036]`) | `-0.31205` | **`INSUFFICIENT_SAMPLES`** |
| **`7d`** (`992` / `198`) | `price_plus_context_raw_vix_dte` (15) | `-0.00205` (`[-0.0145, +0.0110]` / `[-0.0202, +0.0143]`) | `-0.00342` (`[-0.0167, +0.0117]` / `[-0.0165, +0.0152]`) | `-0.36358` | **`INSUFFICIENT_SAMPLES`** |
| **`7d`** (`992` / `198`) | `price_plus_context_plus_patterns` (35) | `-0.00821` (`[-0.0251, +0.0112]` / `[-0.0312, +0.0142]`) | `-0.01562` (`[-0.0332, +0.0064]` / `[-0.0420, +0.0078]`) | `-0.23427` | **`INSUFFICIENT_SAMPLES`** |

*(Other horizons `1m`, `5m`, and `intraday` lack sufficient local multi-session bar archives for protocol-compliant evaluation and return `INSUFFICIENT_DATA` / `NO_TRADE`.)*

### Phase 9 Decisive Rerun with REAL 5-Year NSE F&O Archives (`v1.1.0`, `n_cand=54`, `alpha=0.000926`)
Archive coverage (`2021-12-20` -> `2026-12-18`, `1,235` trading days; `docs/nse_archive_coverage_report.json`):
- **`fo_bhavcopy`:** `1,235 / 1,235` (**100.0%**, `2,147,815` NIFTY contract rows, legacy pre-`2024-07-08` + UDiFF `>= 2024-07-08`, conservative `known_at = D 23:00:00 IST <= D+1 08:45:00 IST`).
- **`participant_oi`:** `1,234 / 1,235` (**99.92%**, `4,936` rows; single HTTP 404 on `2025-09-19`).
- **`fii_dii`:** `0 / 1,235` (**0.0%**; `fiidiiTradeReact` serves latest day only; historical drop-in ready under `data/nse_archives/raw/fii_dii/`).
- **Usable real NSE features (`>= 90%` coverage):** `fut_basis_pct` (100%), `fut_oi_chg_pct` (99.92%), `fut_buildup_code` (99.92%), `pcr_oi` (100%), `pcr_volume` (100%), `max_pain_dist_pct` (100%), `fii_idx_fut_ls_ratio` (100%). (`fii_net_cr`, `dii_net_cr` excluded at 0.0%.)
- Source: `services/nifty-fno/docs/phase9_real_fno_eval.json` (**`verified_skill_any: false`**).

| Horizon (`n_oos` / `n_eff`) | Feature Set (usable) | `logreg_l2` BSS (CI `1x` / `4x`) | `lgbm_small` BSS (CI `1x` / `4x`) | `legacy_lgbm` `[DIAG]` BSS | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`1d`** (`1,011` / `1,011`) | `price_plus_fno` (20) | `+0.00151` (`[-0.0151, +0.0150]` / `[-0.0141, +0.0172]`) | `+0.00413` (`[-0.0054, +0.0147]` / `[-0.0093, +0.0189]`) | `-0.22835` | **`NO_SKILL`** |
| **`1d`** (`1,011` / `1,011`) | `price_plus_fno_plus_patterns` (42) | `+0.00100` (`[-0.0120, +0.0127]` / `[-0.0145, +0.0189]`) | **`+0.00448`** (`[-0.0049, +0.0159]` / `[-0.0098, +0.0191]`) | `-0.20078` | **`NO_SKILL`** |
| **`3d`** (`997` / `332`) | `price_plus_fno` (20) | `-0.00464` (`[-0.0187, +0.0123]` / `[-0.0232, +0.0106]`) | `-0.00997` (`[-0.0219, -0.0001]` / `[-0.0230, +0.0010]`) | `-0.31749` | **`NO_SKILL`** |
| **`3d`** (`997` / `332`) | `price_plus_fno_plus_patterns` (42) | `+0.00034` (`[-0.0192, +0.0173]` / `[-0.0185, +0.0168]`) | `-0.00911` (`[-0.0208, +0.0032]` / `[-0.0238, +0.0027]`) | `-0.27985` | **`NO_SKILL`** |
| **`7d`** (`992` / `198`) | `price_plus_fno` (20) | `-0.00819` (`[-0.0210, +0.0064]` / `[-0.0219, +0.0045]`) | `-0.01003` (`[-0.0205, +0.0011]` / `[-0.0213, +0.0046]`) | `-0.31456` | **`INSUFFICIENT_SAMPLES`** |
| **`7d`** (`992` / `198`) | `price_plus_fno_plus_patterns` (42) | `-0.00635` (`[-0.0257, +0.0092]` / `[-0.0259, +0.0096]`) | `-0.00890` (`[-0.0238, +0.0088]` / `[-0.0291, +0.0135]`) | `-0.27507` | **`INSUFFICIENT_SAMPLES`** |

*OOS Permutation Importance (Diagnostic Only, `logreg_l2`):* `max_pain_dist_pct` (`+0.002406`), `pcr_oi` (`+0.002204` on `price_plus_fno`, `+0.003444` on `+patterns`), and `fut_oi_chg_pct` (`+0.002624`–`+0.002723` on `3d`) ranked highest alongside `ret_1`/`ret_3`, though no configuration clears the Bonferroni CI bound > 0.

---

## 3. D9 Capacity, Ablation & Alternative Targets (Phase 5)

Source: `services/nifty-fno/docs/ablation_phase5.json` (`scripts/run_phase5_ablation.py`, LightGBM `max_depth=3, num_leaves=7, n_estimators=90`, 5 expanding purged folds on cached `nsei_15m_train_archive.csv` and `nsei_60m_train_archive.csv`).

### Drop-Column Ablation (3-Class Direction Target)

| Horizon | `full_36` BSS (NF Acc) | `price + tod` (14) BSS (NF Acc) | `price + 22 patterns` (34) BSS (NF Acc) | `price_only` (12) BSS (NF Acc) | `sin_tod` / `cos_tod` OOS Perm ΔBrier |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`15m`** (`n_oos=1,166`) | `-0.032864` (`51.42%`) | `-0.034551` (`52.96%`) | `-0.035764` (`51.18%`) | `-0.038160` (`53.08%`) | `-0.000274` / `-0.001250` |
| **`30m`** (`n_oos=1,111`) | `-0.044403` (`49.56%`) | `-0.037997` (`49.81%`) | `-0.040105` (`51.32%`) | `-0.043640` (`50.82%`) | `-0.000662` / **`+0.003909`** (#1) |
| **`60m`** (`n_oos=3,646`) | `+0.011182` (`50.89%`, CI `[-0.0006, +0.0225]`) | `+0.008731` (`49.90%`) | `+0.000270` (`50.31%`) | `-0.007317` (`50.10%`) | **`+0.012219`** (#1, >3× #2) / `+0.000782` |

**D9 Hypothesis Confirmed:** On `60m`, `sin_tod` is the dominant feature by over 3× (`+0.012219` vs #2 `vwap_gap` `+0.003862`). Dropping `sin_tod`/`cos_tod` drops BSS from `+0.0112` to `+0.0003` (and `price_only` is `-0.0073`), while `non_flat` UP-vs-DOWN accuracy remains a coin flip (**`49.9%–50.9%`**) across every subset. The model is primarily learning *intraday volatility timing (flat vs non-flat)*, not price direction.

### Alternative Targets (`price_only_12`, Phase 1 Harness)

| Horizon | `triple_barrier` BSS (CI) | `triple_barrier` Non-Flat Acc / `bss_up_vs_down` | `tradeable_move` BSS (CI) | `realized_range` OOS R² |
| :--- | :--- | :--- | :--- | :--- |
| **`15m`** (`n_oos=1,181`) | `-0.002088` (`[-0.0294, +0.0211]`, `NO_SKILL`) | `56.75%` / `-0.040769` | `-0.017571` (`[-0.0561, +0.0158]`, `NO_SKILL`) | `+0.1093` (auxiliary) |
| **`30m`** (`n_oos=1,126`) | `-0.025866` (`[-0.0571, +0.0049]`, `NO_SKILL`) | `53.96%` / `-0.068661` | `-0.010345` (`[-0.0469, +0.0256]`, `NO_SKILL`) | `+0.0740` (auxiliary) |
| **`60m`** (`n_oos=3,661`) | `+0.017751` (`[+0.0061, +0.0298]`, *raw flag*) | **`62.79%` / `-0.024037`** | `+0.023688` (`[+0.0018, +0.0464]`, *vol clustering*) | `+0.0526` (auxiliary) |

> **Critical Audit Warning on `60m` `triple_barrier` and `tradeable_move`:** Do **NOT** adopt either target for directional option-buying signals without further research. `60m` `triple_barrier` class counts are severely imbalanced (`[SL=-1: 2004, TIMEOUT=0: 1197, T1=+1: 1148]`) due to asymmetric barriers (`down=0.1128% < up=0.1410%`) combined with conservative SL-first tie-breaking. Consequently, its raw `62.79%` non-flat accuracy triggers the `>60%` smell warning while its UP-vs-DOWN Brier Skill Score is **negative (`-0.024037`)** — worse than climatology! Similarly, `tradeable_move` (`|ret| > 0.1478%`) reflects intraday volatility clustering (predicting *how big*, not *which direction*), consistent with positive `realized_range` OOS R² (`+0.05` to `+0.11`).

---

## 4. Plain List of Verified vs Unverified Claims

### Verified Claims
- Pre-registered expanding purged walk-forward harness catches temporal overlap and future-feature leakage canaries.
- Canonical horizons match strictly between Python (`HORIZON_CONFIGS`) and TypeScript (`HORIZON_SPECS`), enforced by automated parity tests.
- Intraday labels never cross IST `15:30 -> 09:15` session boundaries; deadband thresholds are fit on training folds only.
- Synthetic padding is isolated strictly to `is_demo=True`; fabricated option quotes (`ltp*0.996`, `ltp*1.004`, `iv=0.14`, `ltp*0.99`) and hardcoded 5-stock breadth have been removed.
- Heuristic `_barrier_hit_probability` linear tilt has been deleted; `SignalEngine` requires `VERIFIED_SKILL`, a verified barrier-hit estimator, and positive EV lower bound after statutory charges (without double-counting bid/ask spreads).
- Serverless TypeScript fallback never claims `ml_service_connected: true`, never fakes retraining (`503 UNAVAILABLE`), and labels its backtest `UNDERLYING_ONLY_PROXY`.
- Backtest engine enforces 4 distinct modes (`SYNTHETIC_TEST`, `UNDERLYING_ONLY_PROXY`, `HISTORICAL_OPTION_REPLAY`, `LIVE_PAPER_TRADING`) and strict PIT timestamp validation.
- Paper-trading ledger enforces risk-based sizing, gap stress, daily loss limit, portfolio/correlated exposure caps, expiry-day lot limit, spread/stale/calibration/drift circuit breakers, and kill switch — expected return cannot override risk limits.
- Zero live broker order-execution paths (`place_order`, `modify_order`, `cancel_order`) exist.

### Unverified / Data-Dependent Claims
- **Profitability:** Unverified. No historical option-chain bid/ask archive is cached locally, and no directional horizon exhibits demonstrated out-of-sample skill.
- **Intraday F&O microstructure models (`price_plus_intraday_fno`):** Blocked until `OptionChainRecorder` accumulates `>= 250` recorded IST sessions in Parquet (`recorded_sessions = 0` currently).
- **Daily NSE F&O / FII / DII / participant OI signal value:** Blocked locally because NSE UDiFF bhavcopy, FII/DII, and participant OI archives are not cached (9/24 features are 100% `NaN`).
- **Contract-level option premium & barrier-hit ML model:** Code & fail-closed plumbing are implemented and unit-tested, but `barrier_fitted=False` in runtime because verified historical option-path outcomes are absent.
- **`1m`, `5m`, `intraday` trained ML models:** Require multi-session historical bar archives beyond local cache; currently return `INSUFFICIENT_DATA` / `NO_TRADE`.
- **Live broker adapters (Kite / Upstox / Dhan):** Verified with mocked HTTP unit tests only; no live broker credentials were configured or used.

---

## 5. Volatility-Edge Evaluation & India VIX VRP Proxy (Phase 10, R8 — `signal_wiring: NONE`)

> [!IMPORTANT]
> **`VERIFIED_VOL_SKILL` TRIGGERED (NOT Exported to `apps/web`, NOT Wired to Signals):**  
> Continuous variance forecasting beats `EWMA(0.94)` and `persistence` on **`mse_log_rv`** across `1d`, `3d`, and `60m` (`5/5` folds positive, `CI4x` lower bound `+0.24` to `+0.59`), and beats `persistence` on **`QLIKE`** across `1d` and `3d`. **However, NO model clears `QLIKE` vs `EWMA(0.94)` across all three block lengths `b/2b/4b`**, and **`India VIX` is a 30-day constant-maturity proxy — NOT traded option IV. Zero option P&L is claimed, and no artifact has been exported to `apps/web`.**

Source: `services/nifty-fno/docs/vol_edge_report.json` (Protocol `v1.1.0`, `vol_nsei` lineage, `n_cand` cumulative up to `32`, `signal_wiring: NONE`).

| Horizon (`n_oos` / `n_eff`) | Candidate | `QLIKE` vs `EWMA(0.94)` Skill (CI `4x`) | `QLIKE` vs `persistence` Skill (CI `4x`) | `MSE log-RV` vs `EWMA(0.94)` Skill (CI `4x`) | `MSE log-RV` vs `persistence` Skill (CI `4x`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`1d`** (`971` / `971`) | `har_rv` | `+0.0637` (`[-0.252, +0.281]`, `NO_VOL_SKILL`) | `+0.3748` (`[+0.170, +0.516]`, **`VERIFIED_VOL_SKILL`**) | `+0.4882` (`[+0.332, +0.596]`, **`VERIFIED_VOL_SKILL`**) | `+0.3319` (`[+0.255, +0.395]`, **`VERIFIED_VOL_SKILL`**) |
| **`1d`** (`971` / `971`) | `ridge_log_rv` | `+0.1279` (`[-0.109, +0.327]`, `NO_VOL_SKILL`) | `+0.4177` (`[+0.262, +0.552]`, **`VERIFIED_VOL_SKILL`**) | `+0.4911` (`[+0.335, +0.594]`, **`VERIFIED_VOL_SKILL`**) | `+0.3356` (`[+0.242, +0.428]`, **`VERIFIED_VOL_SKILL`**) |
| **`3d`** (`966` / `322`) | `har_rv` | `+0.2097` (`[-0.063, +0.482]`, `NO_VOL_SKILL`) | `+0.5391` (`[+0.289, +0.688]`, **`VERIFIED_VOL_SKILL`**) | `+0.5069` (`[+0.277, +0.627]`, **`VERIFIED_VOL_SKILL`**) | `+0.4846` (`[+0.349, +0.580]`, **`VERIFIED_VOL_SKILL`**) |
| **`3d`** (`966` / `322`) | `ridge_log_rv` | `+0.2440` (`[-0.027, +0.417]`, `NO_VOL_SKILL`) | `+0.5591` (`[+0.420, +0.675]`, **`VERIFIED_VOL_SKILL`**) | `+0.3881` (`[-0.014, +0.608]`, `NO_VOL_SKILL`) | `+0.3604` (`[+0.131, +0.519]`, **`VERIFIED_VOL_SKILL`**) |
| **`5d`** (`961` / `192`) | `har_rv` / `ridge` | `+0.2275` / `+0.2479` (`INSUFFICIENT_SAMPLES`) | `+0.6430` / `+0.6525` (`INSUFFICIENT_SAMPLES`) | `+0.4951` / `+0.3354` (`INSUFFICIENT_SAMPLES`) | `+0.5498` / `+0.4074` (`INSUFFICIENT_SAMPLES`) |
| **`60m`** (`3,626` / `3,626`) | `har_rv` | `+0.1166` (`[-0.135, +0.263]`, `NO_VOL_SKILL`) | `+0.0041` (`[-0.333, +0.157]`, `NO_VOL_SKILL`) | `+0.6103` (`[+0.518, +0.686]`, **`VERIFIED_VOL_SKILL`**) | `+0.3382` (`[+0.290, +0.378]`, **`VERIFIED_VOL_SKILL`**) |
| **`60m`** (`3,626` / `3,626`) | `ridge_log_rv` | `+0.1124` (`[-0.251, +0.299]`, `NO_VOL_SKILL`) | `-0.0007` (`[-0.475, +0.189]`, `NO_VOL_SKILL`) | **`+0.6579`** (`[+0.588, +0.711]`, **`VERIFIED_VOL_SKILL`**) | **`+0.4190`** (`[+0.354, +0.467]`, **`VERIFIED_VOL_SKILL`**) |

*Key Econometric Caveats:*
1. `exp(E[log(RV)])` optimizes `MSE log-RV` (geometric mean), whereas `QLIKE` penalizes under-predicting variance spikes (Jensen's inequality) — explaining why `QLIKE` vs `EWMA(0.94)` fails to clear `0` even with large `MSE log-RV` skill.
2. Daily `GARCH(1,1)` / `EGARCH(1,1)` fit once per fold underperformed rolling `EWMA(0.94)` (`-0.14` to `-5.20` skill) except `3d` `egarch_11` `qlike_vs_persistence` (`+0.3317`).
3. **VRP Proxy (`(VIX/100)^2 * k/252 - GK_RV_fwd`):** positive `91.86%` (`1d`), `94.51%` (`3d`), `95.21%` (`5d`). `sign_accuracy_of_vix_minus_forecast` (`91.56%`, `94.10%`, `93.03%`) is **slightly below** the trivial always-positive baseline. Part of the gap reflects intraday Garman-Klass omitting overnight close-to-open gaps. `oos_r2_vs_zero_vrp` = `0.2329` (`1d`), `0.3813` (`3d`), `0.4769` (`5d`).

