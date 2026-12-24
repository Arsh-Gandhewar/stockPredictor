"""Phase 12(e): Pre-registration verifier checking docs/*.json against frozen config/*.yaml git history.

For every evaluation result JSON in `docs/`, checks that every referenced feature set, learner/candidate,
loss, baseline, and protocol version is declared in a frozen `config/*.yaml` whose last commit is strictly
older than the result file's first commit (or currently committed ahead of an untracked/modified result).

Never rewrites history; reports historical violations (e.g. Phase 9, Phase 10) transparently.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Optional

import yaml

SERVICE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SERVICE_ROOT.parents[1]

# Explicitly non-result metadata files excluded from candidate pre-registration enforcement
NON_RESULT_FILES = frozenset(
    {
        "candidate_registry.json",
        "nse_archive_coverage_report.json",
        "eval_baseline_pre_fix.json",
        "phase12_production_power_curve.json",
        "local_llm_benchmark.json",
    }
)


def _git_first_commit(rel_path: str) -> Optional[tuple[str, int]]:
    # F7: Do NOT use --follow; rename-similarity heuristics misattribute newly added reports to older commits.
    proc = subprocess.run(
        ["git", "log", "--diff-filter=A", "--format=%H|%ct", "-n", "1", "--", rel_path],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    line = proc.stdout.strip().splitlines()
    if proc.returncode != 0 or not line:
        return None
    sha, ts = line[0].split("|", 1)
    return sha, int(ts)


def _git_last_commit(rel_path: str) -> Optional[tuple[str, int]]:
    proc = subprocess.run(
        ["git", "log", "--format=%H|%ct", "-n", "1", "--", rel_path],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    line = proc.stdout.strip().splitlines()
    if proc.returncode != 0 or not line:
        return None
    sha, ts = line[0].split("|", 1)
    return sha, int(ts)


def _git_is_ancestor(older_sha: str, newer_sha: str) -> bool:
    proc = subprocess.run(
        ["git", "merge-base", "--is-ancestor", older_sha, newer_sha],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0


def _collect_config_symbols(config_path: Path) -> dict[str, set[str]]:
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    feature_sets: set[str] = set()
    learners: set[str] = set()
    losses: set[str] = set()
    baselines: set[str] = set()
    protocols: set[str] = set()

    if "protocol_version" in raw:
        protocols.add(str(raw["protocol_version"]))
    for k in (raw.get("feature_sets") or {}).keys():
        feature_sets.add(str(k))
    for section in ("learners", "candidates"):
        val = raw.get(section)
        if isinstance(val, dict):
            learners.update(str(k) for k in val.keys())
        elif isinstance(val, list):
            learners.update(str(x) for x in val)
    for k in (raw.get("losses") or {}).keys():
        losses.add(str(k))
    for k in (raw.get("baselines") or {}).keys():
        baselines.add(str(k))
    # Also allow list-form losses / baselines
    if isinstance(raw.get("losses"), list):
        losses.update(str(x) for x in raw["losses"])
    if isinstance(raw.get("baselines"), list):
        baselines.update(str(x) for x in raw["baselines"])
    # Support replay config keys
    if isinstance(raw.get("strategies"), dict):
        learners.update(str(k) for k in raw["strategies"].keys())
    # Support nested touch_model section (trade_view_v1.yaml)
    touch_cfg = raw.get("touch_model")
    if isinstance(touch_cfg, dict):
        for section in ("learners", "candidates"):
            if isinstance(touch_cfg.get(section), dict):
                learners.update(str(k) for k in touch_cfg[section].keys())
        if isinstance(touch_cfg.get("losses"), dict):
            losses.update(str(k) for k in touch_cfg["losses"].keys())
        if isinstance(touch_cfg.get("baselines"), dict):
            baselines.update(str(k) for k in touch_cfg["baselines"].keys())
    return {
        "feature_sets": feature_sets,
        "learners": learners,
        "losses": losses,
        "baselines": baselines,
        "protocols": protocols,
    }


def _extract_result_refs(path: Path) -> dict[str, set[str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    fs: set[str] = set()
    lr: set[str] = set()
    lo: set[str] = set()
    bl: set[str] = set()
    pv: set[str] = set()

    for key in ("protocol_version", "protocol_v1_1_0", "protocol_v1_2_0"):
        if key in data and data[key]:
            pv.add(str(data[key]))

    name = path.name
    if name == "vol_edge_report.json" or "vol_eval" in name or name.startswith(("phase13_vol", "phase17_vol", "phase22_vol", "phase27_vol", "phase30_vol")):
        for hv in (data.get("horizons") or {}).values():
            if not isinstance(hv, dict):
                continue
            for m_name, m_val in (hv.get("models") or {}).items():
                lr.add(str(m_name))
                if isinstance(m_val, dict):
                    for metric_key in m_val.keys():
                        if "_vs_" in metric_key:
                            l_part, b_part = metric_key.split("_vs_", 1)
                            lo.add(l_part)
                            bl.add(b_part)
    elif name == "daily_fno_eval_report.json":
        comp = (data.get("comparison") or {}).get("horizons") or {}
        for hv in comp.values():
            for fs_name in (hv.get("comparisons") or {}).keys():
                fs.add(str(fs_name))
        lr.add("legacy_lgbm")
    elif name == "ablation_phase5.json":
        for hv in (data.get("horizons") or {}).values():
            for fs_name in (hv.get("ablation") or {}).keys():
                fs.add(str(fs_name))
    elif name.startswith("phase18_fno_v3"):
        for hv in (data.get("horizons") or {}).values():
            if not isinstance(hv, dict):
                continue
            for k, v in hv.items():
                if isinstance(v, dict) and "learners" in v:
                    fs.add(str(k))
                    for l_name in (v.get("learners") or {}).keys():
                        lr.add(str(l_name))
        for hv in (data.get("vol_iv_evaluation") or {}).values():
            if not isinstance(hv, dict):
                continue
            for m_name, m_val in (hv.get("models") or {}).items():
                lr.add(str(m_name))
                if isinstance(m_val, dict):
                    for metric_key in m_val.keys():
                        if "_vs_" in metric_key:
                            l_part, b_part = metric_key.split("_vs_", 1)
                            lo.add(l_part)
                            bl.add(b_part)
    elif name.startswith(("phase21_asia_lead", "phase22_asia_t1", "phase25_asia_intraday")):
        for fs_name, fv in (data.get("T2_after_open_direction") or {}).items():
            fs.add(str(fs_name))
            if isinstance(fv, dict):
                for l_name in fv.keys():
                    lr.add(str(l_name))
    elif name.startswith(("phase16_option_replay", "phase19_option_replay", "phase22_option_replay")):
        for s_name, s_val in (data.get("baselines") or {}).items():
            if isinstance(s_val, dict) and s_val.get("structure"):
                lr.add(str(s_val["structure"]))
            else:
                lr.add(str(s_name))
    elif name.startswith(("phase24_vrp", "phase30_vrp")):
        for hv in (data.get("horizons") or {}).values():
            if isinstance(hv, dict):
                for m_name in (hv.get("models") or {}).keys():
                    lr.add(str(m_name))
    elif name.startswith("phase32_touch"):
        lr.add("logreg_touch_l2")
        bl.add("vol_scaled_historical")
        lo.add("brier")
    elif name.startswith(("phase26_panel_pooling", "phase26_nifty_only")):
        pass
    else:
        for hv in (data.get("horizons") or {}).values():
            if not isinstance(hv, dict):
                continue
            for k, v in hv.items():
                if isinstance(v, dict) and "learners" in v:
                    fs.add(str(k))
                    for l_name in (v.get("learners") or {}).keys():
                        lr.add(str(l_name))

    return {
        "feature_sets": fs,
        "learners": lr,
        "losses": lo,
        "baselines": bl,
        "protocols": pv,
    }


REQUIRED_STAMP_FIELDS = ("git_head", "config_blob_sha256", "generated_at_utc")


def check_preregistration(
    *,
    strict_from_commit: Optional[str] = None,
    require_stamps_from_commit: Optional[str] = None,
) -> dict[str, Any]:
    config_dir = SERVICE_ROOT / "config"
    docs_dir = SERVICE_ROOT / "docs"

    # Map every config/*.yaml to its symbols & last git commit
    configs_info: list[dict[str, Any]] = []
    for cfg_path in sorted(config_dir.glob("*.yaml")):
        rel = str(cfg_path.resolve().relative_to(REPO_ROOT.resolve())).replace("\\", "/")
        last_c = _git_last_commit(rel)
        configs_info.append(
            {
                "file": rel,
                "name": cfg_path.name,
                "commit": last_c,
                "symbols": _collect_config_symbols(cfg_path),
            }
        )

    violations: list[dict[str, Any]] = []
    checked: list[str] = []
    unstamped_files: list[str] = []
    stamp_violations: list[dict[str, Any]] = []

    for doc_path in sorted(docs_dir.glob("*.json")):
        if doc_path.name in NON_RESULT_FILES:
            continue
        rel = str(doc_path.resolve().relative_to(REPO_ROOT.resolve())).replace("\\", "/")
        doc_rel_short = f"docs/{doc_path.name}"
        first_c = _git_first_commit(rel)

        # Optionally restrict pass/fail strictly to results introduced after `strict_from_commit`
        if strict_from_commit is not None and first_c is not None:
            if _git_is_ancestor(first_c[0], strict_from_commit):
                continue

        checked.append(doc_rel_short)
        raw_doc = json.loads(doc_path.read_text(encoding="utf-8"))
        missing_stamps = [k for k in REQUIRED_STAMP_FIELDS if not raw_doc.get(k)]
        if missing_stamps:
            unstamped_files.append(doc_rel_short)
            if require_stamps_from_commit is not None:
                is_old = first_c is not None and _git_is_ancestor(first_c[0], require_stamps_from_commit)
                if not is_old:
                    stamp_violations.append({"file": doc_rel_short, "missing_fields": missing_stamps})

        refs = _extract_result_refs(doc_path)
        missing_or_late: list[dict[str, Any]] = []

        for category, names in refs.items():
            for sym in sorted(names):
                matched_any = False
                matched_prior = False
                for cfg in configs_info:
                    if sym not in cfg["symbols"][category]:
                        continue
                    matched_any = True
                    cfg_c = cfg["commit"]
                    if cfg_c is None:
                        continue
                    if first_c is None:
                        # Untracked/new result file: any already-committed config predates it
                        matched_prior = True
                    elif cfg_c[0] != first_c[0] and _git_is_ancestor(cfg_c[0], first_c[0]):
                        matched_prior = True
                if not matched_any:
                    missing_or_late.append({"category": category, "symbol": sym, "reason": "NOT_IN_ANY_CONFIG_YAML"})
                elif not matched_prior:
                    missing_or_late.append({"category": category, "symbol": sym, "reason": "CONFIG_NOT_COMMITTED_BEFORE_RESULT"})

        if missing_or_late:
            violations.append(
                {
                    "file": doc_rel_short,
                    "first_commit": first_c[0][:7] if first_c else "UNCOMMITTED",
                    "issues": missing_or_late,
                }
            )

    return {
        "ok": len(violations) == 0 and len(stamp_violations) == 0,
        "strict_from_commit": strict_from_commit,
        "require_stamps_from_commit": require_stamps_from_commit,
        "checked_files": checked,
        "unstamped_files": unstamped_files,
        "stamp_violations": stamp_violations,
        "violations": violations,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strict-from-commit", default=None)
    parser.add_argument("--require-stamps-from-commit", default=None)
    parser.add_argument("--format", default="text", choices=["text", "json"])
    args = parser.parse_args()

    res = check_preregistration(
        strict_from_commit=args.strict_from_commit,
        require_stamps_from_commit=args.require_stamps_from_commit,
    )
    if args.format == "json":
        print(json.dumps(res, indent=2))
    else:
        print(
            f"Pre-registration check: ok={res['ok']} "
            f"(checked={len(res['checked_files'])}, violations={len(res['violations'])}, "
            f"unstamped={len(res['unstamped_files'])}, stamp_violations={len(res['stamp_violations'])})"
        )
        for v in res["violations"]:
            print(f"  - {v['file']} (first={v['first_commit']}): {len(v['issues'])} issues")
            for iss in v["issues"][:10]:
                print(f"      * {iss['category']}:{iss['symbol']} -> {iss['reason']}")
        for sv in res["stamp_violations"]:
            print(f"  - UNSTAMPED (required): {sv['file']} missing {sv['missing_fields']}")
    if not res["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
