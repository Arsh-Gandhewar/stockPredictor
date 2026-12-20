"""Candidate evaluation registry (R2) and tracked dataset manifest verification (R3)."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import platform
from typing import Any, Optional

import lightgbm
import numpy
import pandas as pd
import scipy
import sklearn


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _library_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "pandas": pandas_version(),
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "lightgbm": lightgbm.__version__,
    }


def pandas_version() -> str:
    return pd.__version__


def load_registry(registry_path: Path) -> dict[str, Any]:
    if not registry_path.exists():
        return {"schema_version": "candidate-registry-v1", "entries": []}
    return json.loads(registry_path.read_text(encoding="utf-8"))


def save_registry(registry_path: Path, data: dict[str, Any]) -> None:
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(json.dumps(data, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def _combo_key(entry: dict[str, Any]) -> tuple[str, str, str, str, str]:
    return (
        str(entry["lineage"]),
        str(entry["horizon"]),
        str(entry["feature_set"]),
        str(entry["learner_family"]),
        str(entry["target"]),
    )


def register_candidate_evaluation(
    registry_path: Path,
    *,
    lineage: str,
    horizon: str,
    feature_set: str,
    learner_family: str,
    target: str,
    protocol_version: str,
    data_manifest_hash: str,
    status: str = "DIAGNOSTIC",
    verdict: Optional[str] = None,
    bss: Optional[float] = None,
    notes: Optional[str] = None,
) -> dict[str, Any]:
    """
    Append or update a unique `(lineage, horizon, feature_set, learner_family, target)`
    combination in the tracked candidate registry so cumulative multiple testing is counted.
    """
    reg = load_registry(registry_path)
    entries: list[dict[str, Any]] = list(reg.get("entries", []))
    new_entry: dict[str, Any] = {
        "lineage": lineage,
        "horizon": horizon,
        "feature_set": feature_set,
        "learner_family": learner_family,
        "target": target,
        "protocol_version": protocol_version,
        "data_manifest_hash": data_manifest_hash,
        "status": status,
        "verdict": verdict,
        "bss": round(float(bss), 6) if bss is not None else None,
        "recorded_at_utc": datetime.now(tz=timezone.utc).isoformat(),
        "notes": notes,
    }
    key = _combo_key(new_entry)
    replaced = False
    for idx, existing in enumerate(entries):
        if _combo_key(existing) == key:
            # Preserve earliest registration date; update latest metadata
            new_entry["first_registered_at_utc"] = existing.get("first_registered_at_utc", existing.get("recorded_at_utc"))
            entries[idx] = new_entry
            replaced = True
            break
    if not replaced:
        new_entry["first_registered_at_utc"] = new_entry["recorded_at_utc"]
        entries.append(new_entry)
    reg["entries"] = entries
    save_registry(registry_path, reg)
    return new_entry


def count_lineage_candidates(registry_path: Path, lineage: str) -> int:
    """Count distinct registered `(horizon, feature_set, learner_family, target)` combinations for a lineage."""
    reg = load_registry(registry_path)
    keys = {
        (e["horizon"], e["feature_set"], e["learner_family"], e["target"])
        for e in reg.get("entries", [])
        if e.get("lineage") == lineage
    }
    return len(keys)


def build_dataset_manifest(
    *,
    dataset_name: str,
    file_path: Path,
    source: str,
    symbol: str,
    interval: str,
    schema_version: str,
    repo_root: Path,
    fetched_at: Optional[str] = None,
    ts_col: str = "event_time",
) -> dict[str, Any]:
    """Build a deterministic tracked manifest JSON for a local data file (which itself stays gitignored)."""
    sha256 = compute_file_sha256(file_path)
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(file_path)
    elif suffix == ".parquet":
        df = pd.read_parquet(file_path)
    else:
        raise ValueError(f"Unsupported dataset format for manifest: {file_path}")

    rows = int(len(df))
    first_ts: Optional[str] = None
    last_ts: Optional[str] = None
    for cand_col in (ts_col, "event_time", "trade_date", "date"):
        if cand_col in df.columns and rows > 0:
            first_ts = str(df[cand_col].iloc[0])
            last_ts = str(df[cand_col].iloc[-1])
            break

    try:
        rel_path = str(file_path.resolve().relative_to(repo_root.resolve())).replace("\\", "/")
    except ValueError:
        rel_path = str(file_path).replace("\\", "/")

    manifest: dict[str, Any] = {
        "dataset_name": dataset_name,
        "relative_path": rel_path,
        "source": source,
        "symbol": symbol,
        "interval": interval,
        "fetched_at": fetched_at or datetime.now(tz=timezone.utc).isoformat(),
        "rows": rows,
        "columns": list(df.columns),
        "first_timestamp": first_ts,
        "last_timestamp": last_ts,
        "sha256": sha256,
        "schema_version": schema_version,
        "library_versions": _library_versions(),
    }
    manifest["manifest_hash"] = hashlib.sha256(
        json.dumps(
            {
                "dataset_name": dataset_name,
                "sha256": sha256,
                "rows": rows,
                "first_timestamp": first_ts,
                "last_timestamp": last_ts,
                "schema_version": schema_version,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:16]
    return manifest


def write_dataset_manifest(manifest: dict[str, Any], manifests_dir: Path) -> Path:
    manifests_dir.mkdir(parents=True, exist_ok=True)
    out = manifests_dir / f"{manifest['dataset_name']}.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return out


PER_FILE_MANIFEST_COLUMNS: tuple[str, ...] = (
    "trade_date",
    "url",
    "http_status",
    "bytes",
    "sha256",
    "fetched_at",
    "last_modified",
    "etag",
    "parser_version",
    "artifact_kind",
    "relative_path",
)


def write_per_file_manifest_csv_gz(rows: list[dict[str, Any]], out_path: Path) -> Path:
    """Write a deterministic gzipped per-file provenance manifest CSV."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sorted_rows = sorted(
        rows,
        key=lambda r: (str(r.get("trade_date", "")), str(r.get("relative_path", ""))),
    )
    with gzip.open(out_path, mode="wt", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(PER_FILE_MANIFEST_COLUMNS))
        writer.writeheader()
        for row in sorted_rows:
            writer.writerow({col: row.get(col, "") for col in PER_FILE_MANIFEST_COLUMNS})
    return out_path


def read_per_file_manifest_csv_gz(path: Path) -> list[dict[str, str]]:
    with gzip.open(path, mode="rt", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def verify_all_manifests(manifests_dir: Path, *, repo_root: Path) -> dict[str, Any]:
    """Verify both single-file JSON manifests and per-file `*_files.csv.gz` NSE manifests."""
    if not manifests_dir.exists():
        return {"ok": False, "verified": 0, "missing": [], "mismatches": [], "empty_datasets": [], "error": "manifests_dir_missing"}
    verified = 0
    per_file_verified = 0
    missing: list[str] = []
    mismatches: list[dict[str, str]] = []
    empty_datasets: list[str] = []
    for man_file in sorted(manifests_dir.glob("*.json")):
        man = json.loads(man_file.read_text(encoding="utf-8"))
        per_file_rel = man.get("per_file_manifest")
        if per_file_rel:
            pf_path = repo_root / str(per_file_rel)
            if not pf_path.exists():
                # Allow service-relative path when called with service_root vs repo_root
                pf_path = manifests_dir.parent.parent / str(per_file_rel)
            if not pf_path.exists():
                pf_path = manifests_dir / Path(str(per_file_rel)).name
            if not pf_path.exists():
                missing.append(str(per_file_rel))
                continue
            rows = read_per_file_manifest_csv_gz(pf_path)
            present_rows = [r for r in rows if r.get("relative_path") and r.get("sha256")]
            if not present_rows and int(man.get("present_days", 0)) == 0:
                empty_datasets.append(str(man.get("dataset_name", man_file.stem)))
                continue
            for r in present_rows:
                rel = str(r["relative_path"])
                target = repo_root / rel
                if not target.exists():
                    missing.append(rel)
                    continue
                actual_bytes = target.stat().st_size
                actual_sha = compute_file_sha256(target)
                exp_bytes = int(r["bytes"]) if str(r.get("bytes", "")).strip().isdigit() else None
                if actual_sha != r["sha256"] or (exp_bytes is not None and actual_bytes != exp_bytes):
                    mismatches.append(
                        {
                            "dataset": str(man.get("dataset_name", man_file.stem)),
                            "path": rel,
                            "expected_sha256": str(r["sha256"]),
                            "actual_sha256": actual_sha,
                        }
                    )
                else:
                    per_file_verified += 1
            verified += 1
            continue

        rel_path = man.get("relative_path")
        if not rel_path:
            if int(man.get("present_days", 0)) == 0:
                empty_datasets.append(str(man.get("dataset_name", man_file.stem)))
            continue
        target = repo_root / rel_path
        if not target.exists():
            missing.append(rel_path)
            continue
        actual_sha = compute_file_sha256(target)
        if actual_sha != man["sha256"]:
            mismatches.append(
                {
                    "dataset": man.get("dataset_name", man_file.stem),
                    "path": rel_path,
                    "expected_sha256": man["sha256"],
                    "actual_sha256": actual_sha,
                }
            )
        else:
            verified += 1
    return {
        "ok": (len(missing) == 0 and len(mismatches) == 0 and verified > 0),
        "verified": verified,
        "per_file_verified": per_file_verified,
        "missing": missing,
        "mismatches": mismatches,
        "empty_datasets": empty_datasets,
    }


def seed_registry_from_existing_reports(
    *,
    registry_path: Path,
    ablation_path: Optional[Path] = None,
    daily_report_path: Optional[Path] = None,
    bundle_path: Optional[Path] = None,
) -> dict[str, int]:
    """Seed `docs/candidate_registry.json` from Round 1 outputs so every past look counts toward Bonferroni."""
    counts = {"ablation": 0, "daily": 0, "bundle": 0}
    if ablation_path and ablation_path.exists():
        ab = json.loads(ablation_path.read_text(encoding="utf-8"))
        for h, h_data in ab.get("horizons", {}).items():
            for fs_name, fs_res in h_data.get("ablation", {}).items():
                register_candidate_evaluation(
                    registry_path,
                    lineage="intraday_nsei",
                    horizon=h,
                    feature_set=fs_name,
                    learner_family="lgbm_depth3",
                    target="direction_3c",
                    protocol_version="1.0.0",
                    data_manifest_hash="seeded-phase5-ablation",
                    status="DIAGNOSTIC",
                    verdict=fs_res.get("skill_verdict"),
                    bss=fs_res.get("bss"),
                    notes="Seeded from docs/ablation_phase5.json",
                )
                counts["ablation"] += 1
            for t_name, t_res in h_data.get("alternative_targets_price_only", {}).items():
                register_candidate_evaluation(
                    registry_path,
                    lineage="intraday_nsei",
                    horizon=h,
                    feature_set="price_only_12",
                    learner_family="lgbm_depth3",
                    target=t_name,
                    protocol_version="1.0.0",
                    data_manifest_hash="seeded-phase5-ablation",
                    status="DIAGNOSTIC",
                    verdict=t_res.get("skill_verdict"),
                    bss=t_res.get("bss_or_r2"),
                    notes="Seeded from docs/ablation_phase5.json alternative targets",
                )
                counts["ablation"] += 1

    if daily_report_path and daily_report_path.exists():
        dr = json.loads(daily_report_path.read_text(encoding="utf-8"))
        comp = dr.get("comparison", {})
        pv = str(comp.get("protocol_version", "1.0.0"))
        for h, h_data in comp.get("horizons", {}).items():
            for fs_name, fs_res in h_data.get("comparisons", {}).items():
                register_candidate_evaluation(
                    registry_path,
                    lineage="daily_nsei",
                    horizon=h,
                    feature_set=fs_name,
                    learner_family="legacy_lgbm",
                    target="direction_3c",
                    protocol_version=pv,
                    data_manifest_hash="seeded-phase3-daily",
                    status="DIAGNOSTIC",
                    verdict=fs_res.get("skill_verdict"),
                    bss=fs_res.get("bss"),
                    notes="Seeded from docs/daily_fno_eval_report.json (legacy Round 1 learner)",
                )
                counts["daily"] += 1

    if bundle_path and bundle_path.exists():
        bn = json.loads(bundle_path.read_text(encoding="utf-8"))
        for h, h_data in bn.get("horizons", {}).items():
            register_candidate_evaluation(
                registry_path,
                lineage="intraday_nsei",
                horizon=h,
                feature_set="full_36",
                learner_family="lgbm_logreg_iso_stack",
                target="direction_3c",
                protocol_version=str(h_data.get("evaluation_protocol_version", "1.0.0")),
                data_manifest_hash="seeded-phase1-bundle",
                status="PRIMARY",
                verdict=h_data.get("skill_verdict"),
                bss=h_data.get("bss"),
                notes="Seeded from Round 1 short_term_bundle.json",
            )
            counts["bundle"] += 1

    return counts
