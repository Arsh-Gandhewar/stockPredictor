"""Run-provenance guard & cryptographic config stamping (Round 4 Hard Constraint / F7)."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from pathlib import Path
import subprocess
from typing import Any, Sequence


REQUIRED_STAMP_FIELDS: tuple[str, ...] = (
    "git_head",
    "config_blob_sha256",
    "generated_at_utc",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_clean_config_tree(
    repo_root: Path,
    config_rel_dir: str = "services/nifty-fno/config",
) -> str:
    """Refuse to run if ANY file under `config/` differs from HEAD (modified, staged, deleted, or untracked).

    Returns the exact 40-character `git rev-parse HEAD` commit SHA.
    """
    status = subprocess.run(
        ["git", "status", "--porcelain", "--", config_rel_dir],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    if status.returncode != 0:
        raise RuntimeError(f"git status failed for config/ check: {status.stderr.strip()}")
    dirty_lines = [ln for ln in status.stdout.splitlines() if ln.strip()]
    if dirty_lines:
        preview = "; ".join(dirty_lines[:5])
        raise RuntimeError(
            f"Refusing to run evaluation: dirty or untracked files under config/ ({config_rel_dir}): {preview}"
        )
    head_proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    if head_proc.returncode != 0:
        raise RuntimeError(f"git rev-parse HEAD failed: {head_proc.stderr.strip()}")
    return head_proc.stdout.strip()


def build_run_provenance(
    config_paths: Sequence[Path],
    repo_root: Path,
    config_rel_dir: str = "services/nifty-fno/config",
) -> dict[str, Any]:
    """Assert clean `config/` tree and return mandatory provenance stamps for result JSONs."""
    git_head = assert_clean_config_tree(repo_root, config_rel_dir=config_rel_dir)
    root_resolved = repo_root.resolve()
    blob_hashes: dict[str, str] = {}
    for cfg in sorted(config_paths, key=lambda p: str(p)):
        cfg_res = cfg.resolve()
        if not cfg_res.exists():
            raise FileNotFoundError(f"Config file missing for provenance stamp: {cfg_res}")
        rel = str(cfg_res.relative_to(root_resolved)).replace("\\", "/")
        blob_hashes[rel] = _sha256_file(cfg_res)
    return {
        "git_head": git_head,
        "config_blob_sha256": blob_hashes,
        "generated_at_utc": datetime.now(tz=timezone.utc).isoformat(),
    }
