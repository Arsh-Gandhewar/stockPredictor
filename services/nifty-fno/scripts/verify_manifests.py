"""Verify all tracked dataset manifests under docs/manifests/ against local data SHA256 digests."""

from __future__ import annotations

import json
from pathlib import Path
import sys

SERVICE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SERVICE_ROOT.parents[1]
sys.path.insert(0, str(SERVICE_ROOT / "src"))

from nifty_fno.ml.registry import verify_all_manifests


def main() -> None:
    manifests_dir = SERVICE_ROOT / "docs" / "manifests"
    res = verify_all_manifests(manifests_dir, repo_root=REPO_ROOT)
    print(json.dumps(res, indent=2))
    if not res["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
