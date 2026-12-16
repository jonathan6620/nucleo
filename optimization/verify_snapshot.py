"""Verify archived source hashes and parse Python without importing it."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "SOURCE_MANIFEST.json").read_text())
    for record in manifest["files"]:
        path = root / record["path"]
        data = path.read_bytes()
        if len(data) != record["bytes"] or hashlib.sha256(data).hexdigest() != record["sha256"]:
            raise SystemExit(f"Snapshot mismatch: {record['path']}")
        if path.suffix == ".py":
            ast.parse(data, filename=str(path))
    print(f"Verified {len(manifest['files'])} archived files and Python syntax; no GPU work.")


if __name__ == "__main__":
    main()
