"""Audited one-worker provisioning followed by checksum-verified staging."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> None:
    if not (ROOT / "deployment.json").exists():
        subprocess.run([sys.executable, str(ROOT / "provision.py")], check=True)
    subprocess.run([sys.executable, str(ROOT / "stage.py")], check=True)


if __name__ == "__main__":
    main()
