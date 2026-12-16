#!/usr/bin/env python3
"""Recover the exact approved Nucleo checkpoint with a bounded resumable transfer."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

SHA256 = "88a1d8ff7ba7e40632434067745e6cd0446fb154c6deaeb09895a99870d57d51"
SIZE = 1600317487
REVISION = "eba79155dbc6ba2e9923ac7112e42dfaeeaf1d2b"
URL = f"https://huggingface.co/RNA-Structure-AI-HHMI/nucleo/resolve/{REVISION}/nucleo_post_casp.pt"


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycle", type=Path, required=True)
    parser.add_argument("--max-seconds", type=int, default=480)
    args = parser.parse_args()
    root = args.cycle.resolve() / "checkpoint"
    root.mkdir(parents=True, exist_ok=True)
    target = root / "nucleo_post_casp.pt"
    partial = root / "nucleo_post_casp.pt.partial"
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    log = root / f"download.{stamp}.log"
    receipt: dict[str, Any] = {
        "started_utc": stamp,
        "url": URL,
        "release_tag": "v1.0.1",
        "revision": REVISION,
        "expected_sha256": SHA256,
        "expected_bytes": SIZE,
        "path": str(target),
        "log": str(log),
        "status": "preparing",
        "script_sha256": digest(Path(__file__)),
        "limit_download_and_disk_bytes": 4_000_000_000,
        "max_seconds": args.max_seconds,
        "gpu_execution": False,
    }
    started = time.monotonic()
    try:
        if target.exists():
            if target.stat().st_size != SIZE or digest(target) != SHA256:
                raise RuntimeError("Existing final checkpoint differs; preserving it")
            receipt["reused"] = True
        else:
            if shutil.disk_usage(root).free < 3_000_000_000:
                raise RuntimeError(
                    "Insufficient free space for checkpoint and requested CPU exports"
                )
            prior = partial.stat().st_size if partial.exists() else 0
            if prior > SIZE:
                raise RuntimeError("Existing partial checkpoint exceeds expected bytes")
            command = [
                "curl",
                "--location",
                "--fail",
                "--show-error",
                "--silent",
                "--continue-at",
                "-",
                "--connect-timeout",
                "15",
                "--max-time",
                str(max(1, args.max_seconds - 20)),
                "--max-filesize",
                str(SIZE),
                "--output",
                str(partial),
                URL,
            ]
            receipt.update(
                {"argv": command, "cwd": str(root), "resumed_bytes": prior, "status": "downloading"}
            )
            (root / "download.json").write_text(json.dumps(receipt, indent=2) + "\n")
            print(
                json.dumps({"status": "downloading", "bytes": SIZE, "resumed_bytes": prior}),
                flush=True,
            )
            with log.open("w") as handle:
                result = subprocess.run(
                    command,
                    cwd=root,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    check=False,
                    timeout=args.max_seconds,
                )
            receipt["returncode"] = result.returncode
            if result.returncode:
                raise RuntimeError(f"Download failed: {log.read_text()[-2000:]}")
            if partial.stat().st_size != SIZE or digest(partial) != SHA256:
                raise RuntimeError("Downloaded checkpoint fails size/SHA256 verification")
            partial.rename(target)
            receipt["downloaded_bytes"] = SIZE - prior
        receipt["sha256"] = SHA256
        receipt["bytes"] = SIZE
        receipt["status"] = "checkpoint_verified"
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        receipt["status"] = "blocked"
        receipt["error"] = str(exc)
    finally:
        receipt["elapsed_seconds"] = round(time.monotonic() - started, 3)
        receipt["completed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        data = json.dumps(receipt, indent=2) + "\n"
        (root / "download.json").write_text(data)
        (root / f"download.{stamp}.json").write_text(data)
        print(
            json.dumps(
                {key: receipt.get(key) for key in ("status", "elapsed_seconds", "bytes", "error")}
            ),
            flush=True,
        )
    return 0 if receipt["status"] == "checkpoint_verified" else 1


if __name__ == "__main__":
    raise SystemExit(main())
