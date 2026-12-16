"""Wait for one completed audited run, then dispatch one already reviewed cycle."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Any


def write(path: Path, data: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    for name in ("root", "study", "wait-for", "plan", "review", "receipt", "log", "queue-record"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--wait-seconds", type=int, default=3500)
    args = parser.parse_args()
    args.root = args.root.resolve()
    args.study = args.study.resolve()
    record = {
        "status": "waiting",
        "wait_for": str(args.wait_for),
        "plan": str(args.plan),
        "review": str(args.review),
        "receipt": str(args.receipt),
        "started_epoch": time.time(),
        "wait_limit_seconds": args.wait_seconds,
        "pause_marker": str(args.study / "PAUSED"),
    }
    if args.queue_record.exists() or args.receipt.exists():
        raise RuntimeError("Preserve existing queue/run receipts")
    write(args.queue_record, record)
    deadline = time.monotonic() + args.wait_seconds
    while time.monotonic() < deadline:
        if (args.study / "PAUSED").exists():
            record["status"] = "paused"
            write(args.queue_record, record)
            return 2
        try:
            prior = json.loads(args.wait_for.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            time.sleep(10)
            continue
        if prior.get("status") == "started":
            time.sleep(10)
            continue
        if prior.get("status") != "completed" or prior.get("returncode") != 0:
            record.update(
                status="needs_review",
                predecessor_status=prior.get("status"),
                predecessor_returncode=prior.get("returncode"),
            )
            write(args.queue_record, record)
            return 2
        break
    else:
        record["status"] = "wait_expired"
        write(args.queue_record, record)
        return 2
    if (args.study / "PAUSED").exists():
        record["status"] = "paused"
        write(args.queue_record, record)
        return 2
    argv = [
        str(args.root / ".venv/bin/python"),
        "scripts/research_audit.py",
        "run",
        str(args.plan.relative_to(args.root)),
        str(args.review.relative_to(args.root)),
        "--stage",
        "pilot",
        "--receipt",
        str(args.receipt.relative_to(args.root)),
    ]
    record.update(status="dispatching", argv=argv, dispatch_epoch=time.time())
    write(args.queue_record, record)
    with args.log.open("x") as log:
        done = subprocess.run(
            argv, cwd=args.root, stdout=log, stderr=subprocess.STDOUT, check=False, timeout=3800
        )
    record.update(status="finished", returncode=done.returncode, finished_epoch=time.time())
    write(args.queue_record, record)
    print(
        json.dumps(
            {
                "status": record["status"],
                "returncode": done.returncode,
                "receipt": str(args.receipt),
            }
        )
    )
    return done.returncode


if __name__ == "__main__":
    raise SystemExit(main())
