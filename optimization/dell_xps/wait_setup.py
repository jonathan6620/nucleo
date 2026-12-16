"""Wait for the bounded setup lock, then require its readiness receipt."""
from __future__ import annotations

import fcntl
import json
import time
from pathlib import Path

root = Path(__file__).resolve().parent
deadline = time.monotonic() + 280
with (root / ".setup.lock").open("r") as lock:
    while True:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(lock, fcntl.LOCK_UN)
            break
        except BlockingIOError:
            if time.monotonic() >= deadline:
                raise TimeoutError("Setup wait exceeded its bound") from None
            time.sleep(2)
receipt = root / "readiness.json"
if not receipt.exists() or not json.loads(receipt.read_text())["ready"]:
    raise RuntimeError("Setup finished without a successful CUDA readiness receipt")
