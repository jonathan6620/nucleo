"""Allocate at most one replacement and stage recovered inputs from the supervisor."""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SUP = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "root@192.241.185.35"]
ARCHIVE = "/mnt/new5-hth-starting-placement-v6-20261122/nucleo-native-path-20261216"
WS = "/workspace/nucleo-native-stages"


def main() -> None:
    if not (ROOT / "deployment.json").exists():
        subprocess.run([sys.executable, str(ROOT / "provision.py")], check=True)
    d = json.loads((ROOT / "deployment.json").read_text())["ssh"]
    ssh = [
        "ssh",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "ConnectTimeout=15",
        "-p",
        str(d["port"]),
    ]
    host = "root@" + d["ip"]
    subprocess.run(ssh + [host, "mkdir -p " + WS + "/export"], check=True)
    files = [
        str(p) for p in ROOT.iterdir() if p.suffix in (".py", ".sh") or p.name == "manifest.json"
    ]
    subprocess.run(
        ["rsync", "-rtz", "--checksum", "-e", shlex.join(ssh), *files, host + ":" + WS + "/"],
        check=True,
    )
    transfer = [
        "rsync",
        "-rt",
        "--checksum",
        "-e",
        shlex.join(ssh + ["-i", "/etc/workflow-supervision/id_ed25519"]),
        ARCHIVE + "/capture.pt",
        ARCHIVE + "/operations/native_stage.so",
        host + ":" + WS + "/",
    ]
    subprocess.run(SUP + [shlex.join(transfer)], check=True)
    subprocess.run(ssh + [host, "cd " + WS + " && python3 driver.py launch"], check=True)


if __name__ == "__main__":
    main()
