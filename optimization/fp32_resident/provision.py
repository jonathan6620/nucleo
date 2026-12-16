"""Allocate one suitable worker, register independent guards, stage and launch."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[3]
CLI = "/tmp/nucleo-runpodctl-v3.2.0"
SUP = [
    "ssh",
    "-T",
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=20",
    "root@192.241.185.35",
]
GW = "/opt/workflow-supervision/.venv/bin/gw-supervise"
REMOTE_WS = "/workspace/nucleo-native-stages"
ARCHIVE_DEST = (
    "/mnt/new5-hth-starting-placement-v6-20261122/nucleo-native-path-20261216/fp32_resident"
)


def save(name: str, d: Any) -> None:
    (ROOT / name).write_text(json.dumps(d, indent=2) + "\n")


def call(args: list[str], check: bool = True) -> Any:
    p = subprocess.run([CLI, *args], capture_output=True, text=True, timeout=180)
    if check and p.returncode:
        raise RuntimeError(p.stderr)
    raw = p.stdout or p.stderr
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        lines = raw.splitlines()
        for index, line in enumerate(lines):
            if line.lstrip().startswith(("{", "[")):
                try:
                    return json.loads("\n".join(lines[index:]))
                except json.JSONDecodeError:
                    continue
        raise RuntimeError(f"CLI exit {p.returncode}: {raw}") from None


def main() -> None:
    if (ROOT / "deployment.json").exists():
        raise FileExistsError("Deployment exists; recover it instead of allocating twice")
    for line in (REPO / ".env").read_text().splitlines():
        if line.startswith("RUNPOD_API_KEY="):
            os.environ["RUNPOD_API_KEY"] = shlex.split(line.split("=", 1)[1])[0]
    manifest = json.loads((ROOT / "manifest.json").read_text())
    account = call(["user"])
    assert account["id"] == manifest["account"]
    assert not any(p.get("name") == manifest["id"] for p in call(["pod", "list", "--all"]))
    remote_key = subprocess.check_output(
        SUP + ["cat /etc/workflow-supervision/id_ed25519.pub"], text=True
    ).strip()
    keys = (Path.home() / ".ssh/id_ed25519.pub").read_text().strip() + "\n" + remote_key
    result: Any = None
    for gpu_id, cloud in [
        ("NVIDIA A100 80GB PCIe", "COMMUNITY"),
        ("NVIDIA A100-SXM4-80GB", "COMMUNITY"),
        ("NVIDIA A100 80GB PCIe", "SECURE"),
        ("NVIDIA A100-SXM4-80GB", "SECURE"),
    ]:
        result = call(
            [
                "pod",
                "create",
                "--name",
                manifest["id"],
                "--template-id",
                "runpod-torch-v280",
                "--gpu-id",
                gpu_id,
                "--gpu-count",
                "1",
                "--cloud-type",
                cloud,
                "--min-cuda-version",
                "12.8",
                "--container-disk-in-gb",
                "25",
                "--volume-in-gb",
                "90",
                "--ports",
                "22/tcp",
                "--ssh",
                "--env",
                json.dumps({"PUBLIC_KEY": keys}),
                "--wait",
                "--wait-timeout",
                "60s",
            ],
            False,
        )
        attempt = len(list(ROOT.glob("offer.allocation.*.json"))) + 1
        save(f"offer.allocation.{attempt}.json", result)
        matching = [p for p in call(["pod", "list", "--all"]) if p.get("name") == manifest["id"]]
        assert len(matching) <= 1, "Duplicate worker names; do not allocate again"
        if matching:
            result = matching[0]
            break
        if "id" in result:
            break
        if "no longer any instances available" not in str(result).lower():
            raise RuntimeError(result)
    if "id" not in result:
        raise RuntimeError(result)
    pid = result["id"]
    pod = call(["pod", "get", pid])
    save(
        "deployment.json",
        {k: pod.get(k) for k in ["id", "name", "costPerHr", "desiredStatus", "ssh"]},
    )
    try:
        assert pod["costPerHr"] <= 2.20
        command = [
            GW,
            "register",
            "--job-id",
            manifest["id"],
            "--owner",
            "geneweaver-protein-dna/full-intron-folding",
            "--provider",
            "runpod_research",
            "--resource",
            pid,
            "--completion",
            f"cd {REMOTE_WS} && python3 pipeline.py complete",
            "--deadline",
            "240s",
            "--cost-limit-usd",
            "0.18",
            "--poll-interval",
            "1m",
            "--retry-budget",
            "2",
            "--on-complete",
            "terminate",
            "--artifacts",
            f"{REMOTE_WS}/export:{ARCHIVE_DEST}:5",
        ]
        registration = subprocess.check_output(SUP + [shlex.join(command)], text=True)
        save(
            "registration.json",
            {"argv": command, "response": registration, "destination": ARCHIVE_DEST},
        )
    except BaseException:
        call(["pod", "stop", pid])
        raise
    print(
        json.dumps(
            {
                "pod": pid,
                "cost_per_hour": pod["costPerHr"],
                "registered": True,
                "destination": ARCHIVE_DEST,
            }
        )
    )


if __name__ == "__main__":
    main()
