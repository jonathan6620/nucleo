"""Checksum-verified staging of inputs and runtime harness onto the Runpod worker."""

from __future__ import annotations

import hashlib
import json
import shlex
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REMOTE_WS = "/workspace/nucleo-native-stages"


def main() -> None:
    d = json.loads((ROOT / "deployment.json").read_text())
    ss = d["ssh"]
    ssh = [
        "ssh",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "ConnectTimeout=20",
        "-p",
        str(ss["port"]),
        "root@" + ss["ip"],
    ]
    subprocess.run(ssh + [f"mkdir -p {REMOTE_WS}"], check=True)
    items = [
        "inputs",
        "references",
        "pipeline.py",
        "launch.py",
        "capture.py",
        "stages.py",
        "export_block.py",
        "native_stage.cu",
        "profiled_predict.py",
        "runtime_requirements.txt",
        "bootstrap.sh",
        "manifest.json",
        "upstream.json",
    ]
    stage_files = [
        p
        for name in items
        for p in ((ROOT / name).rglob("*") if (ROOT / name).is_dir() else [ROOT / name])
        if p.is_file()
    ]
    stage_hashes = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in stage_files
    }
    (ROOT / "staging_manifest.json").write_text(json.dumps(stage_hashes, indent=2) + "\n")
    items.append("staging_manifest.json")
    subprocess.run(
        [
            "rsync",
            "-rtz",
            "--checksum",
            "--partial",
            "--partial-dir=.rsync-partial",
            "-e",
            shlex.join(ssh[:-1]),
            *[str(ROOT / x) for x in items],
            f"{ssh[-1]}:{REMOTE_WS}/",
        ],
        check=True,
    )
    cmd = f"""cd {REMOTE_WS} && python3 - <<'CHECK'
import json, hashlib, shutil
from pathlib import Path
m = json.load(open('manifest.json'))
for f, h in json.load(open('staging_manifest.json')).items():
    assert hashlib.sha256(Path(f).read_bytes()).hexdigest() == h, f
for f, h in m['inputs'].items():
    assert hashlib.sha256(Path(f).read_bytes()).hexdigest() == h, f
Path('STAGED').write_text('input hashes verified\\n')
Path('export/operations').mkdir(parents=True, exist_ok=True)
print('Staged and verified', len(m['inputs']), 'inputs; block equivalence/resident timing')
CHECK
python3 launch.py launch
"""
    subprocess.run(ssh + [cmd], check=True)


if __name__ == "__main__":
    main()
