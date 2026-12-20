"""Lock the C15 replays and C31 operands before composing 48 real blocks."""

import hashlib
import json
from pathlib import Path
from typing import Any

PARENTS = {
    "c15": "604fb36e0435805f17e23f39bd1b475d280109ec1dfb8fdb982399e75325beed",
    "c31": "1dddd2fbdd7d95f571710fdfc5a9641319ce5804a7fe3a138901d8b1f2bea94a",
}


def controller(source: str) -> str:
    return source.replace(
        '(ROOT / "PAUSED").exists()',
        'any((d / "PAUSED").exists() for d in (ROOT, ROOT.parents[1]))',
    )


def prepare(folder: Path) -> dict[str, Any]:
    files: dict[str, str] = {}
    for cycle, expected in PARENTS.items():
        path = folder.parent / cycle / "manifest.json"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
        for name, digest in json.loads(path.read_text())["files"].items():
            key = name if name.startswith("../") else f"../{cycle}/{name}"
            assert files.setdefault(key, digest) == digest
    for source in folder.glob("*.py"):
        files[source.name] = hashlib.sha256(source.read_bytes()).hexdigest()
    assert "../c16/compare_triangle.py" in files
    cells = []
    for n, cycle in [(128, "c30"), (256, "c31")]:
        library = f"../{cycle}/build_receipts/attempt01/stack_stage.so"
        assert library in files
        for variant in ("copy", "view"):
            cells.append(
                dict(
                    id=f"n{n}_{variant}",
                    script="compare_stack.py",
                    arguments=[
                        "--library",
                        library,
                        "--weights",
                        "../c02/prepared/weights48",
                        "--states",
                        "../c02/prepared/stack_states.pt",
                        "--capture",
                        "../c01/prepared/capture.pt",
                        "--tokens",
                        str(n),
                        "--variant",
                        variant,
                    ],
                    requires=[f"n{n}_copy"] if variant == "view" else [],
                )
            )
    return dict(
        files=files,
        cells=cells,
        output="export_attempt01",
        max_seconds=2800,
        cell_timeout_seconds=650,
        minimum_headroom_bytes=1 << 30,
    )
