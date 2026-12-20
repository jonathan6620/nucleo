"""Replace only C30's normalization and its grid in both observed and normal execution."""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
C29 = ROOT.parent / "c29"
C30 = ROOT.parent / "c30/build_receipts/attempt01"
PIN = "a1c4f6fab5fcadc000c5ac0fc4b92c91d5449810cb8283a03a3f334574f72e47"


def replace_one(text: str, before: str, after: str) -> str:
    if text.count(before) != 1:
        raise ValueError(f"Expected one site for {before}")
    return text.replace(before, after)


def grid(text: str) -> str:
    text = replace_one(text, "(rows + 7) / 8", "(rows + 31) / 32")
    return replace_one(
        text, "(count + 7) / 8", "rows % 16 == 0 ? (count + 7) / 8 : (count + 63) / 64"
    )


def main() -> int:
    builder = C29 / "fused.py"
    if (
        hashlib.sha256(builder.read_bytes()).hexdigest()
        != "c73ed7a82fbc172977c1781fec06be4ea811540273eb14ee62653c165707b7fa"
    ):
        raise ValueError("C29 builder changed")
    sys.path.insert(0, str(C29))
    base: Any = importlib.import_module("fused")
    base.require(base.sha(C30 / "build.json") == PIN, "C30 build receipt changed")
    baseline = json.loads((C30 / "build.json").read_text())
    base.require(
        base.sha(C30 / base.HEADER) == baseline["header"]
        and base.sha(C30 / base.TAPS) == baseline["taps"],
        "C30 sources changed",
    )
    prepare, verify = base.prepare, base.verify

    def patch(header: str, taps: str) -> tuple[str, str]:
        header = (C30 / base.HEADER).read_text()
        taps = (C30 / base.TAPS).read_text()
        start = header.index("template <int Group>")
        end = header.index("// C21: scalar sequence", start)
        return grid(
            header[:start] + (ROOT / "fused.cuh").read_text() + "\n" + header[end:]
        ), grid(taps)

    def prepare_norm(out: Path, write: bool) -> dict[str, Any]:
        record: dict[str, Any] = prepare(out, write)
        record.update(
            c30=PIN,
            builder=base.sha(Path(__file__)),
            kernel=base.sha(ROOT / "fused.cuh"),
        )
        return record

    def verify_norm(args: Any, report: dict[str, Any]) -> str:
        binary = str(verify(args, report))
        report["candidate"] = ROOT.name
        return binary

    base.patch = patch
    base.prepare = prepare_norm
    base.verify = verify_norm
    return int(base.main())


if __name__ == "__main__":
    raise SystemExit(main())
