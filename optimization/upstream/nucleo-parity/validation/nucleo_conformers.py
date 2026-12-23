"""Emit Nucleo's fixed nucleotide reference table from the verified 20240608 CCD subset."""

from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path


def render(subset: Path) -> str:
    raw = subset.read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "286210110113e8cbbc10f55e591ebe69a86d91713823320af963774d5b41b77b"
    ):
        raise ValueError("Expected the pinned 20240608 standard-ccd.json")
    records = json.loads(raw)["refs"]
    lines = [
        "// Nucleo 20240608 CCD reference conformers (before augmentation).",
        "// Heavy atoms in CCD order, grouped by AF3 type 22=A, 23=G, 24=C, 25=U.",
        "// Values are the original float32 coordinates. OP3 is present only at the 5' end.",
    ]
    for code in "AGCU":
        ref = records[code]
        lines.append("  { // " + code)
        for name, i in sorted(ref["atom_map"].items(), key=lambda pair: pair[1]):
            if name.startswith("H"):
                continue
            if not ref["mask"]["values"][i] or ref["charge"]["values"][i] != 0:
                raise ValueError(f"Unexpected atom {code}.{name}")
            values = struct.unpack(
                "<3f", struct.pack("<3f", *ref["coord"]["values"][i])
            )
            fields = ", ".join(f"{value:.9e}f" for value in values)
            lines.append('    {"' + name + '", {' + fields + "}},")
        lines.append("  },")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.stdout.write(render(Path(sys.argv[1])))
