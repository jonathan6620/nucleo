"""Prepare cropped real activations and repeated-block execution fixtures on CPU."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from export_stack import export_stack

ROOT = Path(__file__).resolve().parent
CAPTURE_SHA = "f22f07e7b879679f2bf7d4ff8661854fbca139ea91231dcb34f61cde2f5d8b47"


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    source = ROOT / "capture.full.pt"
    assert sha(source) == CAPTURE_SHA, "Original capture hash differs"
    output = ROOT / "prepared"
    output.mkdir(exist_ok=False)
    capture = torch.load(source, map_location="cpu", weights_only=True)
    crop = {
        "s": capture["s"][:256].contiguous().clone(),
        "z": capture["z"][:256, :256].contiguous().clone(),
        "state_dict": capture["state_dict"],
    }
    torch.save(crop, output / "capture.pt")
    export_stack(
        [capture["state_dict"], capture["state_dict"]],
        output / "weights",
        prefixes=["block0", "block1"],
        source_labels=["first_block_repeated_0", "first_block_repeated_1"],
        execution_test=True,
    )
    receipt = {
        "source_sha256": CAPTURE_SHA,
        "source_shapes": {k: list(capture[k].shape) for k in ("s", "z")},
        "crop_tokens": 256,
        "scope": "Same first trained block repeated; not a heterogeneous trained stack",
        "files": {str(p.relative_to(output)): sha(p) for p in output.rglob("*") if p.is_file()},
    }
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
