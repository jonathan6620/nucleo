"""Append the released I7U record to a fresh native CCD without changing the base cache."""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

BASE = "7240b17369ccfbbcc86e2d02dc8c9db59f46c32e0420f58889c6c121c60bfef0"
SUPPLEMENT = "b2c0c5679d5eed4d7fa7db97cf1814a4c2f4d9d0e021c954a0be6367cf89bb16"


def merge(base: Path, supplement: Path, out: Path) -> None:
    raw = supplement.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SUPPLEMENT:
        raise ValueError("unexpected supplement")
    start = b"data_I7U"
    if raw.count(start) != 1:
        raise ValueError("expected one I7U entry")
    block = raw[raw.index(start) :]
    if b"\ndata_" in block:
        raise ValueError("unexpected record after I7U")
    with base.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != BASE:
            raise ValueError("unexpected base dictionary")
        stream.seek(0)
        with out.open("xb") as dest:
            shutil.copyfileobj(stream, dest)
            dest.write(b"\n" + block)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("supplement", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    merge(args.base, args.supplement, args.out)
