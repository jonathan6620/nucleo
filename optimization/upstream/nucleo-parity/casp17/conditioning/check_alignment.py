"""Compare LF and CRLF Nucleo features using the pinned C++ test fixtures."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "build", type=Path, help="Trusted checkout prepared by assemble.sh"
    )
    folder = (parser.parse_args().build / "cpp/featurise").resolve(strict=True)
    os.environ["LOCALFOLD_TEST_NATIVE"] = str(
        (folder / "featurise").resolve(strict=True)
    )
    sys.path.insert(0, str(folder))
    from nucleo1_test import HAIRPIN, RNA_A3M, Nucleo1Test

    case = Nucleo1Test()
    case.setUp()
    try:
        # This upstream test also verifies the saved search's pairing against JSON.
        case.test_cli_paired_misfit_drop_and_empty_rna_paired()
        saved = (case.root / "saved.a3m").read_bytes()
        chains = [(case.root / f"u{i}.a3m").read_text().splitlines()[1] for i in (1, 2)]
        source = case.root / "alignment.a3m"
        for label, flags, data in (
            ("rna", [f"--sequence={HAIRPIN}", "--kinds=rna"], RNA_A3M.encode()),
            ("paired", ["--sequence=" + ":".join(chains)], saved),
        ):
            inputs = [*flags, f"--a3m={source}"]
            source.write_bytes(data)
            unix = case.export(flags=inputs)
            source.write_bytes(data.replace(b"\n", b"\r\n"))
            windows = case.export(flags=inputs)
            changed = sorted(
                k for k in unix.keys() | windows.keys() if unix.get(k) != windows.get(k)
            )
            if unix["batch.sequences"] <= 2 or changed:
                raise ValueError(
                    f"{label} alignment missing or features changed: {changed}"
                )
            print(label, len(unix), "identical features")
    finally:
        case.doCleanups()


if __name__ == "__main__":
    main()
