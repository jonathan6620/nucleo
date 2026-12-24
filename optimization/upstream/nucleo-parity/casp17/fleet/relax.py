"""Replay the archived server finalization, on CPU in a separate environment."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from campaigns import Campaign, SELECTIONS  # noqa: E402
from panel import TARGETS  # noqa: E402

PINS = {
    "runner/_postprocess_openmm_worker.py": "c35b3f5cd3bd14db79780bad2bd86c4338bd199fc3aa2075a6ed4175bfc176c7",
    "scripts/rebuild_5p_phosphate.py": "b7b77981e3b8c81dcc8b74c649b12c80ad482fbc4808de442768d0237eea9192",
}
FINALIZERS = {
    "R2452": {
        "scripts/restore_bfactors_only.py": "cfa61524b69a76510bf7d4244e92340158ed0af6dcd272b5bb3b734c11fd0261",
        "casp17/R2452/server/scripts/build_casp_submission.py": "11e87ce05d684215f7b70668bb0739921d53fa4c5062abaa909e35f17231454f",
    },
    "R2454": {
        "casp17/R2454/server/scripts/finalize_bundle.py": "94dfa0b538d93b2d1dc16fc61472e4447e495dae3128cd98fea5b69b188d4476"
    },
}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atoms(model: Any, expected: int, length: int) -> dict[tuple[int, str], float]:
    if len(model) != 1 or len(model[0]) != 1 or len(model[0][0]) != length:
        raise ValueError("Expected a single RNA of the correct length")
    chain = model[0][0]
    found = {}
    for i, r in enumerate(chain, 1):
        for a in r:
            key = (i, a.name)
            if r.seqid.num != i or key in found or a.element.name == "H":
                raise ValueError("Unexpected atom or residue")
            if not all(map(math.isfinite, [a.b_iso, *a.pos.tolist()])):
                raise ValueError("Non-finite structure")
            found[key] = float(a.b_iso)
    if len(found) != expected or not all((1, a) in found for a in ("P", "OP1", "OP2")):
        raise ValueError("Missing atoms or 5-prime phosphate")
    return found


def run(repo: Path, case: Campaign, raw: Path, out: Path) -> None:
    if not __debug__:
        raise RuntimeError("The archived finalizers require Python assertions")
    length = TARGETS[case.target]
    pins = PINS | FINALIZERS[case.target]
    for name, expected in pins.items():
        if digest(repo / name) != expected:
            raise ValueError(f"Unexpected finalization source {name}")
    # The archived script refers to a sanitized site path. Give each of its
    # imports the checked release file without editing the archived script.
    os.environ.update(
        OPENMM_CPU_THREADS="1", OPENMM_DEFAULT_PLATFORM="CPU", CUDA_VISIBLE_DEVICES="-1"
    )
    versions = {
        k: importlib.metadata.version(k) for k in ("openmm", "gemmi", "numpy", "scipy")
    }
    if versions["openmm"] != "8.5.1" or versions["gemmi"] != "0.7.5":
        raise ValueError("Use the locked CPU relaxation environment")
    gemmi = importlib.import_module("gemmi")
    sys.path[:0] = [str((repo / name).parent) for name in pins]
    worker = importlib.import_module("_postprocess_openmm_worker")
    importlib.import_module("rebuild_5p_phosphate")
    finalizer = importlib.import_module(
        "finalize_bundle" if case.target == "R2454" else "build_casp_submission"
    )
    for name in pins:
        if name == "scripts/restore_bfactors_only.py":
            continue
        if (
            Path(sys.modules[Path(name).stem].__file__ or "").resolve()
            != (repo / name).resolve()
        ):
            raise ValueError(f"Wrong source for {name}")
    out.mkdir()
    pdb, minimized, final = (
        out / name for name in ("raw.pdb", f"relax{case.iterations}.pdb", "final.pdb")
    )
    model = gemmi.read_structure(str(raw))
    atoms(model, case.atoms + 1, length)
    model.write_pdb(str(pdb))
    before = atoms(gemmi.read_structure(str(pdb)), case.atoms + 1, length)
    # The campaign did not log the hydrogen-placement seed. Hold this
    # source of variation fixed across both implementations.
    random.seed(101)
    heavy = worker.relax(pdb, minimized, k_kjmol_nm2=0.0, max_iter=case.iterations)
    if case.target == "R2454":
        restored, added = finalizer.finalize(pdb, minimized, final)
    else:
        restored_pdb = out / "restored.pdb"
        subprocess.run(
            [
                sys.executable,
                "-IB",
                str(repo / "scripts/restore_bfactors_only.py"),
                "--refined",
                str(minimized),
                "--original",
                str(pdb),
                "--out",
                str(restored_pdb),
            ],
            check=True,
        )
        lines = finalizer.build_model(restored_pdb, pdb, [])
        final.write_text("\n".join(lines + ["TER", "END", ""]))
        restored, added = len(lines) - 3, ["P", "OP1", "OP2"]
        # R2452's script assigns the rebuilt atoms their residue's O5' B factor.
        for key in added:
            before[1, key] = before[1, "O5'"]
    after = atoms(gemmi.read_structure(str(final)), case.atoms, length)
    if heavy != case.atoms - 3 or restored != heavy or added != ["P", "OP1", "OP2"]:
        raise ValueError("Incomplete minimization or finalization")
    if set(before) - set(after) != {(1, "OP3")} or any(
        v != before[k] for k, v in after.items()
    ):
        raise ValueError("Unexpected atom or B-factor change")
    with (out / "receipt.json").open("x") as stream:
        json.dump(
            dict(
                packages=versions,
                atom_count=len(after),
                restored=restored,
                rebuilt=added,
                iterations=case.iterations,
                k=0.0,
                hydrogen_seed=101,
                cpu_threads=1,
                input_sha256=digest(raw),
                pdb_sha256=digest(pdb),
                final_sha256=digest(final),
            ),
            stream,
            indent=2,
        )
        stream.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo", type=Path)
    p.add_argument("target", choices=tuple(SELECTIONS))
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.repo.resolve(), SELECTIONS[a.target], a.raw.resolve(), a.out.resolve())
