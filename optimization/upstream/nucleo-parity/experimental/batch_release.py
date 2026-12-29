"""Optional Nucleo v1.0.4 control. Load each original model once for all requested RNAs."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fleet
import panel
import paper_fleet

SPEC_SHA = "d843913b792364d4d1b0032af5fc5b0cebffd184814a55c4c6dda63d961cd2da"


def variant(fp: Any, ckpt: Any, data: Path, n: str) -> dict[str, Any]:
    """Use the release input builder with the same pinned files used by native."""
    if n in paper_fleet.CASES:
        return paper_fleet.variant(fp, ckpt, data, n)
    files = fleet.sources(n)
    raw = {k: panel.checked(data, entry) for k, entry in files.items()}
    job = json.loads(raw["input.json"])
    if fp.extract_target_name(job).upper() != n:
        raise ValueError(f"unexpected input for {n}")
    (row,) = fp.build_variant_json(
        job,
        ckpt,
        {"A": data / files["msa"]["path"]},
        {
            chain: data / files[f"{chain}.templates.csv"]["path"]
            for chain in "AB"[: fleet.chains(n)]
        },
    )
    return dict(row)


def prepare(
    nucleo: Path, data: Path, out: Path, targets: list[str]
) -> dict[str, list[str]]:
    sys.path.insert(0, str(nucleo))
    fp = importlib.import_module("fleet_predict")
    yaml = importlib.import_module("yaml")
    if fp.REPO != nucleo:
        raise ValueError("unexpected fleet_predict location")
    spec = nucleo / "fleet_specs/nucleo_casp_fleet.yaml"
    if hashlib.sha256(spec.read_bytes()).hexdigest() != SPEC_SHA:
        raise ValueError("unexpected CASP fleet spec")
    members = [
        fp.Checkpoint.from_dict(c, str(spec))
        for c in yaml.safe_load(spec.read_bytes())["checkpoints"]
    ]
    if tuple(c.id for c in members) != fleet.MEMBERS:
        raise ValueError("unexpected fleet order")
    manifest = (nucleo / "release_data/checkpoints/SHA256SUMS").read_text().splitlines()
    expected = {
        path: h
        for h, path in (
            r.split() for r in manifest if r.strip() and not r.startswith("#")
        )
    }
    out.mkdir(parents=True)
    commands = {}
    for ckpt in members:
        m = ckpt.id
        ckpt.ckpt_dir = (nucleo / ckpt.ckpt_dir).resolve()
        with (ckpt.ckpt_dir / f"{m}.pt").open("rb") as stream:
            if (
                hashlib.file_digest(stream, "sha256").hexdigest()
                != expected[f"casp_fleet/{m}.pt"]
            ):
                raise ValueError(f"unexpected checkpoint for {m}")
        ckpt.validate()
        group = out / "grouped" / m
        group.mkdir(parents=True)
        rows = [variant(fp, ckpt, data, n) for n in targets]
        with (group / "input.json").open("x") as stream:
            json.dump(rows, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
        cmd = fp.predict_rna_cmd(
            Path("input.json"),
            ckpt,
            Path("."),
            ",".join(map(str, fleet.SEEDS)),
            5,
            False,
            postprocess_family="v1",
            openmm_iter=100,
        )
        commands[m] = [cmd[0], "-BP", *cmd[1:]]
        for n in targets:
            (out / n).mkdir(exist_ok=True)
            (out / n / m).symlink_to(Path("../grouped") / m, target_is_directory=True)
    with (out / "commands.json").open("x") as stream:
        json.dump(commands, stream, indent=2)
        stream.write("\n")
    return commands


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--nucleo", type=Path, required=True)
    cli.add_argument("--features", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--prepare-only", action="store_true")
    cli.add_argument(
        "--keep-cache",
        action="store_true",
        help="Keep cached GPU allocations between blocks as in ordinary prediction. "
        "The fleet evaluation protocol clears them.",
    )
    cli.add_argument("targets", nargs="*", metavar="ID")
    args = fleet.parse_options(cli)
    targets = args.targets or list(panel.PANEL)
    if (
        len(targets) != len(set(targets))
        or set(targets) - fleet.with_reference() - fleet.CASP17.keys()
    ):
        cli.error("use distinct public panel IDs")
    root = args.nucleo.resolve()
    commands = prepare(root, args.features.resolve(), args.out, targets)
    if args.prepare_only:
        return
    env = os.environ.copy()
    env.update(
        PYTHONPATH=str(root),
        NUCLEO_EMPTY_CACHE_BETWEEN_BLOCKS="0" if args.keep_cache else "1",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        WANDB_MODE="disabled",
        PYTHONNOUSERSITE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    with (args.out / "cache_policy.txt").open("x") as stream:
        print(
            "NUCLEO_EMPTY_CACHE_BETWEEN_BLOCKS="
            + env["NUCLEO_EMPTY_CACHE_BETWEEN_BLOCKS"],
            file=stream,
        )
    for m, cmd in commands.items():
        start = time.monotonic()
        subprocess.run(cmd, cwd=args.out / "grouped" / m, env=env, check=True)
        print(f"{m} elapsed {time.monotonic() - start:.4f} s", flush=True)


if __name__ == "__main__":
    main()
