"""Pair native draws with the original runner's own draw-to-rank mapping.

Run inside a bench.py study. Uses the Nucleo benchmark's US-align TM and
C1-prime correspondence. No training utilities or Torch are needed to score.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import gemmi
import numpy as np


def require(ok: object, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def verify(path: Path, digest: str) -> None:
    require(sha(path) == digest, f"Digest mismatch for {path}")


def coordinates(cif: Path) -> np.ndarray[Any, Any]:
    return np.asarray(
        [
            a.pos.tolist()
            for chain in gemmi.read_structure(str(cif))[0]
            for residue in chain
            for a in residue
        ],
        dtype="<f4",
    )


def order(coords: Path, files: list[Path]) -> list[int]:
    """Use original CIFs alone. No candidate score or geometry can affect pairing."""
    points = np.fromfile(coords, dtype="<f4").reshape(len(files), -1, 3)
    lookup = {row.tobytes(): idx for idx, row in enumerate(points)}
    require(len(lookup) == len(files), "Ambiguous original draws")
    ranks = [-1] * len(files)
    for rank, path in enumerate(files):
        draw = lookup.get(coordinates(path).tobytes())
        require(
            draw is not None and ranks[draw] == -1,
            f"Cannot map rank to original draw for {path}",
        )
        if draw is not None:
            ranks[draw] = rank
    return ranks


def check_pair(model: Path, reference: Path) -> dict[str, Any]:
    from scoring import align, prep, score

    rec = score.score_pair(model, reference, tm_only=True)
    require(
        rec.tm.is_ok and float(rec.tm_seqid) == 1.0,
        f"Failed scoring or identity on {model}",
    )
    m = prep.load(model, is_reference=False)
    r = prep.load(reference, is_reference=True)
    correspondence = align.correspond(m, r)
    p, q = score._paired_coords(correspondence, r, "C1'")
    require(len(p) >= 4 and len(p) == rec.n_matched, "Unexpected C1' correspondence")
    return dict(
        chain_map=correspondence.chain_map(),
        model_length=rec.n_model_res,
        model_chains=rec.n_model_chains,
        reference_chains=rec.n_ref_chains,
        tm=float(rec.tm),
        rmsd_c1p_kabsch=round(score._kabsch_rmsd(p, q), 6),
        matched=rec.n_matched,
        reference_length=rec.n_ref_res,
        coverage=rec.coverage,
        identity=rec.identity,
        flags=rec.flags,
    )


def get_ranking(
    dest: Path, prefix: str, arm: dict[str, Any], seed: int, n: int
) -> dict[int, float]:
    if n == 1:
        return {}
    key = f"{prefix}/fold_ranking_scores.csv"
    verify(dest / key, arm["outputs"][key])
    with (dest / key).open() as f:
        records = list(csv.DictReader(f))
    require(
        len(records) == n and all(int(r["seed"]) == seed for r in records),
        "Incorrect actual seed or count in ranking",
    )
    ranking = {int(r["sample"]): float(r["ranking_score"]) for r in records}
    require(set(ranking) == set(range(n)), "Incorrect sample labels")
    return ranking


def compare(
    dest: Path, src: Path, ordered: bool, require_stream: bool
) -> dict[str, Any]:
    root = Path.cwd()
    arm = read(dest / "receipt.json")
    report = read(src / "result.json")
    require(report["status"] == "passed" and "error" not in arm, "Incomplete run")
    require(
        report.get("ordered", ordered) == ordered, "Incorrect reduction policy label"
    )
    require(
        report["checkpoint_sha256"]
        == "88a1d8ff7ba7e40632434067745e6cd0446fb154c6deaeb09895a99870d57d51",
        "Unexpected reference checkpoint",
    )
    require(
        report["runner"]
        == "e4596f5379535c3ad12e7e700cfafbe3442b11baafab5b8bc64cc00c295894c8",
        "Unexpected reference runner",
    )

    require(
        arm["guard"]["maps_checked"] and arm["guard"]["min_free_mib"] >= 1024,
        "Native process guard",
    )
    gate = report["guard"]
    require(
        not gate["failure"]
        and not gate["other_compute_pids"]
        and gate["minimum_observed_free_bytes"] >= gate["required_free_bytes"],
        "Reference guard",
    )
    verify(Path(arm["command"][0]), arm["binary"])
    seed, n = report["seed"], report["samples"]
    args = arm["command"]
    require(
        all(
            x in args
            for x in (
                "--model=nucleo1",
                "--recycles=9",
                "--steps=200",
                "--defaults",
                f"--samples={n}",
                f"--seed={seed}",
            )
        ),
        "Sampling options",
    )
    log = (dest / "log").read_text()
    labels = list(
        map(
            int,
            re.findall(
                r"^nucleo1: release RNA conformers, first seed (\d+)$", log, re.M
            ),
        )
    )
    if require_stream:
        require(labels == [seed] * len(arm["jobs"]), "Wrong sampler seed or fallback")
    else:
        require(
            n > 1 and f"--seeds={seed}" in args,
            "Legacy builds need explicit --seeds and per-draw labels",
        )
    targets = [name for name, _ in arm["jobs"]]
    require(
        len(set(targets)) == len(targets) and set(targets) == set(report["cases"]),
        "Job list",
    )
    rows = []
    for j, (name, inputhash) in enumerate(arm["jobs"]):
        verify(root / "inputs" / f"{name}.json", inputhash)
        (ref,) = (root / "refs").glob(f"{name}.*")
        prefix = f"{j:02}-{name}"
        ranking = get_ranking(dest, prefix, arm, seed, n)
        release = report["cases"][name]
        base = src / "output" / name / f"seed_{seed}" / "predictions"
        stem = f"{name}_seed_{seed}_"
        cifs = [base / f"{stem}sample_{i}.cif" for i in range(n)]
        for i, cif in enumerate(cifs):
            verify(cif, release["files"][f"sample_{i}.cif"])
        raw = src / "trace" / name / "coords.bin"
        if "coordinates" in release:
            verify(raw, release["coordinates"])
        ranks = order(raw, cifs)
        cuda_rank = sorted(range(n), key=lambda i: -ranking.get(i, 0))
        for i, rank in enumerate(ranks):
            key = f"{prefix}/fold" + (f"_sample{i}" if n > 1 else "")
            candidate = dest / (key + ".pdb")
            verify(candidate, arm["outputs"][key + ".pdb"])
            if i == cuda_rank[0]:
                verify(dest / prefix / "fold.pdb", arm["outputs"][key + ".pdb"])
            py = cifs[rank]
            match = check_pair(candidate, py)
            input_chains = read(root / "inputs" / f"{name}.json")["sequences"]
            if len(input_chains) > 1:
                require(
                    match["chain_map"]
                    == [(c["rna"]["id"], c["rna"]["id"]) for c in input_chains],
                    "Mismatched chain assignment",
                )
            require(
                match["coverage"] == 1
                and match["identity"] == 1
                and match["matched"] == match["reference_length"],
                "Partial draw comparison",
            )
            conf = f"summary_confidence_sample_{rank}.json"
            verify(base / (stem + conf), release["files"][conf])
            native_key = key + "_summary_confidences.json"
            verify(dest / native_key, arm["outputs"][native_key])
            original = read(base / (stem + conf))
            native = read(dest / native_key)
            if require_stream and n > 1:
                require(
                    native["ranking_score"] == ranking[i],
                    "Rounded or inconsistent ranking",
                )
            values = {
                k: [original[k], native["mean_plddt" if k == "plddt" else k]]
                for k in ("ptm", "ptm_rna", "iptm", "plddt", "has_clash")
            }
            values["ranking_score"] = [
                original["ranking_score"],
                ranking.get(i, native["ranking_score"]),
            ]
            require(
                all(math.isfinite(v) for pair in values.values() for v in pair),
                "Non-finite confidence",
            )
            rows.append(
                dict(
                    target=name,
                    seed=seed,
                    draw=i,
                    rank=rank,
                    candidate_rank=cuda_rank.index(i),
                    against_impl=match,
                    torch=check_pair(py, ref),
                    cuda=check_pair(candidate, ref),
                    confidence=values,
                    digests=dict(
                        original=release["files"][f"sample_{rank}.cif"],
                        candidate=arm["outputs"][key + ".pdb"],
                        reference=sha(ref),
                    ),
                )
            )
        group = rows[-n:]
        print(
            name,
            seed,
            "minimum TM",
            min(r["against_impl"]["tm"] for r in group),
            "maximum RMSD",
            max(r["against_impl"]["rmsd_c1p_kabsch"] for r in group),
            "matching ranks",
            sum(r["candidate_rank"] == r["rank"] for r in group),
            "/",
            n,
            flush=True,
        )
    settings = [
        v
        for v in args
        if v.startswith("--")
        and not v.startswith(("--batch=", "--out=", "--weights=", "--job="))
    ]
    return dict(
        original_probe=report["probe"],
        runner=report["runner"],
        checkpoint=report["checkpoint_sha256"],
        original_dtype=report.get("dtype"),
        ordered=ordered,
        cudnn_tf32=report.get("cudnn_tf32"),
        torch_version=report["torch"],
        sources=report["sources"],
        native_binary=arm["binary"],
        jobs=arm["jobs"],
        settings=settings,
        verified_streams=labels,
        guard=arm["guard"],
        wall_s=arm["wall_s"],
        samples=n,
        rows=rows,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("original", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--benchmark", type=Path, default=Path("quality/benchmark"))
    parser.add_argument("--stock-reductions", action="store_true")
    parser.add_argument(
        "--legacy",
        action="store_true",
        help="Validate pre-fix executable with --seeds and ranking CSV checks",
    )
    args = parser.parse_args()
    sys.path[:0] = [str(args.benchmark.resolve()), str(Path("quality/lib").resolve())]
    report = compare(
        args.native, args.original, not args.stock_reductions, not args.legacy
    )
    with args.output.open("x") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
