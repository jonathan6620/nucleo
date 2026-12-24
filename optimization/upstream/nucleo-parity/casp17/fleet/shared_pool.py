"""Score the other archived choices from existing PDB-2 pools on CPU."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check import finalize, select  # noqa: E402
from campaigns import CORE, REGA, SELECTIONS, Campaign  # noqa: E402
from candidate import Prediction  # noqa: E402
from cases import campaign_case  # noqa: E402
from evaluate import geometry  # noqa: E402
from metrics import strict_geometry  # noqa: E402
from panel import RELEASE, TARGETS, Row, load_panel, require, sha, write  # noqa: E402
from receipts import (  # noqa: E402
    check_scorer,
    original,
    replay,
    validate_predictions,
)


def base_pick(pool: Campaign, records: Path) -> Campaign:
    """The first base submission used the same pool as a server selection."""
    require(pool.key in (CORE.key, REGA.key), "No shared base selection")
    pool.verify_record(records)
    pick = replace(
        pool,
        group="base",
        model=1,
        rank=0,
        table_sha=SELECTIONS[pool.target + "Base"].table_sha,
    )
    pick.verify_record(records)
    return pick


def duplicate(repo: Path) -> Row:
    pool = SELECTIONS[REGA.key]
    pick = base_pick(pool, repo / "casp17")
    _, submissions = load_panel(repo, (pool.target,))

    def records(case: Campaign) -> list[bytes]:
        path = submissions[case.target][case.group][case.model - 1]
        require(path.name == case.name, "Wrong archived model")
        return [
            line for line in path.read_bytes().splitlines() if line.startswith(b"ATOM ")
        ]

    lines = records(pick)
    require(
        pick.rank == pool.rank and len(lines) == pool.atoms and lines == records(pool),
        "R2454 base and server no longer have identical atom records",
    )
    return dict(base=pick.name, server=pool.name, identical_atoms=len(lines))


def run(a: argparse.Namespace) -> None:
    repo, out = a.repo.resolve(), a.out.resolve()
    scorer = check_scorer(repo)
    sys.path.insert(0, str(repo / "benchmark"))
    from scoring import tools

    usalign = tools.assert_usalign()
    pool = SELECTIONS[CORE.key]
    length = TARGETS[pool.target]
    pick = base_pick(pool, repo / "casp17")
    _, submissions = load_panel(repo, (pool.target,))

    def archive(case: Campaign) -> Path:
        path = submissions[case.target][case.group][case.model - 1]
        require(path.name == case.name, "Wrong archive")
        return path

    job = campaign_case(pool, repo / "casp17").native()
    native, process = replay(pool, a.replay, [job])
    roots = dict(original=a.oracle, repeat=a.repeat, bf16=a.production)
    hashes = {k: sha(v / str(pool.seed) / "result.json") for k, v in roots.items()}
    require(len(set(hashes.values())) == 3, "Need three independent captures")
    predictions = dict(native=native)
    for label, root in roots.items():
        predictions[label] = original(pool, root, "bf16" if label == "bf16" else "fp32")
    for samples in predictions.values():
        validate_predictions(pool, samples)

    # Each file rank is fixed by the tables. The BF16 draw is a separate
    # sensitivity check and never replaces that rank in the main comparison.
    out.mkdir(parents=True)
    duplicate_record = duplicate(repo)

    def measure(folder: Path, ref: Path, selected: dict[str, Prediction]) -> Row:
        folder.mkdir()
        result: Row = {}
        for label, sample in selected.items():
            path = folder / label
            # Both choices used this pool's 100-iteration protocol.
            finalize(a.relax_python, repo, pool, sample, path)
            result[label] = dict(
                rank=sample.rank,
                draw=sample.draw,
                raw=geometry(sample.path, ref, length),
                final=geometry(path / "final.pdb", ref, length),
            )
        result["paired_final"] = geometry(
            folder / "native/final.pdb", folder / "original/final.pdb", length
        )
        return result

    def fixed(case: Campaign) -> Row | None:
        draw = select(case, predictions["bf16"]).draw
        pair = {}
        for label in ("original", "native"):
            (value,) = (p for p in predictions[label] if p.draw == draw)
            pair[label] = value
        if all(p.rank == case.rank for p in pair.values()):
            return None
        return measure(out / f"fixed-{case.group}", archive(case), pair)

    selected = {k: select(pick, p) for k, p in predictions.items()}
    held = archive(pick)
    result = measure(out / "base", held, selected)
    result["native_to_repeat"] = geometry(
        out / "base/native/final.pdb", out / "base/repeat/final.pdb", length
    )
    result["repeat_to_original"] = geometry(
        out / "base/repeat/final.pdb", out / "base/original/final.pdb", length
    )
    matches = {k: strict_geometry(result[k]["final"]) for k in selected}
    write(
        out / "shared-pools.json",
        dict(
            release=RELEASE,
            scorer_sha256=scorer,
            usalign=usalign,
            binary_sha256=process["binary_sha256"],
            captures=hashes,
            duplicate=duplicate_record,
            pool=pool.key,
            submission=pick.name,
            archived_sha256=sha(held),
            file_rank=pick.rank,
            measured=result,
            archive_match=matches,
            fixed_base_draw=fixed(pick),
        ),
    )
    diagnostic = fixed(pool)
    if diagnostic is not None:
        write(out / "fixed-draw.json", diagnostic)
    print(pick.name, "archive matches", matches)
    print(out / "shared-pools.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in (
        "repo",
        "replay",
        "oracle",
        "repeat",
        "production",
        "relax-python",
        "out",
    ):
        parser.add_argument("--" + option, type=Path, required=True)
    run(parser.parse_args())
