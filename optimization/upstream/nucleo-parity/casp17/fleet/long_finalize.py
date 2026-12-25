"""Finish the distinct submitted file ranks from one verified long RNA pool."""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check import KIT, finalize  # noqa: E402
from candidate import Prediction  # noqa: E402
from cases import campaign_case  # noqa: E402
from evaluate import geometry  # noqa: E402
from long_cases import POOLS, LongCampaign, Pick, long_case  # noqa: E402
from metrics import strict_geometry  # noqa: E402
from panel import RELEASE, TARGETS, Row, load_panel, require, sha, write  # noqa: E402
from receipts import (  # noqa: E402
    check_scorer,
    original,
    read,
    replay,
    validate_predictions,
)


def inputs(
    case: LongCampaign, records: Path, folder: Path, mode: str
) -> tuple[dict[int, Prediction], str]:
    """Read every draw before looking up any recorded rank."""
    recipe = campaign_case(case, records)
    job = recipe.native()
    case.check_alignment(job.alignment)
    if mode == "native":
        predictions, _ = replay(case, folder, [job])
        source = folder / "receipt.json"
    else:
        require(mode in ("fp32", "bf16"), "Wrong precision")
        predictions = original(case, folder, mode)
        source = folder / str(case.seed) / "result.json"
    validate_predictions(case, predictions)
    return {p.rank: p for p in predictions}, sha(source)


def selected_files(case: LongCampaign, repo: Path) -> dict[str, tuple[Pick, Path]]:
    case.verify_record(repo / "casp17")
    _, archive = load_panel(repo, (case.target,))
    result: dict[str, tuple[Pick, Path]] = {}
    for pick in POOLS[case.key].picks:
        name = replace(case, group=pick.group, model=pick.model).name
        path = archive[case.target][pick.group][pick.model - 1]
        require(name == path.name and name not in result, "Wrong archive selection")
        result[name] = (pick, path)
    return result


def check_failure(
    case: LongCampaign, folder: Path, pred: Prediction, info: Row
) -> None:
    require(
        info["failure"] == "openmm_coordinate_nan"
        and case.iterations > 0
        and info["iterations"] == case.iterations
        and info["input_sha256"] == sha(pred.path)
        and info["pdb_sha256"] == sha(folder / "raw.pdb")
        and (info["cpu_threads"], info["hydrogen_seed"], info["k"]) == (1, 101, 0)
        and info["final_sha256"] is None
        and not (folder / "final.pdb").exists()
        and not (folder / f"relax{case.iterations}.pdb").exists(),
        "Invalid OpenMM failure receipt",
    )


def finish_rank(
    exe: Path, repo: Path, case: LongCampaign, pred: Prediction, out: Path
) -> Row:
    try:
        return finalize(exe, repo, case, pred, out)
    except subprocess.CalledProcessError as exc:
        if exc.returncode != 3:
            raise
        info = read(out / "receipt.json")
        check_failure(case, out, pred, info)
        return info


def run(a: argparse.Namespace) -> int:
    repo, out = a.repo.resolve(), a.out.resolve()
    scorer = check_scorer(repo)
    sys.path.insert(0, str(repo / "benchmark"))
    from scoring import tools

    usalign = tools.assert_usalign()
    case = long_case(a.target, repo / "casp17")
    selected = selected_files(case, repo)
    mode = "native" if a.replay else a.precision
    predictions, receipt = inputs(case, repo / "casp17", a.replay or a.original, mode)
    length = TARGETS[case.target]
    out.mkdir(parents=True)
    # Two submissions can use the exact same ranked file. Minimize it once.
    finalizations: dict[str, Row] = {}
    scores: dict[str, Row] = {}
    for name, (pick, held) in selected.items():
        folder = out / f"rank-{pick.rank}"
        pred = predictions[pick.rank]
        if str(pick.rank) not in finalizations:
            finalizations[str(pick.rank)] = finish_rank(
                a.relax_python, repo, case, pred, folder
            )
        raw = geometry(pred.path, held, length)
        failure = finalizations[str(pick.rank)].get("failure")
        final = None if failure else geometry(folder / "final.pdb", held, length)
        scores[name] = dict(
            rank=pick.rank,
            draw=pred.draw,
            finish=pick.finish,
            archived_sha256=sha(held),
            raw=raw,
            final=final,
            archive_match=final is not None and strict_geometry(final),
        )
        print(
            case.key, mode, name, "rank", pick.rank, "draw", pred.draw, failure or final
        )
    require("torch" not in sys.modules, "Unexpected torch import")
    write(
        out / "report.json",
        dict(
            pool=case.key,
            release=RELEASE,
            mode=mode,
            source_receipt=receipt,
            scorer_sha256=scorer,
            usalign=usalign,
            finalizations=finalizations,
            selections=scores,
        ),
    )
    return int(any("failure" in r for r in finalizations.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=KIT.parents[2])
    parser.add_argument("--target", choices=tuple(POOLS), required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--original", type=Path)
    group.add_argument("--replay", type=Path, help="Prior native/ with receipt")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--relax-python", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.replay and args.precision != "fp32":
        parser.error("BF16 requires an original release run")
    try:
        sys.exit(run(args))
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as exc:
        print(f"Invalid or incomplete finalization: {exc}", file=sys.stderr)
        sys.exit(2)
