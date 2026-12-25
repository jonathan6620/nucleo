"""Replay a recorded CASP17 base or server selection and test same-precision parity."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KIT = HERE.parents[1]
sys.path[:0] = [
    str(HERE),
    str(HERE.parent),
    str(HERE.parent / "conditioning"),
    str(KIT / "validation"),
]
from campaigns import SELECTIONS, Campaign  # noqa: E402
from candidate import Prediction, run_jobs  # noqa: E402
from cases import Case, campaign_case  # noqa: E402
from evaluate import geometry  # noqa: E402
from features import compare, export  # noqa: E402
from long_cases import POOLS, long_case  # noqa: E402
from metrics import direct, fingerprint, relax_inputs, smoke, strict_geometry  # noqa: E402
from panel import RELEASE, TARGETS, Row, load_panel, require, sha, write  # noqa: E402
from receipts import (  # noqa: E402
    check_scorer,
    check_weights,
    original,
    read,
    record,
    replay,
    score_fixture,
    validate_predictions,
)
from verify import notation  # noqa: E402


def compare_inputs(case: Case, native: Path, oracle: Path) -> Row:
    """Check the companion CPU export against the captured production tensors."""
    trace = oracle / str(case.seed) / "trace" / case.name / "features.npz"
    with (
        np.load(trace, allow_pickle=False) as ref,
        np.load(native / "features.npz", allow_pickle=False) as observed,
    ):
        return compare(case, dict(ref), dict(observed))


def finalize(exe: Path, repo: Path, case: Campaign, pred: Prediction, out: Path) -> Row:
    # Retain the virtual-environment path. Resolving a Python symlink skips its environment.
    subprocess.run(
        [
            str(exe.absolute()),
            "-IB",
            str(HERE / "relax.py"),
            str(repo),
            case.key,
            str(pred.path),
            str(out),
        ],
        check=True,
        timeout=900,
    )
    receipt = read(out / "receipt.json")
    require(
        receipt["input_sha256"] == sha(pred.path)
        and receipt["pdb_sha256"] == sha(out / "raw.pdb")
        and receipt["final_sha256"] == sha(out / "final.pdb")
        and receipt["iterations"] == case.iterations
        and receipt["atom_count"] == case.atoms,
        "Wrong finalization result",
    )
    return receipt


def select(case: Campaign, results: list[Prediction]) -> Prediction:
    # The recorded index belongs to the ranked filename, not to the RNG stream.
    (selected,) = (p for p in results if p.rank == case.rank)
    return selected


def options() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=KIT.parents[2])
    p.add_argument("--target", choices=(*SELECTIONS, *POOLS), default="R2454")
    p.add_argument("--out", type=Path, required=True, help="Fresh result directory")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--binary", type=Path, help="Patched cf-af3")
    mode.add_argument(
        "--replay", type=Path, help="Prior native/ directory with receipt"
    )
    mode.add_argument(
        "--original",
        type=Path,
        help="Original reference capture root, before the seed directory",
    )
    p.add_argument(
        "--precision",
        choices=("fp32", "bf16"),
        default="fp32",
        help="Precision of --original",
    )
    p.add_argument("--oracle", type=Path, help="Independent original FP32 capture root")
    p.add_argument("--weights", type=Path)
    p.add_argument(
        "--relax-python", type=Path, help="Python from the locked OpenMM environment"
    )
    p.add_argument(
        "--gate",
        choices=("smoke", "raw", "relaxed", "archive", "capture"),
        default="raw",
        help="raw requires a paired FP32 comparison. relaxed and archive also test the final structure.",
    )
    p.add_argument("--lock", type=Path)
    p.add_argument("--pause", action="append", default=[], type=Path)
    a = p.parse_args()
    if bool(a.binary) != bool(a.weights):
        p.error("Use --binary and --weights together")
    if (a.pause and not a.lock) or (a.lock and not a.binary):
        p.error("Use --lock with live GPU runs only")
    if a.precision == "bf16" and (not a.original or a.oracle):
        p.error("Compare BF16 originals to the archive separately")
    if a.gate in ("raw", "relaxed") and not a.oracle:
        p.error("Direct comparisons require --oracle")
    if a.gate in ("archive", "relaxed") and not a.relax_python:
        p.error("The final geometry gates require --relax-python")
    if a.gate == "capture" and (not a.original or a.oracle):
        p.error("Capture is only for one verified release run")
    if a.original and a.oracle:
        pool = POOLS[a.target] if a.target in POOLS else SELECTIONS[a.target]
        receipt = Path(str(pool.seed)) / "result.json"
        if a.original.resolve() == a.oracle.resolve() or sha(
            a.original / receipt
        ) == sha(a.oracle / receipt):
            p.error("A reference cannot validate itself or a copy")
    if a.gate == "smoke" and (a.oracle or a.original):
        p.error("Smoke is a native score-only check")
    return a


def main() -> int:
    start = time.monotonic()
    a = options()
    repo = a.repo.resolve()
    scorer = check_scorer(repo)
    sys.path.insert(0, str(repo / "benchmark"))
    from scoring import tools
    from scoring.score import SHORT_TARGET_N

    records = repo / "casp17"
    case = long_case(a.target, records) if a.target in POOLS else SELECTIONS[a.target]
    _, submitted = load_panel(repo, (case.target,))
    case.verify_record(records)
    recipe = campaign_case(case, records)
    job = recipe.native()
    case.check_alignment(job.alignment)
    held = submitted[case.target][case.group][case.model - 1]
    require(held.name == case.name, "Wrong archive selection")
    length = TARGETS[case.target]
    out = a.out.resolve()
    usalign = tools.assert_usalign()
    oracle = original(case, a.oracle) if a.oracle else None
    control = score_fixture(case) if a.gate == "smoke" else None
    out.mkdir(parents=True)
    process = None
    if a.binary:
        weights = check_weights(a.weights, case)
        outputs, process = run_jobs(
            [job],
            a.binary,
            a.weights,
            out / "native",
            a.lock,
            a.pause,
            campaign=case,
        )
        preds = outputs[case.target]
        if case.template:
            exe = a.binary.resolve().parent / "cpp/featurise/featurise"
            process["featurise_sha256"] = sha(exe)
            with tempfile.TemporaryDirectory() as tmp:
                fields = export(exe, recipe, Path(tmp))
            np.savez(out / "native/features.npz", allow_pickle=False, **fields)
        record(case, out / "native", process, weights)
    elif a.replay:
        preds, process = replay(case, a.replay, [job])
    else:
        preds = original(case, a.original, a.precision)
    validate_predictions(case, preds)
    selected = select(case, preds)
    scores = fingerprint(case, preds, held)
    info: Row = dict(
        name=case.name,
        group=case.group,
        release=RELEASE,
        checkpoint_sha256=case.checkpoint_sha,
        member=case.member,
        template_sha256=case.template_sha,
        input_sha256=case.input_sha,
        table_sha256=case.table_sha,
        msa_sha256=case.msa_sha,
        seed=case.seed,
        samples=case.samples,
        passes=4,
        steps=200,
        precision=a.precision,
        usalign=usalign,
        short_target=length <= SHORT_TARGET_N,
        scorer_sha256=scorer,
        mode="native" if a.binary else "replay" if a.replay else "original",
        original_receipt=sha(a.original / str(case.seed) / "result.json")
        if a.original
        else None,
        oracle_receipt=sha(a.oracle / str(case.seed) / "result.json")
        if a.oracle
        else None,
        process=process,
        file_rank=selected.rank,
        draw=selected.draw,
        gate=a.gate,
        scores=scores,
        raw_to_archive=geometry(selected.path, held, length),
        raw_parity=None,
        relaxed_parity=None,
        archive_match=None,
        smoke=None,
    )
    checks = {}
    if control is not None:
        info["smoke"] = smoke(case, scores, control)
        checks["smoke"] = info["smoke"]["passed"]
    if oracle:
        if case.template and not a.original:
            info["features"] = compare_inputs(
                recipe, a.replay or out / "native", a.oracle
            )
            checks["features"] = info["features"]["passed"]
        info["raw_parity"] = direct(case, preds, oracle)
        checks["raw"] = info["raw_parity"]["passed"]
        info["notation_control"] = notation(
            recipe, info["raw_parity"], {case.target: preds}, {case.target: oracle}
        )
    if a.relax_python:
        with ThreadPoolExecutor(max_workers=2) as pool:
            trial = pool.submit(
                finalize, a.relax_python, repo, case, selected, out / "selected"
            )
            if oracle:
                ref = pool.submit(
                    finalize,
                    a.relax_python,
                    repo,
                    case,
                    select(case, oracle),
                    out / "reference",
                )
                info["reference_finalization"] = ref.result()
            info["finalization"] = trial.result()
        final = out / "selected/final.pdb"
        info["relaxed_to_archive"] = archive = geometry(final, held, length)
        info["archive_match"] = strict_geometry(archive)
        if oracle:
            ref_final = out / "reference/final.pdb"
            info["relax_inputs"] = relax_inputs(
                case, out / "selected/raw.pdb", out / "reference/raw.pdb"
            )
            pair = geometry(final, ref_final, length)
            info["relaxed_parity"] = dict(passed=strict_geometry(pair), **pair)
            info["reference_to_archive"] = geometry(ref_final, held, length)
        if a.gate == "relaxed":
            checks["relaxed"] = info["relaxed_parity"]["passed"]
        if a.gate == "archive":
            checks["archive"] = info["archive_match"]
    if a.gate == "capture":
        write(out / "scores.json", scores)
    require(checks or a.gate == "capture", "No evaluation requested")
    require(
        "torch" not in sys.modules, "Unexpected torch import in the native evaluator"
    )
    failed = [k for k, v in checks.items() if not v]
    info.update(
        failed_checks=failed,
        elapsed_s=round(time.monotonic() - start, 3),
        passed=not failed if checks else None,
    )
    write(out / "report.json", info)
    print(
        case.name,
        "file rank",
        selected.rank,
        "draw",
        selected.draw,
        "gate",
        a.gate,
        "FAILED" if failed else "PASS" if checks else "CAPTURED",
    )
    if info["short_target"]:
        print(
            "SHORT_TARGET",
            length,
            "nt. Archive scores measure agreement with a submitted prediction.",
        )
    if "features" in info:
        print("Template features", json.dumps(info["features"]))
    if info["raw_parity"]:
        print("Paired raw FP32", json.dumps(info["raw_parity"]["summary"]))
        if not info["raw_parity"]["passed"]:
            print(
                "Failed raw checks",
                [k for k, passed in info["raw_parity"]["checks"].items() if not passed],
            )
    if info["smoke"]:
        print("Score-only smoke", json.dumps(info["smoke"]))
    print("Raw to submission", info["raw_to_archive"])
    if a.relax_python:
        print(
            "Relaxed to submission",
            info["relaxed_to_archive"],
            "match",
            info["archive_match"],
        )
        if oracle:
            print("Relaxed to original FP32", info["relaxed_parity"])
    print(out / "report.json")
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        ImportError,
        subprocess.SubprocessError,
    ) as exc:
        print(f"Invalid or incomplete evaluation: {exc}", file=sys.stderr)
        sys.exit(2)
