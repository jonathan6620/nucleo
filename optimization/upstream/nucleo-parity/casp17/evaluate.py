#!/usr/bin/env python3
"""Compare five-model bundles with CASP17 and an optional cached release."""

from __future__ import annotations

import argparse
import math
import multiprocessing
import sys
import time
from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIT = HERE.parent
sys.path[:0] = [str(HERE), str(KIT / "validation")]
from candidate import Prediction, read_batch, release_files, run_native  # noqa: E402
from panel import (  # noqa: E402
    CHECKPOINT,
    CONFIDENCE,
    GROUPS,
    HOLO,
    N,
    PANELS,
    RELEASE,
    SEED,
    SOURCE,
    SUMS,
    TARGETS,
    Row,
    held_group,
    load_panel,
    match_bundle,
    require,
    sha,
    summarize_draws,
    write,
)
from score_pairs import check_pair, order, read, verify  # noqa: E402
from summarize import limits  # noqa: E402


def geometry(model: Path, reference: Path, length: int) -> Row:
    pair = check_pair(model, reference)
    require(
        pair["matched"] == pair["model_length"] == pair["reference_length"] == length
        and pair["model_chains"] == pair["reference_chains"] == 1
        and pair["coverage"] == pair["identity"] == 1,
        "Incomplete RNA alignment",
    )
    return {"tm": pair["tm"], "c1p": pair["rmsd_c1p_kabsch"]}


def compare_submissions(
    target: str,
    predictions: list[Prediction],
    arms: dict[str, list[Path]],
    workers: int,
) -> Row:
    out = {}
    # Parsing the longer models is CPU-bound. Keep the quick test lightweight.
    pool: Executor
    if workers > 1 and TARGETS[target] >= 300:
        pool = ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("spawn")
        )
    else:
        pool = ThreadPoolExecutor(workers)
    with pool:
        # benchmark.scoring.prep reads extensionless CASP TS files directly.
        for arm, refs in arms.items():
            futures = [
                [pool.submit(geometry, p.path, ref, TARGETS[target]) for ref in refs]
                for p in predictions
            ]
            matrix = [[value.result() for value in row] for row in futures]
            out[arm] = match_bundle(matrix)
    return out


def oracle_draws(folder: Path, targets: tuple[str, ...]) -> dict[str, list[Prediction]]:
    run = read(folder / "result.json")
    require(
        run["status"] == "passed"
        and run["runner"]
        == "e4596f5379535c3ad12e7e700cfafbe3442b11baafab5b8bc64cc00c295894c8"
        and not run["guard"]["failure"]
        and not run["guard"]["other_compute_pids"]
        and run["guard"]["minimum_observed_free_bytes"]
        >= run["guard"]["required_free_bytes"]
        >= 1024**3
        and run["source_digest"] == SOURCE
        and run["checkpoint_sha256"] == CHECKPOINT
        and run["seed"] == SEED
        and run["samples"] == N
        and run["dtype"] == "fp32"
        and not run["ordered"]
        and not run["cudnn_tf32"]
        and set(run["cases"]) == set(targets),
        "Expected the complete v1.0.4 FP32 reference run",
    )
    outputs = {}
    for target in targets:
        data = run["cases"][target]
        results = release_files(folder / "output", target)
        for result in results:
            verify(result.path, data["files"][f"sample_{result.rank}.cif"])
            summary = f"summary_confidence_sample_{result.rank}.json"
            verify(
                result.path.with_name(f"{target}_seed_{SEED}_{summary}"),
                data["files"][summary],
            )
        trace = folder / "trace" / target / "coords.bin"
        verify(trace, data["coordinates"])
        ranks = order(trace, [p.path for p in results])
        outputs[target] = [results[rank] for rank in ranks]
    return outputs


def compare_original(
    target: str,
    candidates: list[Prediction],
    original: list[Prediction],
    samples: int = N,
    *,
    length: int | None = None,
) -> Row:
    require(len(candidates) == len(original) == samples, "Wrong sample count")
    rows = []
    for draw, ref in enumerate(original):
        (pred,) = (p for p in candidates if p.draw == draw)
        pair = geometry(
            pred.path, ref.path, TARGETS[target] if length is None else length
        )
        delta = {
            k: abs(float(pred.confidence[k]) - float(ref.confidence[k]))
            for k in CONFIDENCE
        }
        require(all(map(math.isfinite, delta.values())), "Nonfinite confidence")
        rows.append(
            dict(
                draw=draw,
                rank=pred.rank,
                original_rank=ref.rank,
                **pair,
                abs_delta=delta,
            )
        )
    summary = summarize_draws(rows, samples)
    checks = limits(summary)
    return dict(passed=all(checks.values()), checks=checks, summary=summary, rows=rows)


def options() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--panel",
        choices=tuple(PANELS),
        default="quick",
        help="Public cases to score. The holo panel accepts existing structures only.",
    )
    p.add_argument("--repo", type=Path, default=KIT.parents[2], help="Nucleo checkout")
    p.add_argument("--out", required=True, type=Path, help="New local result directory")
    p.add_argument("--workers", type=int, default=4, help="Concurrent CPU comparisons")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--submitted",
        choices=tuple(GROUPS),
        help="Use archived submissions as a scoring control, without inference",
    )
    mode.add_argument("--binary", type=Path, help="Native cf-af3 with nucleo1 support")
    mode.add_argument(
        "--predictions",
        type=Path,
        help="Nucleo output root with ranked five-model sets",
    )
    mode.add_argument(
        "--replay", type=Path, help="A previous evaluation's native/ directory"
    )
    p.add_argument("--weights", type=Path, help="Converted nucleo1 model directory")
    p.add_argument(
        "--lock", type=Path, help="Use Dell AC, VRAM and exclusive GPU guard"
    )
    p.add_argument("--pause", type=Path, action="append", default=[])
    p.add_argument(
        "--oracle", type=Path, help="Verified release cache for strict FP32 checks"
    )
    p.add_argument(
        "--require-submission",
        choices=tuple(GROUPS),
        help="Also require the submitted geometry in the original rank order",
    )
    args = p.parse_args()
    if args.workers < 1:
        p.error("--workers must be positive")
    if bool(args.binary) != bool(args.weights):
        p.error("Supply --binary and --weights together")
    if args.panel == "holo" and not (args.predictions or args.submitted):
        p.error(
            "The holo panel requires --predictions or --submitted. Native inference supports bare RNA only."
        )
    if (args.predictions or args.submitted) and args.oracle:
        p.error("Original draw IDs require --binary or --replay")
    if args.pause and not args.lock:
        p.error("--pause requires --lock")
    if (args.lock or args.pause) and not args.binary:
        p.error("The GPU guard applies to --binary only")
    return args


def main() -> int:
    start = time.monotonic()
    args = options()
    repo = args.repo.resolve()
    sys.path.insert(0, str(repo / "benchmark"))
    from scoring import tools
    from scoring.score import SHORT_TARGET_N

    targets = PANELS[args.panel]
    jobs, arms = load_panel(repo, targets)
    short = [t for t in targets if TARGETS[t] <= SHORT_TARGET_N]
    usalign = tools.assert_usalign()
    original = oracle_draws(args.oracle, targets) if args.oracle else None
    if args.oracle:
        require(
            read(args.oracle / "result.json")["sources"]
            == {
                t: sha(repo / "casp17" / t / "inputs" / "bare_input.json")
                for t in targets
            },
            "Unexpected release inputs",
        )
    args.out.mkdir(parents=True)
    write(args.out / "inputs.json", jobs)
    process = None
    if args.binary:
        predictions, process = run_native(
            jobs, args.binary, args.weights, args.out / "native", args.lock, args.pause
        )
    elif args.replay:
        predictions = read_batch(args.replay, jobs)
    elif args.submitted:
        predictions = {
            t: [
                Prediction(file, rank, None, {})
                for rank, file in enumerate(arms[t][held_group(t, args.submitted)])
            ]
            for t in targets
        }
        print("Archived scoring control using", args.submitted, "submissions")
    else:
        predictions = {t: release_files(args.predictions, t) for t in targets}
    info: Row = dict(
        release=RELEASE,
        panel=args.panel,
        manifests={t: SUMS[t] for t in targets},
        seed=None if args.submitted else SEED,
        submitted_control=args.submitted,
        scored_component="RNA C1′",
        samples=N,
        reference="CASP17 submitted predictions",
        flags=["SHORT_TARGET"] if short else [],
        usalign=usalign,
        workers=args.workers,
        process=process,
        targets={},
        oracle_receipt=sha(args.oracle / "result.json") if original else None,
    )
    failures = []
    for target in targets:
        length = TARGETS[target]
        bundle = predictions[target]
        result: Row = dict(
            tokens=length,
            input_ligand=HOLO[target][1] if target in HOLO else None,
            flags=["SHORT_TARGET"] if target in short else [],
            ranked_sha256=[sha(p.path) for p in bundle],
        )
        info["targets"][target] = result
        if original:
            result["original"] = comparison = compare_original(
                target, bundle, original[target]
            )
            summary = comparison["summary"]
            print(
                target,
                "original FP32",
                "PASS" if comparison["passed"] else "FAIL",
                f"{summary['matched_ranks']}/{N} ranks, min TM {summary['min_tm']:.5f}, max C1′ RMSD {summary['max_c1p_rmsd']:.6f} Å",
            )
            if not comparison["passed"]:
                failures.append(f"{target} FP32")
        result["submissions"] = scores = compare_submissions(
            target, bundle, arms[target], args.workers
        )
        for arm, v in scores.items():
            print(
                target,
                arm,
                f"top TM {v['top1']['tm']:.5f}, one-to-one TM {v['one_to_one_tm']:.5f}, average C1′ RMSD {v['one_to_one_mean_c1p']:.3f} Å",
            )
        required = args.require_submission
        if required:
            required = held_group(target, required)
            if not scores[required]["rank_equivalent"]:
                failures.append(f"{target} {required}")
    info["required_submission"] = args.require_submission
    info["failed_checks"] = failures
    info["original_fp32_match"] = (
        all(r["original"]["passed"] for r in info["targets"].values())
        if original
        else None
    )
    info["submission_rank_matches"] = {
        t: [
            name
            for name, group in values["submissions"].items()
            if group["rank_equivalent"]
        ]
        for t, values in info["targets"].items()
    }
    info["elapsed_s"] = round(time.monotonic() - start, 4)
    require("torch" not in sys.modules, "Unexpected PyTorch import")
    write(args.out / "report.json", info)
    print("Rank-for-rank geometry matches", info["submission_rank_matches"])
    print("CASP17 references are submitted predictions.")
    if args.panel == "holo":
        print("RNA component only. Ligand positions and contacts are unscored.")
    if short:
        print("SHORT_TARGET warning for", ", ".join(short))
    print(f"Elapsed {info['elapsed_s']:.2f} s. Results in {args.out / 'report.json'}")
    if failures:
        print("Failed checks", ", ".join(failures), file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
