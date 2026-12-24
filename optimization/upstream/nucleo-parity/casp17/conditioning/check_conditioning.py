"""Compare post-CASP predictions and conditioning inputs against Nucleo v1.0.4."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIT = HERE.parents[1]
sys.path[:0] = [
    str(HERE),
    str(HERE.parent),
    str(HERE.parent / "fleet"),
    str(KIT / "validation"),
    str(KIT / "native/af3"),
]
from cases import Case, SEED, panel  # noqa: E402
from candidate import read_prepared, run_jobs  # noqa: E402
from features import assess  # noqa: E402
from panel import CHECKPOINT, RELEASE, N, Row, require, sha, write  # noqa: E402
from prepare_nucleo import CONDITION_RAW  # noqa: E402
from receipts import batch_hashes, check_scorer, read, verify_blob  # noqa: E402
from verify import Batch, change, compare, notation, reference  # noqa: E402

COMPRESSED = "92f9ddc959cf1a3526ca70bb504232924e63121af9f1df55cdc7b5da80b71e3d"


def options() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=KIT.parents[2])
    p.add_argument(
        "--records", type=Path, help="Public casp17 directory if separate from --repo"
    )
    p.add_argument(
        "--reference", type=Path, required=True, help="Original capture root above 101/"
    )
    p.add_argument("--out", type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--binary", type=Path)
    mode.add_argument(
        "--replay", type=Path, help="Existing native/ directory with receipt"
    )
    mode.add_argument(
        "--repeat", type=Path, help="An independent second original capture"
    )
    p.add_argument(
        "--featurise", type=Path, help="Companion featurise binary, required on replay"
    )
    p.add_argument("--weights", type=Path)
    p.add_argument("--lock", type=Path)
    p.add_argument("--pause", type=Path, action="append", default=[])
    p.add_argument(
        "--reverse",
        action="store_true",
        help="Reverse native batch order to detect cross-job state",
    )
    a = p.parse_args()
    if bool(a.weights) != bool(a.binary):
        p.error("Use --binary and --weights together")
    if (a.lock and not a.binary) or (a.pause and not a.lock):
        p.error("Use --pause and --lock for live runs only")
    if a.reverse and not a.binary:
        p.error("--reverse requires a live native run")
    if a.featurise and not a.replay:
        p.error("Use --featurise only for replays")
    if a.replay and not a.featurise:
        p.error("Specify the original --featurise on replay")
    if a.binary:
        a.featurise = a.binary.resolve().parent / "cpp/featurise/featurise"
    return a


def candidate(
    a: argparse.Namespace, cases: dict[str, Case], out: Path
) -> tuple[Batch, Row]:
    identity = {name: case.identity() for name, case in cases.items()}
    if a.repeat:
        checksum = sha(a.repeat / str(SEED) / "result.json")
        require(
            checksum != sha(a.reference / str(SEED) / "result.json"),
            "Expected independent captures",
        )
        _, preds = reference(a.repeat, cases)
        return preds, dict(original_sha256=checksum)
    exe_digest = sha(a.featurise)
    if a.replay:
        root = a.replay
        receipt = read(root / "receipt.json")
        require(
            receipt["files"] == batch_hashes(root)
            and receipt["features_sha256"] == exe_digest
            and receipt["inputs"] == identity
            and receipt["raw_sha256"] == CONDITION_RAW
            and receipt["process"]["sampler_confirmations"]
            == (root / "log")
            .read_text()
            .count(f"nucleo1: release RNA conformers, first seed {SEED}\n")
            and receipt["process"]["log_sha256"] == sha(root / "log"),
            "Changed native replay or featuriser",
        )
        order = receipt["order"]
        require(
            order == list(cases) or order == list(reversed(cases)), "Wrong replay order"
        )
        return read_prepared(root, [cases[key].native() for key in order]), receipt
    blob = a.weights / "nucleo1.bin.zst"
    compressed = sha(blob)
    if compressed != COMPRESSED:
        verify_blob(blob, CONDITION_RAW)
    root = out / "native"
    order = list(reversed(cases)) if a.reverse else list(cases)
    predictions, process = run_jobs(
        [cases[key].native() for key in order],
        a.binary,
        a.weights,
        root,
        a.lock,
        a.pause,
    )
    require(
        process["compressed_weights_sha256"] == compressed,
        "Weights changed during inference",
    )
    receipt = dict(
        inputs=identity,
        raw_sha256=CONDITION_RAW,
        features_sha256=exe_digest,
        order=order,
        process=process,
        files=batch_hashes(root),
    )
    write(root / "receipt.json", receipt)
    return predictions, receipt


def main() -> int:
    start = time.monotonic()
    a = options()
    repo = a.repo.resolve()
    scorer = check_scorer(repo)
    sys.path.insert(0, str(repo / "benchmark"))
    from scoring import tools
    from scoring.score import SHORT_TARGET_N

    usalign = tools.assert_usalign()
    cases = panel((a.records or repo / "casp17").resolve())
    run, original = reference(a.reference, cases)
    out = a.out.resolve()
    out.mkdir(parents=True)
    predictions, receipt = candidate(a, cases, out)
    process = receipt.get("process")
    if process:
        require(
            process["flags"]
            == [
                "--defaults",
                "--f32",
                "--recycles=9",
                "--steps=200",
                f"--samples={N}",
                "--batch=batch.txt",
            ],
            "Native settings changed",
        )
        guard = process["guard"]
        require(
            guard is None
            or (guard["min_free_mib"] >= 1024 and guard["maps_checked"] > 0),
            "Invalid run guard",
        )

    def score(case: Case) -> Row:
        name = case.name
        info = run["cases"][name]
        inputs = None
        if not a.repeat:
            path = a.reference / str(SEED) / "trace" / name / "features.npz"
            inputs = assess(case, a.featurise, path, info["features"])
        paired = compare(case, predictions, original)
        return dict(
            tokens=len(case.seq),
            short_target=len(case.seq) <= SHORT_TARGET_N,
            msa_rows=info["msa_rows"],
            features=inputs,
            paired=paired,
            notation_control=notation(case, paired, predictions, original),
            effect=dict(
                original=change(case, original), candidate=change(case, predictions)
            )
            if case.control
            else None,
            passed=paired["passed"] and (inputs is None or inputs["passed"]),
        )

    with ThreadPoolExecutor(3) as pool:
        targets = dict(zip(cases, pool.map(score, cases.values()), strict=True))
    if process:
        require(sha(a.featurise) == receipt["features_sha256"], "Featuriser changed")
    require("torch" not in sys.modules, "Unexpected PyTorch import")
    failed = [name for name, t in targets.items() if not t["passed"]]
    sampler_ok = not process or process["sampler_confirmations"] == len(cases)
    if not sampler_ok:
        failed.append("release_sampler")
    report = dict(
        release=RELEASE,
        checkpoint_sha256=CHECKPOINT,
        seed=SEED,
        samples=N,
        passes=10,
        steps=200,
        precision="fp32",
        usalign=usalign,
        scorer_sha256=scorer,
        mode="repeat" if a.repeat else "replay" if a.replay else "native",
        reference_sha256=sha(a.reference / str(SEED) / "result.json"),
        reference_source_sha256=run["probe"],
        native={k: v for k, v in receipt.items() if k != "files"},
        targets=targets,
        passed=not failed,
        failed_checks=failed,
        elapsed_s=round(time.monotonic() - start, 3),
    )
    write(out / "report.json", report)
    for name, t in targets.items():
        summary = t["paired"]["summary"]
        print(
            name,
            "PASS" if t["passed"] else "FAIL",
            f"{summary['matched_ranks']}/{N} ranks",
            f"min TM {summary['min_tm']:.5f}",
            f"max C1′ {summary['max_c1p_rmsd']:.6f} Å",
        )
        for control in t["notation_control"]:
            print(
                f"  Draw {control['draw']} decimal-only diagnostic TM {control['decimal_tm']:.5f}"
                f" (official TM {control['official_tm']:.5f} retained)"
            )
    print(
        "SHORT_TARGET applies to all current cases. Compare to original predictions only."
    )
    print("Failed checks", json.dumps(failed))
    print(out / "report.json")
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (
        OSError,
        KeyError,
        ValueError,
        TypeError,
        RuntimeError,
        ImportError,
        subprocess.SubprocessError,
    ) as exc:
        print(f"Incomplete or invalid evaluation: {exc}", file=sys.stderr)
        sys.exit(2)
