"""Audit an evaluation against its replay and export a small numeric handoff."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "validation")]
from panel import (  # noqa: E402
    CHECKPOINT,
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
    match_bundle,
    require,
    sha,
    summarize_draws,
    write,
)
from summarize import limits  # noqa: E402


def scores(group: Row) -> Row:
    require(group == match_bundle(group["matrix"]), "Inconsistent score matrix")
    return {
        k: group[k]
        for k in (
            "rank_matched_tm",
            "one_to_one_tm",
            "one_to_one_mean_c1p",
            "rank_equivalent",
        )
    }


def read_report(path: Path, panel: str) -> Row:
    data: Row = json.loads(path.read_bytes())
    cases = PANELS[panel]
    require(
        data.get("panel", "quick") == panel
        and data["release"] == RELEASE
        and data["manifests"] == {name: SUMS[name] for name in cases}
        and data["samples"] == N
        and set(data["targets"]) == set(cases),
        "Unexpected release, cases or sample count",
    )
    for name, case in data["targets"].items():
        require(
            case["tokens"] == TARGETS[name]
            and len(case["ranked_sha256"]) == N
            and set(case["submissions"])
            == {held_group(name, group) for group in GROUPS},
            f"Incomplete record for {name}",
        )
    return data


def compact(
    report: Path, replay: Path, original: Path | None, oracle: Path | None
) -> Row:
    panel = json.loads(report.read_bytes()).get("panel", "quick")
    run = read_report(report, panel)
    again = read_report(replay, panel)
    control = run.get("submitted_control")
    require(
        report.resolve() != replay.resolve() and run["usalign"] == again["usalign"],
        "Expected a separate replay with the same scorer",
    )
    result: Row = dict(
        panel=panel,
        release=RELEASE,
        usalign=run["usalign"],
        samples=N,
        seed=run["seed"],
        control=control,
        report_sha256=sha(report),
        replay_sha256=sha(replay),
        elapsed_s=run["elapsed_s"],
        replay_s=again["elapsed_s"],
        targets={},
    )
    reference: Row | None = None
    if control:
        require(
            control in GROUPS
            and run["seed"] is None
            and not run["process"]
            and run["original_fp32_match"] is None
            and not again["process"]
            and not original
            and not oracle,
            "Archive control must be scored without inference",
        )
    else:
        if original is None or oracle is None:
            raise ValueError("Provide --original and --oracle for native runs")
        reference = read_report(original, panel)
        cache = oracle / "result.json"
        receipt = json.loads(cache.read_bytes())
        process = run["process"]
        guard = receipt["guard"]
        require(
            run["oracle_receipt"] == again["oracle_receipt"] == sha(cache)
            and run["seed"]
            == again["seed"]
            == reference["seed"]
            == receipt["seed"]
            == SEED
            and reference["usalign"] == run["usalign"]
            and not reference.get("submitted_control")
            and not reference["process"]
            and not again["process"]
            and receipt["status"] == "passed"
            and not guard["failure"]
            and not guard["other_compute_pids"]
            and guard["minimum_observed_free_bytes"]
            >= guard["required_free_bytes"]
            >= 1024**3
            and receipt["source_digest"] == SOURCE
            and receipt["checkpoint_sha256"] == CHECKPOINT
            and receipt["dtype"] == "fp32"
            and receipt["samples"] == N
            and not receipt["ordered"]
            and not receipt["cudnn_tf32"]
            and set(receipt["cases"]) == set(PANELS[panel]),
            "Reference provenance or memory checks failed",
        )
        require(
            process["guard"]["min_free_mib"] >= 1024
            and process["guard"]["maps_checked"] > 0
            and (
                process["sampler_confirmations"] == len(PANELS[panel])
                or (
                    process["sampler_confirmations"] == 0
                    and run["original_fp32_match"] is False
                )
            )
            and process["flags"]
            == [
                "--defaults",
                "--f32",
                "--recycles=9",
                "--steps=200",
                f"--samples={N}",
                "--batch=batch.txt",
            ],
            "Expected the guarded release sampling protocol",
        )
        result.update(
            binary_sha256=process["binary_sha256"],
            compressed_weights_sha256=process["compressed_weights_sha256"],
            checkpoint_sha256=CHECKPOINT,
            original_sha256=sha(original),
            oracle_sha256=run["oracle_receipt"],
            native_process_s=process["process_s"],
            native_min_free_mib=process["guard"]["min_free_mib"],
            original_min_free_mib=guard["minimum_observed_free_bytes"] // 2**20,
            allocator_limit_mib=receipt.get("allocator_mib"),
            original_chunk_override=receipt.get("chunk_size"),
            sampler_confirmations=process["sampler_confirmations"],
            original_fp32_match=run["original_fp32_match"],
        )
    for name, case in run["targets"].items():
        repeat = again["targets"][name]
        require(
            case["submissions"] == repeat["submissions"],
            f"Replay changed {name} matrix",
        )
        row: Row = dict(rna_length=TARGETS[name], submissions={})
        if control:
            held = held_group(name, control)
            require(
                case["submissions"][held]["rank_equivalent"],
                f"Failed archive control for {name}",
            )
            row["input_ligand"] = HOLO[name][1] if name in HOLO else None
        else:
            assert reference is not None
            check = case["original"]
            summary = check["summary"]
            require(
                check == repeat["original"]
                and case["ranked_sha256"] == repeat["ranked_sha256"]
                and reference["targets"][name]["ranked_sha256"]
                == [
                    receipt["cases"][name]["files"][f"sample_{i}.cif"] for i in range(N)
                ]
                and summary == summarize_draws(check["rows"])
                and check["checks"] == limits(summary)
                and check["passed"] == all(check["checks"].values())
                and summary["pairs"] == N,
                f"Unverified comparisons for {name}",
            )
            row["against_original"] = dict(passed=check["passed"], **summary)
        for group, values in case["submissions"].items():
            stat = scores(values)
            if reference is not None:
                baseline = scores(reference["targets"][name]["submissions"][group])
                stat["original_one_to_one_tm"] = baseline["one_to_one_tm"]
                stat["original_rank_matched_tm"] = baseline["rank_matched_tm"]
            row["submissions"][group] = stat
        result["targets"][name] = row
    if not control:
        require(
            result["original_fp32_match"]
            == all(t["against_original"]["passed"] for t in result["targets"].values()),
            "Incorrect overall status",
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report",
        type=Path,
        required=True,
        help="Guarded native or submitted control report",
    )
    parser.add_argument(
        "--replay", type=Path, required=True, help="Independent replay report"
    )
    parser.add_argument(
        "--original", type=Path, help="Scoring report from the original predictions"
    )
    parser.add_argument(
        "--oracle", type=Path, help="Original FP32 cache containing result.json"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write(args.out, compact(args.report, args.replay, args.original, args.oracle))


if __name__ == "__main__":
    main()
