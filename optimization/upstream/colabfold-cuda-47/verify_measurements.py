"""Recompute the published paired summaries locally, without structures or a GPU."""

from __future__ import annotations

import json
import statistics
import tempfile
from pathlib import Path
from typing import Any

from paired_report import comparison, sha
from public_jobs import fixtures


def require(valid: bool, reason: str) -> None:
    if not valid:
        raise ValueError(reason)


def load(path: Path) -> Any:
    return json.loads(path.read_bytes())


def verify_rebuilds(rebuilt: dict[str, Any]) -> None:
    require(
        rebuilt["pr_original_stages_differing_files"] == 3, "Missing negative control"
    )
    require(
        rebuilt["changed_between_pr_and_integration"] == [], "Clean builds disagree"
    )
    for mode in ("integrated", "pr"):
        record = rebuilt[mode]
        require(record["minimum_free_mib"] >= 1024, mode)
        require(record["cases"] == rebuilt["integrated"]["cases"], mode)
        require(
            len(record["cases"]) == 18
            and sum(v["files"] for v in record["cases"].values())
            == record["matched_files"]
            == 255,
            "Wrong control count for " + mode,
        )
        require(
            {k: v["exact"] for k, v in record["kernels"].items()}
            == {"split": 1536, "compact": 1090, "conditioning": 1032},
            mode,
        )
    for binary, key in (("baseline", "baseline"), ("grid01", "patched")):
        match = rebuilt["integrated_rebuild"][binary]
        require(
            match["rebuilt_sha256"] == rebuilt["integrated"]["binary_sha256"][key],
            binary,
        )
        require(
            match["different_sections"] == {".strtab": 8}
            and match["raw_different_bytes"] == 8,
            binary,
        )
        require({".text", ".nv_fatbin"} <= match["same_section_sha256"].keys(), binary)
    for kernel in ("split", "compact"):
        for tool in ("memcheck", "synccheck", "racecheck"):
            check = rebuilt["sanitizer"][kernel + "-" + tool]
            require(
                check["binary_sha256"]
                == rebuilt["integrated"]["kernels"][kernel]["binary_sha256"],
                kernel,
            )
            summary = (
                "RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)"
                if tool == "racecheck"
                else "ERROR SUMMARY: 0 errors"
            )
            require(
                check["summary"] == summary
                and check["count"] == {"split": 16, "compact": 4}[kernel],
                tool,
            )
    print("Clean PR and integrated builds agree on 255 files and all kernel checks.")


def verify(root: Path) -> None:
    directory = root / "measurements"
    checks = load(directory / "validation.json")
    rebuilt = load(directory / "rebuild.json")
    verify_rebuilds(rebuilt)
    for filename, digest in checks["patch_sha256"].items():
        require(sha(root / filename) == digest, f"Changed patch {filename}")
    controls = checks["prefix_sweep"]
    binaries = controls["binary_sha256"]
    pr = load(directory / "pr-span01.json")
    require(
        pr["binary_sha256"] == rebuilt["pr"]["binary_sha256"], "Changed PR binaries"
    )
    require(pr["minimum_free_mib"] >= 1024, "Insufficient memory for the PR checks")
    for field in (
        "inventory_sha256",
        "first_length",
        "last_length",
        "samples",
        "passes",
        "steps",
        "seed",
        "pairs",
        "matched_files",
    ):
        require(pr[field] == controls[field], f"PR sweep differs in {field}")
    require(controls["matched_files"] == (193 - 16 + 1) * (3 + 19), "Wrong sweep count")
    require(
        controls["pairs"] == 356 and controls["minimum_free_mib"] >= 1024,
        "Sweep failed",
    )
    with tempfile.TemporaryDirectory() as tmp:
        inputs = Path(tmp) / "inputs"
        fixtures(root.parents[2], inputs, True)
        for samples in (1, 5):
            names = ["9CFN", "9NAM", "9E75"]
            public = load(directory / f"native-checked-x{samples}.json")
            for series, count in (
                ("native-checked", 12),
                ("pr-checked", 6),
                ("short-check", 6),
                ("resident-check", 6),
            ):
                key = f"{series}-x{samples}"
                data = load(directory / (key + ".json"))
                require(data["prefix"] == key and data["samples"] == samples, key)
                resident = series == "resident-check"
                author = series == "pr-checked"
                cases = ["p032", "p064", "p096"] if series == "short-check" else names
                hashes = {n: sha(inputs / (n + ".json")) for n in cases}
                require(hashes == data["inputs_sha256"], "Inputs changed for " + key)
                require(
                    data["matched_files"] == 3 * count * {1: 3, 5: 19}[samples],
                    "File count for " + key,
                )
                require(len(data["pairs"]) == count, "Pair count for " + key)
                if resident:
                    require(data["modes"] == ["separate", "batch"], key)
                    require(data["binary_sha256"] == binaries["grid01"], key)
                    require(
                        data["output_list_sha256"] == public["output_list_sha256"],
                        "Batch vs single outputs",
                    )
                    require(data["minimum_free_mib"] >= 1024, key)
                    order = ["separate", "batch"]
                else:
                    order = ["baseline", "patched" if author else "grid01"]
                    require(data["builds"] == order, key)
                    if author:
                        require(
                            data["output_list_sha256"] == public["output_list_sha256"],
                            "PR batch outputs differ from integrated source",
                        )
                    require(
                        data["binary_sha256"]
                        == (pr["binary_sha256"] if author else binaries)
                        and data["phase_order_ms"]
                        == ["trunk", "diffusion", "confidence", "total"],
                        key,
                    )
                totals: dict[str, list[list[float]]] = {n: [[], []] for n in cases}
                wall: list[list[float]] = [[], []]
                for i, pair in enumerate(data["pairs"]):
                    require(pair["first"] == order[i % 2], "Launch order for " + key)
                    for j, value in enumerate(pair["wall_ms"]):
                        require(value > 0, "Non-positive wall time for " + key)
                        wall[j].append(value)
                    shift = (i // 2) % 3
                    if resident:
                        require(
                            pair["jobs"] == cases[shift:] + cases[:shift],
                            "Input order for " + key,
                        )
                        continue
                    require(min(pair["minimum_free_mib"]) >= 1024, key)
                    require(
                        [f[0] for f in pair["folds"]]
                        == cases[-shift:] + cases[:-shift],
                        "Input order for " + key,
                    )
                    for n, a, b in pair["folds"]:
                        for j, stages in enumerate((a, b)):
                            require(
                                len(stages) == 4 and min(stages) > 0,
                                "Invalid stage timing",
                            )
                            totals[n][j].append(stages[3])
                require(
                    comparison(*wall) == data["aggregate"], "Wall summary for " + key
                )
                if not resident:
                    require(
                        {n: comparison(*v) for n, v in totals.items()} == data["folds"],
                        "Fold summary for " + key,
                    )
                    for index, stage in enumerate(("trunk", "diffusion")):
                        times = [
                            [
                                sum(row[j][index] for row in pair["folds"])
                                for pair in data["pairs"]
                            ]
                            for j in (1, 2)
                        ]
                        saving = statistics.median(
                            x - y for x, y in zip(*times, strict=True)
                        )
                        stats = comparison(*times)
                        print(
                            key,
                            stage,
                            "median paired ms saved",
                            round(saving, 2),
                            stats,
                        )
                print(
                    key,
                    data["aggregate"]["median_paired_reduction_pct"],
                    "%",
                    data["matched_files"],
                    "files",
                )


if __name__ == "__main__":
    verify(Path(__file__).resolve().parent)
