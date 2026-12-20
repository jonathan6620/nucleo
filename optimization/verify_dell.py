"""Verify the December 20 Dell run index against the recovered Mac study."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path
from typing import Any


def read(path: Path) -> dict[str, Any]:
    return dict(json.loads(path.read_text()))


def check(path: Path, digest: str, size: int | None = None) -> None:
    if size is not None and path.stat().st_size != size:
        raise ValueError(f"Size mismatch for {path}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {path}")


def verify_fusion(output: Path, cycle: str, run: dict[str, Any]) -> None:
    observed = read(output / "observe_128/result.json")
    panels = [p for case in observed["correctness"] for p in case["panels"]]
    boundaries = [b for p in panels for b in p["boundaries"]]
    if (
        not observed["diagnostic_controls_passed"]
        or len(panels) != 36
        or len(boundaries) != 336
        or not all(b["statistics"]["bitwise_equal"] for b in boundaries)
        or not all(
            p["observation_controls"][arm + "_observation_bitwise_equal"]
            for p in panels
            for arm in ("reference", "candidate")
        )
    ):
        raise ValueError(f"{cycle} observation failure")
    for name, pairs in run["pairs"].items():
        folder = output / name
        data = read(folder / "result.json")
        results = [
            p["candidate_vs_reference"]
            for case in data["correctness"]
            for p in case["panels"]
        ]
        if (
            data["status"] != "completed"
            or not data["trace"]["audit"]["passed"]
            or data["gpu_guard"]["failure"]
            or len(results) != 36
            or not all(r["exact_equal"] and r["passed"] for r in results)
        ):
            raise ValueError(f"{cycle}/{name} equivalence or residency failure")
        trace = read(folder / "trace.json")
        kernels = [
            event["name"]
            for event in trace["traceEvents"]
            if event.get("cat") == "kernel"
        ]
        for op in ("input", "output"):
            count = sum(
                k.startswith("c16_triangle::fused::" + op + "(") for k in kernels
            )
            if op == "input":
                expected = 0 if name.startswith("tiled_") else 2
            else:
                both = cycle == "c31" or (cycle == "c30" and name.startswith("fused_"))
                expected = 2 * ((data["tokens"] ** 2 + 4095) // 4096) if both else 0
            if count != expected:
                raise ValueError(f"{cycle}/{name} unexpected {op} kernel count {count}")
        for block in (0, 47):
            values = {
                (r["pair"], r["arm"]): r["gpu_ms"]
                for r in data["timings"]
                if r["block"] == block and r["stage"] == "pair"
            }
            ratios = [values[i, "reference"] / values[i, "candidate"] for i in range(6)]
            if (
                statistics.median(ratios)
                != pairs[f"block{block}_pair"]["paired_gpu_speedup_median"]
            ):
                raise ValueError(f"{cycle}/{name} inconsistent ratios")


def stack_trace(path: Path, cycle: str, chunks: int) -> None:
    events = read(path)["traceEvents"]
    ranges = {
        x["name"]: x
        for x in events
        if x.get("cat") == "user_annotation" and x["name"].startswith("cycle_measured_")
    }
    for arm in ("reference", "hybrid"):
        span = ranges["cycle_measured_" + arm]
        window = [
            x for x in events if span["ts"] <= x.get("ts", 0) < span["ts"] + span["dur"]
        ]
        kernels = [x["name"] for x in window if x.get("cat") == "kernel"]
        expected = 8 if arm == "reference" else chunks
        # One more SiLU for the unchanged single transition per block.
        if sum("silu_kernel" in k for k in kernels) != 48 * (expected + 1) or sum(
            "::fused::input(" in k for k in kernels
        ) != (96 if arm == "hybrid" else 0):
            raise ValueError(f"Unexpected {cycle} kernel route in {path}")
        # Counts include internal copies as well as explicit output assembly.
        copies = {
            "c33": 3264 if path.parent.name.endswith("_copy") else 3216,
            "c35": {1: 2160, 8: 2832}[chunks],
            "c36": 3120,
        }
        expected_copies = 3648 if arm == "reference" else copies[cycle]
        if sum(x.get("name") == "aten::copy_" for x in window) != expected_copies:
            raise ValueError(f"Unexpected {cycle} copy count in {path}")


def verify_stack(output: Path, cycle: str, run: dict[str, Any]) -> None:
    variants = {
        "c33": ("copy", "view"),
        "c35": ("chunks1", "chunks8"),
        "c36": ("direct",),
    }
    if set(run["panels"]) != {
        f"n{n}_{variant}" for n in (128, 256) for variant in variants[cycle]
    }:
        raise ValueError(f"Incomplete {cycle} stack comparison")
    for name, panel in run["panels"].items():
        data = read(output / name / "result.json")
        if "memory" in run:
            peak = {
                arm: max(
                    t["memory"]["peak_allocated_bytes"]
                    - t["memory"]["allocated_before_bytes"]
                    for t in data["timings"]
                    if t["arm"] == arm
                )
                for arm in ("reference", "hybrid")
            }
            if peak != run["memory"][name]:
                raise ValueError(f"{cycle}/{name} peak allocation changed")
        stack_trace(output / name / "trace.json", cycle, data.get("chunks", 8))
        cases = data["correctness"]
        rows = [row for case in cases for row in case["blocks"]]
        weights = [v for w in data["operand_proof"]["records"] for v in w["records"]]
        if (
            data["status"] != "passed"
            or not data["numerical_gate_passed"]
            or not data["original_replay"]["exact_equal"]
            or not data["whole_stack_gate"]["hybrid"]["exact_equal"]
            or not data["trace"]["audit"]["passed"]
            or data["gpu_guard"]["failure"]
            or data["gpu_guard"]["minimum_observed_free_bytes"] < 1 << 30
            or data["triangle_end"][11:13] != [1344, 96]
            or len(weights) != 768
            or not all(w["exact_equal"] for w in weights)
            or [c["input"] for c in cases] != ["original", "changed", "original_again"]
            or len(rows) != 144
            or panel["exact_blocks"] != len(rows)
            or any(r["exact_equal"] for r in cases[1]["changed_input_control"].values())
            or not all(r["exact_equal"] for r in cases[2]["repeat_control"].values())
            or not all(
                row["candidate_backend"]["native_triangles"] == 2
                and row["candidate_backend"]["passed"]
                and row["backend"]["passed"]
                and row["hybrid_vs_reference"][track]["exact_equal"]
                for row in rows
                for track in ("pair", "single")
            )
        ):
            raise ValueError(f"{cycle}/{name} stack check failed")
        times = {(r["pair"], r["arm"]): r["gpu_ms"] for r in data["timings"]}
        ratios = [times[i, "reference"] / times[i, "hybrid"] for i in range(6)]
        if (
            len(times) != 12
            or panel["summary"] != data["summary"]
            or statistics.median(ratios)
            != panel["summary"]["paired_gpu_speedup_median"]
            or sum(r > 1 for r in ratios) != panel["wins"]
        ):
            raise ValueError(f"{cycle}/{name} timing summary mismatch")


def verify_denoiser(output: Path, run: dict[str, Any]) -> None:
    data = read(output / "n128_denoiser/result.json")
    if (
        data["policy"] != "deterministic_atom_to_token"
        or data["status"] != "numerical_failure"
        or data["equivalent"]
        or data["timings"]
        or data.get("trace")
        or data["device_guard"]["failure"]
        or data["device_guard"]["minimum_observed_free_bytes"] < 1 << 30
        or data["limits"] != {"relative_rms": 1e-4, "scaled_max": 1e-3}
        or len(data["scatter_shapes"]) != 10
        or data["boundaries"]["count"] != 36
        or not data["boundaries"]["observed_vs_plain_bitwise_equal"]
        or [row["panel"] for row in data["panels"]]
        != ["original", "changed_coordinates", "changed_sigma", "original_reset"]
    ):
        raise ValueError(
            "C34 evidence missing or failed comparison incorrectly accepted"
        )
    for key in ("construction_and_operand_proof", "post_warm_operand_proof"):
        if not data[key]["all_bitwise_equal"] or data[key]["canonical_count"] != 737:
            raise ValueError("C34 operand check failed")
    for row in data["panels"]:
        result = row["original_uncached_vs_native"]
        if (
            result != run["panels"][row["panel"]]
            or result != row["original_captured_cache_vs_native"]
            or not row["original_cached_vs_uncached"]["bitwise_equal"]
            or not all(row["controls"].values())
            or result["passed"]
            or result["relative_rms"] <= data["limits"]["relative_rms"]
            or result["scaled_max"] <= data["limits"]["scaled_max"]
        ):
            raise ValueError("C34 numerical failure or original control changed")


def verify_probe(folder: Path, data: dict[str, Any], run: dict[str, Any]) -> None:
    receipt = folder / "build_receipts/attempt01"
    build = read(receipt / "build.json")
    pins = read(folder / "manifest.json")["files"]
    for name, digest in build["staged_files"].items():
        check(receipt / name, digest)
        if pins["build_receipts/attempt01/" + name] != digest:
            raise ValueError("Unexpected instrumented source")
    diag = data["debug"]
    baseline = read(folder.parent / "c34/export_attempt01/n128_denoiser/result.json")
    active = diag["precision"]["True"]
    if (
        data["status"] != "numerical_failure"
        or data["timings"]
        or data["panels"] != baseline["panels"]
        or not diag["c34_replay"]
        or not diag["restored"]
        or diag["timing"]
        or not all(
            len(s["boundaries"]) == 45 and all(s["observation"].values())
            for s in diag["precision"].values()
        )
        or len(diag["substitutions"]) != 9
        or not active["boundaries"]["pair.relative"]["bitwise_equal"]
        or active["boundaries"]["pair.normalized"]["bitwise_equal"]
        or run["panels"]["original"] != active["endpoint"]
        or run["panels"]["matmul_tf32_disabled"] != diag["fp32_panels"]
        or run["panels"]["restoring_tokens"]
        != diag["substitutions"]["token_output"]["endpoint"]
        or [r["passed"] for r in diag["fp32_panels"].values()]
        != [False, True, True, False]
    ):
        raise ValueError("C37 replay or activation controls changed")


def verify_precision(folder: Path, data: dict[str, Any], run: dict[str, Any]) -> None:
    probe = read(folder.parent / "c37/export_attempt01/n128_denoiser/result.json")[
        "debug"
    ]
    original = read(folder.parent / "c34/export_attempt01/n128_denoiser/result.json")
    expected_build = dict(original["native_build"])
    if folder.name == "c40":
        output = folder / "build_receipts/attempt01"
        receipt = output / "build.json"
        pin = read(folder / "manifest.json")["files"][
            "build_receipts/attempt01/build.json"
        ]
        check(receipt, pin)
        build = read(receipt)
        if (
            not build["shared_cache"]
            or build["parent"] != expected_build["receipt_sha256"]
        ):
            raise ValueError("C40 build lineage changed")
        for name, digest in build["staged_files"].items():
            check(output / name, digest)
        expected_build.update(
            receipt_sha256=pin, library_sha256=build["library_sha256"]
        )
    policy = data["precision_test"]
    if (
        not data["equivalent"]
        or data["native_build"] != expected_build
        or policy["effective_matmul_tf32"]
        or policy["effective_cudnn_tf32"]
        or not policy["original_replay"]
        or not policy["restored_replay"]
        or len(policy["comparisons"]) != 4
    ):
        raise ValueError("Precision controls changed")
    for case in data["panels"]:
        name = case["panel"]
        row = policy["comparisons"][name]
        result = case["original_uncached_vs_native"]
        if (
            not case["original_cached_vs_uncached"]["bitwise_equal"]
            or result != case["original_captured_cache_vs_native"]
            or result != run["panels"][name]
            or not result["passed"]
            or result["relative_rms"] > 1e-4
            or result["scaled_max"] > 1e-3
            or row["cudnn_enabled"] != probe["fp32_panels"][name]
            or row["convolutions"] != 24
            or not row["isolated_matches_full"]
            or not row["cached_matches_full"]
            or row["isolated"] != result
            or row["cudnn_delta"]["relative_rms"] <= 0
        ):
            raise ValueError(f"{folder.name}/{name} precision mismatch")
    if folder.name == "c38":
        trace = read(folder / "export_attempt01/n128_denoiser/trace.json")[
            "traceEvents"
        ]
        copies = [e for e in trace if e["name"].startswith("Memcpy HtoD")]
        if (
            data["status"] != "failed"
            or data["trace"]["passed"]
            or data.get("timings")
            or data["error"] != "Resident trace gate failed"
            or len(copies) != 1
            or copies[0]["args"]["bytes"] != 24
        ):
            raise ValueError("C38 must retain the 24-byte transfer failure")
        host = next(
            e
            for e in trace
            if e["name"] == "cudaMemcpyAsync"
            and e["args"]["correlation"] == copies[0]["args"]["correlation"]
        )
        if not any(
            e["name"] == "aten::scatter_add_"
            and e["tid"] == host["tid"]
            and e["ts"] <= host["ts"] < e["ts"] + e["dur"]
            for e in trace
        ):
            raise ValueError("C38 transfer is outside scatter_add_")


def verify_resident(folder: Path, data: dict[str, Any], run: dict[str, Any]) -> None:
    before = read(folder.parent / "c38/export_attempt01/n128_denoiser/result.json")
    cached = folder.name == "c40"
    if cached:
        final = data["native_final"]
        if (
            run["cache"] != data["cache_test"]
            or not all(
                run["cache"][k] is True for k in ("changed", "restored", "c39_match")
            )
            or any(
                final[k] != 3
                for k in ("bind_calls", "warm_calls", "preparation_calls", "generation")
            )
        ):
            raise ValueError("C40 cache reuse or invalidation failed")
    trace = data["trace"]
    if (
        data["status"] != "completed"
        or not trace["passed"]
        or len(trace["ranges"]) != 2
        or any(not r["passed"] or r["forbidden_events"] for r in trace["ranges"])
        or data["panels"] != before["panels"]
        or data["precision_test"] != before["precision_test"]
        or data["flat_checks"] != [True] * 20
        or len(data["scatter_shapes"]) != 30
        or len(data["timings"]) != 6
        or len(data["resource_checks"]) != 26
        or data["summary"] != (run["timing"] if cached else run["panels"]["timing"])
    ):
        raise ValueError(f"{folder.name} failed the scatter, trace or precision replay")
    frozen = data["frozen_resources"]
    for entry in data["resource_checks"]:
        if entry["allocator"] != frozen["allocator"] or any(
            entry["native"][name] != value for name, value in frozen["native"].items()
        ):
            raise ValueError(f"{folder.name} allocator or native state changed")
    times = data["timings"]
    arms = (
        ["original_captured_cache", "native_cached"]
        if cached
        else ["original_uncached", "native_uncached"]
    )
    ratios = [r["gpu_ms"][arms[0]] / r["gpu_ms"][arms[1]] for r in times]
    if (
        any(
            row["order"] != (arms if i % 2 == 0 else arms[::-1])
            for i, row in enumerate(times)
        )
        or min(ratios) <= 1
        or statistics.median(ratios) != data["summary"]["paired_speed_ratio"]
        or any(
            statistics.median(t["gpu_ms"][arm] for t in times)
            != data["summary"]["median_gpu_ms"][arm]
            for arm in arms
        )
    ):
        raise ValueError(f"{folder.name} paired timing summary changed")


def verify_debug(folder: Path, run: dict[str, Any]) -> None:
    data = read(folder / "export_attempt01/n128_denoiser/result.json")
    if (
        data["limits"] != {"relative_rms": 1e-4, "scaled_max": 1e-3}
        or data["device_guard"]["failure"]
        or data["device_guard"]["minimum_observed_free_bytes"] < 1 << 30
        or not data["boundaries"]["observed_vs_plain_bitwise_equal"]
        or data["boundaries"]["count"] != 36
        or [c["panel"] for c in data["panels"]]
        != ["original", "changed_coordinates", "changed_sigma", "original_reset"]
        or not all(all(c["controls"].values()) for c in data["panels"])
    ):
        raise ValueError(
            "Denoiser observation, change, reset or resource checks changed"
        )
    for phase in ("construction_and_operand_proof", "post_warm_operand_proof"):
        if (
            not data[phase]["all_bitwise_equal"]
            or data[phase]["canonical_count"] != 737
        ):
            raise ValueError("Denoiser operand proof failed")
    if folder.name == "c37":
        verify_probe(folder, data, run)
    else:
        verify_precision(folder, data, run)
        if folder.name in {"c39", "c40"}:
            verify_resident(folder, data, run)


def verify_sampler(folder: Path, root: Path, run: dict[str, Any]) -> None:
    data = read(folder / "export_attempt01/n128/result.json")
    guard = data["device_guard"]
    installed = folder.name == "c44"
    config = data["parent_config"]
    rows = data["panels"]
    if (
        data["status"] != "complete_prediction_bitwise_parity_passed"
        or config["model"]["N_cycle"] != 10
        or config["sample_diffusion"]["N_step"] != 200
        or config["sample_diffusion"]["N_sample"] != 1
        or data["scatter_counts"]["[1, 2745, 768]"] != (1200 if installed else 4600)
        or not data["deterministic_atom_aggregation"]
        or guard["failure"] is not None
        or guard["other_compute_pids"]
        or guard["minimum_observed_free_bytes"] < 1 << 30
        or [r["panel"] for r in rows] != ["original", "changed", "reset"]
        or not rows[1]["changed_original_output_differs"]
        or not rows[2]["reset_outputs_equal"]
    ):
        raise ValueError(f"{folder.name} sampler controls changed")
    pins = read(folder.parent / "c42/manifest.json")["files"]
    for relative, name in (
        ("model/dell_cache.py", "dell_cache.py"),
        ("model/nucleo.py", "candidate_model.py"),
        ("model/modules/transformer.py", "candidate_transformer.py"),
    ):
        check(root.parent / "nucleo" / relative, pins[name])
        if installed and data["runtime_files"][relative] != pins[name]:
            raise ValueError("Unexpected installed package")
    gates = (
        "complete_output_bitwise_equal",
        "complete_output_metadata_equal",
        "all_rng_equal",
        "other_input_mutations_equal",
    )
    for row in rows:
        if not all(row[k] is True for k in gates):
            raise ValueError("Full prediction changed")
        for arm in ("original", "dell_cache"):
            item = row["arms"][arm]
            check(
                folder / "export_attempt01/n128" / (row["panel"] + "_" + arm + ".pt"),
                item["sha256"],
                item["bytes"],
            )
            if installed:
                expected = [0, 0] if arm == "original" else [4, 31]
                if not item["c42_match"] or item["cache_entries"] != expected:
                    raise ValueError("Installed cache mismatch")
        if not installed and row["cache"][0]["entries"] != 31:
            raise ValueError("Missing per-prediction cache")
    if installed:
        source = read(folder.parent / "c43/export_attempt01/n128/result.json")
        observations = {
            row["panel"]: {k: a["cache_entries"] for k, a in row["arms"].items()}
            for row in rows
        }
        if (
            data["runtime_files"] != source["runtime_files"]
            or observations != run["panels"]
            or data["runner_identity"] != data["final_runner_identity"]
            or data["runner_identity"]["tree"]
            != "ab691c32f0b8f018f28ee4b2e1283781e499823f3f41e1895bb860ab650be20a"
            or data["runner_identity"]["model"] != pins["candidate_model.py"]
        ):
            raise ValueError("Installed runtime source identity changed")
        return
    times = data["timings"]
    if len(times) != 8 or data["fallback"] != {"equal": True, "entries": 0}:
        raise ValueError("Incomplete timing or fallback test")
    arms = ["original", "dell_cache"]
    cases = [("base", 101), ("changed", 202), ("changed", 101), ("base", 202)]
    for i, t in enumerate(times):
        if (
            not t["equal"]
            or t["cache"][0]["entries"] != 31
            or t["cache"][0]["bytes"] != 82932224
            or t["original"]["peak_bytes"] != t["dell_cache"]["peak_bytes"]
            or (t["template"], t["seed"]) != cases[i % 4]
            or t["order"] != (arms if i % 2 == i // 4 else arms[::-1])
            or not all(t[k]["seconds"] > 0 for k in arms)
            or t["ratio"] != t["original"]["seconds"] / t["dell_cache"]["seconds"]
        ):
            raise ValueError("Unmatched prediction timing")
    latency = data["latency"]
    if (
        latency != run["panels"]["latency"]
        or [t["ratio"] for t in times] != run["panels"]["ratios"]
        or min(t["ratio"] for t in times) <= 1
        or latency["paired_ratio"] != statistics.median(t["ratio"] for t in times)
        or any(
            latency["median_seconds"][k]
            != statistics.median(t[k]["seconds"] for t in times)
            for k in arms
        )
    ):
        raise ValueError("Incorrect latency summary")


def verify(study: Path) -> None:
    root = Path(__file__).resolve().parent
    runs = read(root / "DELL_20261220.json")
    if set(runs) != {f"c{i}" for i in range(21, 45)}:
        raise ValueError("Expected C21 through C44")
    for cycle, run in runs.items():
        folder = study / "cycles" / cycle
        for name, digest in run["pins"].items():
            check(folder / name, digest)
        record = read(folder / "research_results_20261220.json")
        for key in ("status", "conclusion", "verified_files", "panels", "memory"):
            if record.get(key) != run.get(key):
                raise ValueError(f"{cycle} result disagrees with the index for {key}")
        if "shapes" in record:
            pairs = {
                size: {k: v for k, v in shape["summary"].items() if k.endswith("_pair")}
                for size, shape in record["shapes"].items()
            }
            if (
                pairs != run["pairs"]
                or sum(row["exact"] for row in record["shapes"].values())
                != run["exact_endpoints"]
            ):
                raise ValueError(f"{cycle} shape results changed")
        manifest = read(folder / "manifest.json")
        output = folder / manifest["output"]
        if cycle == "c32":
            # C32's dispatcher addressed C15. Exclusive creation stopped it
            # before launch, then recovery returned the old C15 inventory.
            check(
                study / "cycles/c15/export_attempt01/terminal.json",
                run["pins"]["export_attempt01/terminal.json"],
            )
            if (
                run["status"] != "prelaunch_failed"
                or run["verified_files"] != 0
                or read(folder / "run.v1.json")["status"] != "failed"
                or read(output / "started.json")["manifest_sha256"]
                == run["pins"]["manifest.json"]
            ):
                raise ValueError("C32 must remain excluded")
            check(
                root / "cycles/c32/compare_stack.py",
                manifest["files"]["compare_stack.py"],
            )
            check(root / "cycles/c32/plan.py", manifest["files"]["plan.py"])
            print("c32 prelaunch failure verified, C15 recovery excluded")
            continue
        check(
            folder / "manifest.json", read(output / "started.json")["manifest_sha256"]
        )
        if cycle == "c41":
            failure = read(output / "n128/result.json")
            if (
                (output / "terminal.json").exists()
                or run["status"] != "harness_failed"
                or failure["error"] != run["panels"]["error"]
                or failure["status"] != "failed"
                or set(failure["panels"][0]["arms"]) != {"original"}
                or failure.get("timings")
            ):
                raise ValueError("C41 must remain excluded")
            files = read(folder / "recovery_inventory.json")["files"]
        else:
            files = read(output / "terminal.json")["files"]
        if len(files) != run["verified_files"]:
            raise ValueError(f"Incomplete inventory for {cycle}")
        for name, pin in files.items():
            check(output / name, pin["sha256"], pin["bytes"])
        if manifest["cells"] != run["cells"]:
            raise ValueError(f"{cycle} worker commands changed")
        for cell in manifest["cells"]:
            source = root / "cycles" / cycle / cell["script"]
            check(source, manifest["files"][cell["script"]])
        for name, digest in manifest["files"].items():
            source = root / "cycles" / cycle / name
            if source.is_file() and source.suffix in {".py", ".cuh", ".cu"}:
                check(source, digest)
        if cycle in {"c29", "c30", "c31"}:
            verify_fusion(output, cycle, run)
        if cycle in {"c33", "c35", "c36"}:
            verify_stack(output, cycle, run)
        if cycle == "c34":
            verify_denoiser(output, run)
            print("c34 diagnostic confirmed numerical failure, timing excluded")
        if cycle in {"c37", "c38", "c39", "c40"}:
            verify_debug(folder, run)
        if cycle == "c43":
            failure = read(output / "n128/result.json")
            if (
                failure["status"] != "failed"
                or failure["error"] != "Original model source changed"
                or failure["scatter_counts"]
                or failure["panels"]
                or len(failure["runtime_files"]) != 108
            ):
                raise ValueError("C43 must remain excluded")
        if cycle in {"c42", "c44"}:
            verify_sampler(folder, root, run)
        print(f"{cycle} verified {len(files)} files ({run['status']})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    verify(parser.parse_args().study)
