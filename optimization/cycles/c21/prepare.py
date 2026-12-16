#!/usr/bin/env python3
"""Prepare immutable C21 manifests and plan from a verified local build.

From the repository root, after root verifies build_receipts/attempt01:
  python prepare.py --build-sha256 SHA
Use --check-only to validate and print proposed hashes without writing files.
This script performs no audit, registry/state update, remote command or GPU work.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parents[1]
REPO = STUDY.parents[2]
C18 = ROOT.parent / "c18"
PARENT_PINS = {
    "manifest.v1.json": "c304254e72231d4655cbf6e0184acb2e296beb28bb66c99b90c09fcf5221e994",
    "research_plan.v1.json": "b1233cce2bff080c6aab2ca19fc9cd43012f3735797582841a7cb148ded07981",
    "cycle_driver.py": "d4257b3174bc81009b8ee1221b07b0e97b24223adf27715d610648c6bf56bcb7",
    "dispatch.py": "79ca82057a53845b9533db408330d82ae0fd23f2bc30c8636b61b0dd6fc227a5",
    "research_results_20261216.json": (
        "1608ed8bd07cf01fd9ecb03587f4bfd5b214a8c916afa1789121da0468a1cc9d"
    ),
}
CANDIDATE_PINS = {
    "build.py": "47847b24f498dd12b300a35964f8118e5cb16a63f4f23c063df976b169ba5996",
    "sigmoid.cuh": "707ba508ed83fc2f529f0c5eed914b274a61227930cdcc67077fac119206d0c8",
    "compare_sigmoid.py": "8780d7de0f9c4f60f521a4c5bc394b38b0abdee393500f23fafee009af8046cf",
    "COMPARE.md": "9e1937e5df2780845d26dd26cb9a5c0b2caf622c6ab90aba71f2cbd293170f01",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path: Path) -> dict[str, Any]:
    value: dict[str, Any] = json.loads(path.read_text())
    return value


def rel(path: Path) -> str:
    return str(path.resolve().relative_to(REPO))


def encoded(value: dict[str, Any]) -> bytes:
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()


def load(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("_c21_prepare_verifier", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def plan(parent: dict[str, Any], references: list[str]) -> dict[str, Any]:
    evidence = "; ".join(
        rel(path)
        for path in (
            ROOT / "COMPARE.md",
            ROOT / "manifest.json",
            C18 / "research_results_20261216.json",
        )
    )
    not_applicable = (
        "This diagnostic consumes fixed internal activation tensors. It performs no new "
        "folding, sequence generation, structural refinement, assay or scoring."
    )
    comparison: dict[str, Any] = {
        name: {
            "reference": None,
            "proposed": None,
            "change_kind": "not_applicable",
            "evidence": not_applicable,
        }
        for name in parent["comparison"]
    }

    def row(name: str, reference: str, proposed: str, kind: str = "execution_only") -> None:
        comparison[name] = {
            "reference": reference,
            "proposed": proposed,
            "change_kind": kind,
            "evidence": evidence,
        }

    capture = (
        "The fixed CP110109.1 +1A seed 101 capture, SHA256 "
        "355cd5c57edcdaa8e81da24d3d21e1a4c889f3280d21320e8c5c3eb636548edf, "
        "and its unchanged parent sequence, construct and register metadata."
    )
    for name in (
        "protein_sequence_and_construct_hashes",
        "target_sequences_and_hashes",
        "strand_register_mapping",
        "generation_seed_and_direct_noise",
    ):
        row(name, capture, capture, "identical")
        comparison[name]["evidence"] = rel(STUDY / "manifest.json")
    source_manifest = rel(C18 / "manifest.v1.json") + " SHA256 " + PARENT_PINS["manifest.v1.json"]
    row("source_manifest_path_and_sha256", source_manifest, source_manifest, "identical")
    row(
        "objective",
        "Original BF16 CuEq triangle operations and the controlled C18 normalization repair.",
        (
            "Test whether matching the original compiled sigmoid removes the "
            "next gated-projection mismatch."
        ),
    )
    row(
        "selected_membership_and_lineages",
        (
            "Actual N128 first-block input and saved original block 47 prefix; "
            "trained blocks 0 and 47."
        ),
        (
            "The same two inputs and blocks, independent outgoing/incoming and "
            "cumulative pair, two masks and three panels."
        ),
    )
    row(
        "omitted_membership_and_reasons",
        "C18 tests only N128 triangle stages and makes no full-stack or timing claim.",
        (
            "Keep the same scope. Defer N256/N257 and a trained 48-layer "
            "candidate until isolated arithmetic supports them."
        ),
    )
    row(
        "preparation_transformations_and_hashes",
        (
            "C18 normalization, original FP32 checkpoint parameters and BF16 "
            "operands; native sigmoid uses __expf and ordinary division."
        ),
        (
            "Replace only sigmoid with the five recovered PTX scalar operations. "
            "Preserve C18 norm, GEMMs, masks, surrounding multiplies, BF16 "
            "stores and residuals."
        ),
    )
    row(
        "generation_engine_code_environment_checkpoint",
        (
            "Pinned C03 Torch 2.8.0/CuEq 0.9.1/fused LayerNorm environment, "
            "original checkpoint and C18 source."
        ),
        (
            "Use the same environment and weights with one C21 DSO built using "
            "the original compiler options. Pin all 64 gated-GEMM and 32 "
            "normalization artifacts."
        ),
    )
    row(
        "aggregation_weights_selection_budget",
        (
            "C17/C18 have 12 cases, 36 panels, 72 bitwise observation controls "
            "and 336 ordered boundaries, without timings."
        ),
        (
            "Retain every case and threshold. Report boundary mismatch counts, "
            "first nonbitwise boundary, first strict failure and all final "
            "endpoints separately."
        ),
    )
    row(
        "failed_attempts_and_diagnostic_sensitivity",
        (
            "C18 observation controls pass; 32 of 36 final endpoints pass. The "
            "four failures are changed-input cumulative pairs and exceed only "
            "the scaled-max limit."
        ),
        (
            "Retain all original/native saved replays, 768 operand proofs, "
            "changed/reset and mask controls, and strict limits of 1e-4 relative "
            "RMS and 1e-3 scaled maximum."
        ),
    )
    row(
        "recovery_objects_versions_members_and_hashes",
        "Immutable C16-C18 sources, build receipts, observations and results.",
        (
            "Create a fresh export_attempt01 under the shared Dell lock, with "
            "SHA256/size recovery and the inherited bounded timeout. No cloud "
            "allocation."
        ),
    )
    record: dict[str, Any] = {
        "schema_version": 3,
        "role": "Pre-dispatch scientific change record for the C21 sigmoid-only arithmetic repair.",
        "predecessor_event_ids": [],
        "reference_lock": rel(ROOT / "manifest.json"),
        "saved_score_replay_receipt": {"status": "not_applicable", "reason": not_applicable},
        "coordinate_recovery_receipt": None,
        "comparison": comparison,
        "allowed_change_kinds": copy.deepcopy(parent["allowed_change_kinds"]),
        "population_accounting": {
            "available": 1,
            "compatible": 1,
            "selected": 1,
            "omitted": 0,
            "independent_source_lineages": 1,
            "technical_repeats": 0,
            "note": (
                "One captured target, two trained blocks and 36 control panels "
                "are not independent biological replicates. There are no timing "
                "repeats."
            ),
        },
        "promotion": copy.deepcopy(parent["promotion"]),
        "note": (
            "Diagnostic completion is separate from numerical equivalence. No "
            "numerical relaxation, timing, full-stack or full-fold claim."
        ),
        "derived_from": rel(C18 / "research_plan.v1.json"),
        "scientific_question": (
            "Does matching the original compiled sigmoid scalar sequence remove "
            "the next gated-projection mismatch after the C18 LayerNorm repair?"
        ),
        "scientific_state_ids": copy.deepcopy(parent["scientific_state_ids"]),
        "minimal_change_justification": (
            "C18 made every panel's first input LayerNorm bitwise exact. "
            "Independent gated A/B outputs still differ in only 2-9 BF16 "
            "values. "
            "All eight recovered CuEq kernels share the same five scalar "
            "sigmoid operations; change only this helper before altering "
            "GEMM accumulation."
        ),
        "assumptions": [
            {
                "assumption": (
                    "The recovered sigmoid instructions are the relevant original scalar semantics."
                ),
                "justification": (
                    "All eight cached forward variants, covering 320 scalar "
                    "chains, agree on the sequence and constants; the original "
                    "Python and compiled artifacts are pinned."
                ),
                "evidence": rel(ROOT / "COMPARE.md"),
                "consequence_if_wrong": (
                    "Gated differences persist; retain the controlled failure "
                    "and inspect actual fused accumulators."
                ),
                "control_or_sensitivity": (
                    "Exact sigmoid-only reverse proof, frozen C18 normalization "
                    "and C17 observations, all 36 panels and 72 bitwise "
                    "observation controls."
                ),
            },
            {
                "assumption": "A scalar-only repair preserves the existing residency behavior.",
                "justification": (
                    "There are no new tensors, weights, scratch buffers or "
                    "launches; the same 24 MiB snapshot planes are reused."
                ),
                "evidence": rel(ROOT / "COMPARE.md"),
                "consequence_if_wrong": (
                    "A resource-control failure prevents numerical interpretation."
                ),
                "control_or_sensitivity": (
                    "Stable native and Torch allocator counters, at least 1 GiB "
                    "free, no VMM, foreign GPU process, allocator retry or OOM."
                ),
            },
        ],
        "predicted_effects": [
            {
                "change": (
                    "Match only sigmoid lowering: positive-zero subtraction, "
                    "exact log2(e) multiply, non-FTZ ex2.approx, add one, and "
                    "div.full."
                ),
                "expected_effect": (
                    "Reduce or remove the first gated A/B differences; a GEMM or "
                    "later arithmetic mismatch may remain."
                ),
                "metric": (
                    "Per-boundary relative RMS, scaled maximum and raw BF16 "
                    "mismatch counts; first nonbitwise and first strict failure; "
                    "final endpoint equivalence."
                ),
                "comparison_unit": "The same 36 N128 panels and 336 ordered boundaries as C17/C18.",
                "downstream_consequences": (
                    "Choose the next primitive from measured divergence only. No "
                    "performance or production promotion follows from this "
                    "diagnostic."
                ),
            }
        ],
        "controlled_pilot": {
            "existing_ensemble_subset": (
                "N128 genuine first-block activation and saved original block 47 prefix."
            ),
            "pairing_and_independent_units": (
                "Two trained blocks, independent/cumulative directions, two "
                "masks, and original/changed/reset panels; no timing replicates."
            ),
            "unchanged_parent_or_no_change_control": (
                "Each original/native arm must produce bitwise-identical "
                "endpoints with and without its observation copies. Preserve "
                "saved C05 replays and all operand proofs."
            ),
            "mechanism_control": (
                "Only the shared input/output sigmoid helper changes over C18. "
                "Exact reversal and unchanged generated C17 run/epilogue bodies "
                "are required."
            ),
            "control_infeasibility_and_inference_limit": (
                "This test does not expose the original fused GEMM accumulators. "
                "Remaining gated mismatches require a controlled accumulator "
                "diagnostic, not a substitute Torch GEMM. N128 stages do not "
                "establish full-stack or speed equivalence."
            ),
        },
        "impact_assessment": copy.deepcopy(parent["impact_assessment"]),
        "extension_decision": copy.deepcopy(parent["extension_decision"]),
        "pre_study_audit": {
            "study_id": "nucleo-sigmoid-arithmetic-repair-c21-dell-20261216",
            "queries": ["Nucleo", "colabfold", "Protenix"],
            "local_roots": [rel(ROOT.parent / name) for name in ("c17", "c18", "c21")],
            "reference_paths": references,
            "archive_inventory_paths": copy.deepcopy(
                parent["pre_study_audit"]["archive_inventory_paths"]
            ),
            "entrypoints": {
                "pilot": {"argv": [".venv/bin/python", rel(ROOT / "dispatch.py")], "cwd": "."}
            },
        },
        "audit_instructions": (
            "Root prepares and reviews the research audit before dispatch. "
            "Pin launcher code, inputs, build receipt, saved controls and "
            "recovered compiler evidence. "
            "This preparation script does not review the plan, authorize "
            "execution, update the registry or change scientific state."
        ),
    }
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-sha256", required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    targets = [
        ROOT / name for name in ("manifest.v1.json", "manifest.json", "research_plan.v1.json")
    ]
    if not args.check_only:
        require(
            not any(path.exists() for path in targets),
            "Refuse to overwrite an existing plan or manifest",
        )
    for directory, pins in ((C18, PARENT_PINS), (ROOT, CANDIDATE_PINS)):
        for name, expected in pins.items():
            require(
                sha(directory / name) == expected, "Frozen source changed: " + str(directory / name)
            )
    require(
        (ROOT / "cycle_driver.py").read_bytes() == (C18 / "cycle_driver.py").read_bytes(),
        "C18 controller changed",
    )
    require(
        (ROOT / "dispatch.py").read_text()
        == (C18 / "dispatch.py")
        .read_text()
        .replace(
            "nucleo_native_path_20261216/cycles/c18", "nucleo_native_path_20261216/cycles/c21"
        ),
        "Dispatcher changed beyond the cycle directory",
    )
    build = ROOT / "build_receipts/attempt01"
    receipt_path = build / "build.json"
    require(
        receipt_path.is_file(), "Recover and verify build_receipts/attempt01 before preparation"
    )
    verifier = load(ROOT / "compare_sigmoid.py")
    verification: dict[str, Any] = {}
    verifier.verify_build(
        argparse.Namespace(
            build_receipt=receipt_path,
            build_sha256=args.build_sha256,
            library=build / "stack_stage.so",
        ),
        verification,
    )
    receipt = read(receipt_path)
    for name, expected in receipt["inputs"].items():
        require(sha(build / name) == expected, "Recovered build input changed: " + name)
    for subdir, key in (
        ("native_source/af3/src", "native_source_files"),
        ("native_source/cpp", "cpp_headers"),
    ):
        for name, expected in receipt["baseline"][key].items():
            require(
                sha(build / subdir / name) == expected, "Recovered native header changed: " + name
            )

    manifest = read(C18 / "manifest.v1.json")
    manifest.update(
        study="C21 source-matched sigmoid arithmetic repair",
        output="export_attempt01",
        precision=(
            "C18 BF16 triangle path with only sigmoid scalar lowering replaced; "
            "unchanged C17 observations and strict numerical gates; no timing"
        ),
        relative_rms_limit=1e-4,
        scaled_max_limit=1e-3,
        timing_rounds=0,
        original_input="Actual CP11 N128 first-block input and saved original block 47 prefix",
        reference="Original BF16 CuEq and fused LayerNorm, with no fallback or arithmetic adapter",
    )
    # Sibling-relative immutable input/environment pins retain the same meaning.
    # Remote-only tensors need not be duplicated locally; the controller checks
    # every inherited hash before any worker is dispatched.
    manifest["files"] = {
        name: expected for name, expected in manifest["files"].items() if name.startswith("../")
    }
    files = [
        ROOT / name for name in (*CANDIDATE_PINS, "cycle_driver.py", "dispatch.py", "prepare.py")
    ]
    files += [
        C18 / name
        for name in (
            *PARENT_PINS,
            "build.py",
            "norm128.cuh",
            "compare_norm.py",
            "COMPARE.md",
            "export_attempt01/n128_norm_repair/result.json",
        )
    ]
    for directory in (build, ROOT / "review_inputs", C18 / "review_inputs"):
        files += [
            path
            for path in sorted(directory.rglob("*"))
            if path.is_file() and "__pycache__" not in path.parts
        ]
    for path in files:
        manifest["files"][os.path.relpath(path, ROOT)] = sha(path)
    manifest["cells"] = [
        {
            "id": "n128_sigmoid_repair",
            "script": "compare_sigmoid.py",
            "arguments": [
                "--library",
                "build_receipts/attempt01/stack_stage.so",
                "--build-receipt",
                "build_receipts/attempt01/build.json",
                "--build-sha256",
                args.build_sha256,
                "--states",
                "../c02/prepared/stack_states.pt",
                "--weights",
                "../c02/prepared/weights48",
                "--capture",
                "../c01/prepared/capture.pt",
                "--tokens",
                "128",
            ],
        }
    ]
    references = [
        rel(ROOT / name)
        for name in (
            *CANDIDATE_PINS,
            "cycle_driver.py",
            "dispatch.py",
            "prepare.py",
            "manifest.json",
            "build_receipts/attempt01/build.json",
        )
    ]
    references += [
        rel(C18 / name)
        for name in (
            "research_plan.v1.json",
            "research_results_20261216.json",
            "COMPARE.md",
            "norm128.cuh",
            "export_attempt01/n128_norm_repair/result.json",
        )
    ]
    references += [
        rel(ROOT.parent / "c17" / name)
        for name in (
            "compare_intermediates.py",
            "observers.py",
            "triangle_taps.cuh",
            "export_attempt01/n128_intermediates/result.json",
        )
    ]
    references += [
        rel(ROOT / "review_inputs/nucleo-cueq-gated-cache-20261216/remote_files.json"),
        rel(C18 / "review_inputs/nucleo-cueq-ln-cache-20261216/remote_files.json"),
    ]
    research_plan = plan(read(C18 / "research_plan.v1.json"), references)
    plan_bytes = encoded(research_plan)
    manifest["files"]["research_plan.v1.json"] = hashlib.sha256(plan_bytes).hexdigest()
    manifest_bytes = encoded(manifest)
    if not args.check_only:
        for path, payload in zip(
            targets, (manifest_bytes, manifest_bytes, plan_bytes), strict=True
        ):
            with path.open("xb") as stream:
                stream.write(payload)
    print(
        json.dumps(
            {
                "status": "checked" if args.check_only else "prepared",
                "files_pinned": len(manifest["files"]),
                "cells": 1,
                "build_sha256": args.build_sha256,
                "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                "research_plan_sha256": hashlib.sha256(plan_bytes).hexdigest(),
                "outputs": [str(path) for path in targets],
                "audit_or_dispatch_executed": False,
            }
        )
    )


if __name__ == "__main__":
    main()
