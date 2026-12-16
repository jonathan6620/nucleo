#!/usr/bin/env python3
"""Inventory genuine trained Pairformer layers and export ordered CPU stacks."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import sys
import time
import types
from pathlib import Path
from typing import Any

CHECKPOINT_SHA = "88a1d8ff7ba7e40632434067745e6cd0446fb154c6deaeb09895a99870d57d51"
EXPORTER_SHA = "0175440d9af73158b5438d0ad41cd1bb75b30e003520450663834ee45afae702"
CAPTURE_SHA = "355cd5c57edcdaa8e81da24d3d21e1a4c889f3280d21320e8c5c3eb636548edf"


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycle", type=Path, required=True)
    parser.add_argument("--c01", type=Path, required=True)
    parser.add_argument("--max-seconds", type=int, default=240)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.dont_write_bytecode = True
    import torch

    torch.set_num_threads(2)
    root = args.cycle.resolve()
    c01 = args.c01.resolve()
    prepared = root / "prepared"
    prepared.mkdir(parents=True, exist_ok=True)
    receipt: dict[str, Any] = {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "preparing",
        "gpu_execution": False,
        "script_sha256": digest(Path(__file__)),
        "argv": sys.argv,
        "cwd": str(Path.cwd()),
        "python": sys.version,
        "torch": torch.__version__,
        "max_seconds": args.max_seconds,
        "exports": [],
    }
    started = time.monotonic()

    def stop(signum: int, frame: Any) -> None:
        raise TimeoutError("CPU preparation deadline reached")

    def save() -> None:
        (prepared / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")

    signal.signal(signal.SIGALRM, stop)
    signal.alarm(args.max_seconds)
    try:
        checkpoint = root / "checkpoint/nucleo_post_casp.pt"
        exporter = c01 / "export_stack.py"
        capture_path = c01 / "prepared/capture.pt"
        for path, expected in (
            (checkpoint, CHECKPOINT_SHA),
            (exporter, EXPORTER_SHA),
            (capture_path, CAPTURE_SHA),
        ):
            if digest(path) != expected:
                raise RuntimeError(f"Input SHA256 mismatch: {path}")
        receipt["inputs"] = [
            {"path": str(path), "sha256": sha, "bytes": path.stat().st_size}
            for path, sha in (
                (checkpoint, CHECKPOINT_SHA),
                (exporter, EXPORTER_SHA),
                (capture_path, CAPTURE_SHA),
            )
        ]
        for output in (
            prepared / "stack_states.pt",
            *[prepared / f"weights{n}" for n in (2, 4, 48)],
        ):
            if output.exists():
                raise FileExistsError(f"Refusing to overwrite CPU artifact: {output}")
        module = types.ModuleType("c01_export_stack_readonly")
        module.__file__ = str(exporter)
        exec(compile(exporter.read_bytes(), str(exporter), "exec"), module.__dict__)
        expected_shapes = module.source_shapes()
        loaded = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
        model = loaded["model"]
        normalized = {key.removeprefix("module."): value for key, value in model.items()}
        if len(normalized) != len(model):
            raise RuntimeError("Module-prefix normalization produced duplicate parameter keys")
        base = "pairformer_stack.blocks."
        indices = sorted(
            {int(key[len(base) :].split(".", 1)[0]) for key in normalized if key.startswith(base)}
        )
        if indices != list(range(48)):
            raise RuntimeError(f"Expected exactly consecutive Pairformer blocks0..47: {indices}")
        states: list[dict[str, Any]] = []
        inventory: list[dict[str, Any]] = []
        for index in indices:
            prefix = f"{base}{index}."
            state = {
                key[len(prefix) :]: tensor.detach().cpu().contiguous().clone()
                for key, tensor in normalized.items()
                if key.startswith(prefix)
            }
            if set(state) != set(expected_shapes):
                raise RuntimeError(f"Block{index} does not match the complete57-tensor schema")
            tensors = {}
            for key, tensor in sorted(state.items()):
                if tuple(tensor.shape) != expected_shapes[key] or not torch.isfinite(tensor).all():
                    raise RuntimeError(f"Invalid tensor in block{index}: {key}")
                raw = tensor.view(torch.uint8).numpy().tobytes()
                tensors[key] = {
                    "shape": list(tensor.shape),
                    "dtype": str(tensor.dtype),
                    "numel": tensor.numel(),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                }
            state_receipt = module._state_receipt(state, index)
            states.append(state)
            inventory.append(
                {
                    "index": index,
                    "checkpoint_prefix": prefix,
                    "canonical_state_sha256": state_receipt["source_state_sha256"],
                    "tensor_count": len(state),
                    "tensors": tensors,
                }
            )
        unique = len({item["canonical_state_sha256"] for item in inventory})
        if unique != 48:
            raise RuntimeError(f"Expected48 distinct trained block states, found{unique}")
        captured = torch.load(capture_path, map_location="cpu", mmap=True, weights_only=True)
        reference = captured["state_dict"]
        equal = set(reference) == set(states[0]) and all(
            reference[key].dtype == states[0][key].dtype
            and tuple(reference[key].shape) == tuple(states[0][key].shape)
            and torch.equal(reference[key], states[0][key])
            for key in states[0]
        )
        if not equal:
            raise RuntimeError("Checkpoint block0 is not exactly equal to all57 captured tensors")
        receipt["block0_capture_comparison"] = {
            "equal": True,
            "tensor_count": len(reference),
            "exact_dtype_shape_and_values": True,
            "capture_path": str(capture_path),
            "capture_sha256": CAPTURE_SHA,
        }
        receipt["block_count"] = 48
        receipt["distinct_block_count"] = unique
        (prepared / "inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
        save()
        print(
            json.dumps(
                {
                    "status": "inventory_verified",
                    "blocks": 48,
                    "distinct": unique,
                    "block0_equals_capture": equal,
                }
            ),
            flush=True,
        )
        states_file = prepared / "stack_states.pt"
        with states_file.open("xb") as handle:
            torch.save(states, handle)
        receipt["reference_states"] = {
            "path": str(states_file),
            "sha256": digest(states_file),
            "bytes": states_file.stat().st_size,
            "schema": "ordered list of48 original state_dicts",
        }
        for count in (2, 4, 48):
            directory = prepared / f"weights{count}"
            export = module.export_stack(
                states[:count],
                directory,
                prefixes=[f"block{i}" for i in range(count)],
                source_labels=[
                    f"{CHECKPOINT_SHA}:model.pairformer_stack.blocks.{i}" for i in range(count)
                ],
                execution_test=False,
            )
            receipt["exports"].append(
                {
                    "block_count": count,
                    "directory": str(directory),
                    "prefixes": export["prefixes"],
                    "blocks": export["blocks"],
                    "files": {
                        name: {
                            "sha256": digest(directory / name),
                            "bytes": (directory / name).stat().st_size,
                        }
                        for name in ("model.bin", "model.idx", "stack.json")
                    },
                }
            )
            save()
            print(
                json.dumps(
                    {"status": "export_verified", "blocks": count, "directory": str(directory)}
                ),
                flush=True,
            )
        if digest(exporter) != EXPORTER_SHA or digest(capture_path) != CAPTURE_SHA:
            raise RuntimeError("Read-only C01 inputs changed during preparation")
        receipt["inventory"] = {
            "path": str(prepared / "inventory.json"),
            "sha256": digest(prepared / "inventory.json"),
        }
        receipt["owned_artifact_bytes"] = checkpoint.stat().st_size + sum(
            path.stat().st_size for path in prepared.rglob("*") if path.is_file()
        )
        if receipt["owned_artifact_bytes"] > 4_000_000_000:
            raise RuntimeError("Preparation artifacts exceed the4GB cap")
        receipt["status"] = "genuine_consecutive_cpu_exports_verified"
    except (OSError, RuntimeError, ValueError, KeyError, TimeoutError) as exc:
        receipt["status"] = "blocked"
        receipt["error"] = str(exc)
    finally:
        signal.alarm(0)
        receipt["elapsed_seconds"] = round(time.monotonic() - started, 3)
        receipt["completed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        save()
        print(
            json.dumps(
                {
                    key: receipt.get(key)
                    for key in ("status", "elapsed_seconds", "owned_artifact_bytes", "error")
                }
            ),
            flush=True,
        )
    return 0 if receipt["status"] == "genuine_consecutive_cpu_exports_verified" else 1


if __name__ == "__main__":
    raise SystemExit(main())
