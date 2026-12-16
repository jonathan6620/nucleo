"""Real-boundary progressive native execution; equivalence before resident timing."""

from __future__ import annotations

import ctypes
import json
import os
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

import torch
from export_block import export_block
from nucleo.model.modules.pairformer import PairformerBlock

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "export"
LABELS = [
    "triangle_out",
    "plus_triangle_in",
    "plus_attention_start",
    "plus_attention_end",
    "plus_pair_transition",
    "full_pairformer_block",
]


def save(name: str, value: Any) -> None:
    (OUT / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def diagnostics(ref: torch.Tensor, obs: torch.Tensor) -> dict[str, Any]:
    ref, obs = ref.float(), obs.float()
    finite = bool(torch.isfinite(obs).all())
    if not finite:
        return {"finite": False, "relative_rms": None, "scaled_max": None}
    delta = obs - ref
    return {
        "finite": True,
        "relative_rms": float(
            delta.square().mean().sqrt() / ref.square().mean().sqrt().clamp_min(1e-12)
        ),
        "max_abs": float(delta.abs().max()),
        "scaled_max": float(delta.abs().max() / ref.abs().max().clamp_min(1e-12)),
    }


def reference(block: Any, s: Any, z: Any, stop: int, implementation: str) -> tuple[Any, Any]:
    z = block.tri_mul_out(
        z,
        mask=None,
        inplace_safe=True,
        _add_with_inplace=True,
        triangle_multiplicative=implementation,
    )
    if stop == 1:
        return s, z
    z = block.tri_mul_in(
        z,
        mask=None,
        inplace_safe=True,
        _add_with_inplace=True,
        triangle_multiplicative=implementation,
    )
    if stop == 2:
        return s, z
    z += block.tri_att_start(
        z,
        mask=None,
        triangle_attention=implementation,
        inplace_safe=True,
        chunk_size=256,
    )
    if stop == 3:
        return s, z
    z = z.transpose(-2, -3).contiguous()
    z += block.tri_att_end(
        z,
        mask=None,
        triangle_attention=implementation,
        inplace_safe=True,
        chunk_size=256,
    )
    z = z.transpose(-2, -3).contiguous()
    if stop == 4:
        return s, z
    z += block.pair_transition(z)
    if stop == 5:
        return s, z
    s += block.attention_pair_bias(a=s, s=None, z=z)
    s += block.single_transition(s)
    return s, z


class Native:
    def __init__(self, directory: Path) -> None:
        self.lib = ctypes.CDLL(str(ROOT / "native_stage.so"))
        # Match af3.cu: every captured token is real, and use its memory policy.
        ctypes.c_bool.in_dll(self.lib, "MASK_ALL_ONES").value = True
        ctypes.c_double.in_dll(self.lib, "SHORT_PAIR_TIMES").value = 18
        self.lib.native_init.argtypes = [ctypes.c_char_p, ctypes.c_void_p]
        self.lib.native_init.restype = None
        self.lib.native_run.argtypes = (
            [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        )
        self.lib.native_run.restype = None
        self.lib.native_scratch_bytes.argtypes = []
        self.lib.native_scratch_bytes.restype = ctypes.c_size_t
        self.lib.native_short_pair.argtypes = [ctypes.c_int]
        self.lib.native_short_pair.restype = ctypes.c_int
        self.lib.native_init(
            str(directory).encode(), (torch.cuda.current_stream().cuda_stream or 1)
        )

    def run(self, s: Any, z: Any, mask: Any, seq: Any, stop: int, fast: bool) -> tuple[Any, Any]:
        self.lib.native_run(
            z.data_ptr(),
            s.data_ptr(),
            mask.data_ptr(),
            seq.data_ptr(),
            s.shape[0],
            stop,
            int(fast),
            int(fast),
            (torch.cuda.current_stream().cuda_stream or 1),
        )
        return s, z


def main() -> None:
    pids = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
    )
    active = [int(p.strip()) for p in pids.splitlines() if p.strip().isdigit()]
    if any(p != os.getpid() for p in active):
        raise RuntimeError(f"GPU is shared with other compute processes: {active}")
    capture = torch.load(ROOT / "capture.pt", map_location="cpu", weights_only=True)
    state = capture["state_dict"]
    save("weight_mapping.json", export_block(state, OUT / "weights"))
    # Nucleo fused LayerNorm uses legacy default launches. Pass native handle1 explicitly.
    stream = torch.cuda.default_stream()
    torch.cuda.set_stream(stream)
    block = PairformerBlock(c_z=128, c_s=384).eval().cuda()
    block.load_state_dict(state, strict=True)
    native = Native(OUT / "weights")
    manifest = json.loads((ROOT / "manifest.json").read_text())
    gpu = torch.cuda.get_device_properties(0)
    if gpu.total_memory < 75 * 2**30:
        raise RuntimeError("This comparison requires the planned 80 GB resident worker")
    report: dict[str, Any] = {
        "gpu": gpu.name,
        "total_memory": gpu.total_memory,
        "torch": torch.__version__,
        "cases": [],
        "scope": "One real first-block boundary; no full-model speedup claim",
        "precision": {
            "strict": "Both FP32 with TF32 disabled; full-size timing isolates execution changes",
            "production_reference": "Original cuEquivariance BF16 autocast, TF32 enabled",
            "native_fast": (
                "BF16 pair, FP16 GEMMs, FP32 single residual; no FP8 or weight quantization"
            ),
        },
    }
    strict_limit = len(LABELS)
    with torch.inference_mode():
        for mode, fast, n in [
            ("mapping", False, 128),
            ("fp32", False, int(capture["s"].shape[0])),
            ("production", True, int(capture["s"].shape[0])),
        ]:
            if strict_limit == 0:
                report["production_skipped"] = "Strict mapping comparison failed"
                break
            torch.backends.cuda.matmul.allow_tf32 = fast
            s0 = (
                capture["s"][:n]
                .contiguous()
                .to("cuda", dtype=capture["s"].dtype if fast else torch.float32)
            )
            z0 = (
                capture["z"][:n, :n]
                .contiguous()
                .to("cuda", dtype=capture["z"].dtype if fast else torch.float32)
            )
            if fast and z0.dtype != torch.bfloat16:
                raise RuntimeError("Native fast comparison expects the actual BF16 pair boundary")
            sr, zr = torch.empty_like(s0), torch.empty_like(z0)
            sn = torch.empty_like(s0, dtype=torch.float32)
            zn = torch.empty_like(z0)
            mask = torch.ones(n, n, device="cuda", dtype=torch.float32)
            seq = torch.ones(n, device="cuda", dtype=torch.float32)

            def reset(which: str) -> None:
                if which == "reference":
                    sr.copy_(s0)
                    zr.copy_(z0)
                else:
                    sn.copy_(s0)
                    zn.copy_(z0)

            for stop, label in enumerate(LABELS, 1):
                if mode != "mapping" and stop > strict_limit:
                    break

                def operation(which: str) -> tuple[Any, Any]:
                    if which == "native":
                        return native.run(sn, zn, mask, seq, stop, fast)
                    return reference(block, sr, zr, stop, "cuequivariance" if fast else "torch")

                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=fast):
                    for which in ["reference", "native"]:
                        reset(which)
                        result = operation(which)
                        if which == "reference":
                            expected = tuple(t.clone() for t in result)
                        else:
                            observed = result
                    errors = {
                        "single": diagnostics(expected[0], observed[0]),
                        "pair": diagnostics(expected[1], observed[1]),
                    }
                    tolerance = manifest["tolerances"]["fast" if fast else "strict"]
                    valid = all(
                        x["finite"]
                        and x["relative_rms"] <= tolerance["relative_rms"]
                        and x["scaled_max"] <= tolerance["scaled_max"]
                        for x in errors.values()
                    )
                    row: dict[str, Any] = {
                        "stage": stop,
                        "label": label,
                        "fast": fast,
                        "tokens": n,
                        "mode": mode,
                        "errors": errors,
                        "equivalent": valid,
                    }
                    if stop == 6:
                        implementation = "cuequivariance" if fast else "torch"
                        actual = block(
                            s0.clone(),
                            z0.clone(),
                            None,
                            triangle_multiplicative=implementation,
                            triangle_attention=implementation,
                            inplace_safe=True,
                            chunk_size=256,
                        )
                        row["reference_prefix_vs_actual_block"] = {
                            "single": diagnostics(actual[0], expected[0]),
                            "pair": diagnostics(actual[1], expected[1]),
                        }
                        if any(
                            not x["finite"] or x["relative_rms"] > 1e-6
                            for x in row["reference_prefix_vs_actual_block"].values()
                        ):
                            raise RuntimeError(
                                "Reference prefix does not reproduce the actual block"
                            )
                        del actual
                    report["cases"].append(row)
                    save("stage_results.json", report)
                    print(
                        json.dumps(
                            {
                                k: row[k]
                                for k in [
                                    "stage",
                                    "label",
                                    "mode",
                                    "tokens",
                                    "equivalent",
                                ]
                            }
                        ),
                        flush=True,
                    )
                    if not valid:
                        if not fast:
                            strict_limit = stop - 1
                        row["timing_skipped"] = (
                            "Equivalence failed; wider prefixes are not promoted"
                        )
                        break
                    del expected
                    if mode == "mapping":
                        continue
                    for _ in range(4):
                        for which in ["reference", "native"]:
                            reset(which)
                            operation(which)
                    torch.cuda.synchronize()
                    free, total = torch.cuda.mem_get_info()
                    short = bool(native.lib.native_short_pair(n))
                    if free < 20 * 2**30 or short:
                        raise RuntimeError("Resident-memory precondition failed; no speed claim")
                    row["memory"] = {
                        "free_before_bytes": free,
                        "total_bytes": total,
                        "native_scratch_bytes": native.lib.native_scratch_bytes(),
                        "native_short_pair": short,
                    }
                    timings: dict[str, list[float]] = {"reference": [], "native": []}
                    walls: dict[str, list[float]] = {"reference": [], "native": []}
                    for iteration in range(12):
                        for which in (
                            ["reference", "native"]
                            if iteration % 2 == 0
                            else ["native", "reference"]
                        ):
                            reset(which)
                            torch.cuda.synchronize()
                            begin, end = (
                                torch.cuda.Event(enable_timing=True),
                                torch.cuda.Event(enable_timing=True),
                            )
                            wall = time.perf_counter()
                            begin.record()
                            operation(which)
                            end.record()
                            end.synchronize()
                            walls[which].append((time.perf_counter() - wall) * 1000)
                            timings[which].append(begin.elapsed_time(end))
                    row["gpu_ms"] = timings
                    row["wall_ms"] = walls
                    row["speed_ratio"] = statistics.median(
                        timings["reference"]
                    ) / statistics.median(timings["native"])
                    row["memory"]["free_after_bytes"] = torch.cuda.mem_get_info()[0]
                    trace = OUT / f"{mode}_stage_{stop}.trace.json"
                    with torch.profiler.profile(
                        activities=[
                            torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA,
                        ]
                    ) as prof:
                        for which in ["reference", "native"]:
                            reset(which)
                            torch.cuda.synchronize()
                            with torch.profiler.record_function("measured_" + which):
                                operation(which)
                                torch.cuda.synchronize()
                    prof.export_chrome_trace(str(trace))
                    events = json.loads(trace.read_text())["traceEvents"]
                    windows = [
                        e
                        for e in events
                        if e.get("name") in ["measured_reference", "measured_native"]
                    ]
                    bad = []
                    for e in events:
                        name = e.get("name", "")
                        forbidden = any(
                            t in name.lower()
                            for t in [
                                "htod",
                                "dtoh",
                                "unified",
                                "page fault",
                                "cudamallocmanaged",
                            ]
                        )
                        allocation = name in [
                            "cudaMalloc",
                            "cudaMallocAsync",
                            "cudaFree",
                            "cudaFreeAsync",
                        ]
                        inside = any(
                            w["ts"] <= e.get("ts", -1) < w["ts"] + w["dur"] for w in windows
                        )
                        if inside and (forbidden or allocation):
                            bad.append({"name": name, "ts": e.get("ts")})
                    row["residency_trace"] = {
                        "windows": len(windows),
                        "violations": bad,
                        "valid": len(windows) == 2 and not bad,
                    }
                    if not row["residency_trace"]["valid"]:
                        row["speed_claim_valid"] = False
                    else:
                        row["speed_claim_valid"] = True
                    save("stage_results.json", report)
            s0 = z0 = sr = zr = sn = zn = mask = seq = None
            torch.cuda.empty_cache()
    report["status"] = "completed"
    report["matched_fp32_block_equivalent"] = any(
        x["mode"] == "fp32" and x["stage"] == 6 and x["equivalent"] for x in report["cases"]
    )
    report["complete_block_equivalent"] = any(
        x["fast"] and x["stage"] == 6 and x["equivalent"] for x in report["cases"]
    )
    save("stage_results.json", report)
    telemetry = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used,clocks.sm,clocks.mem,temperature.gpu,power.draw",
            "--format=csv",
        ],
        text=True,
    )
    (OUT / "gpu_final.csv").write_text(telemetry)


if __name__ == "__main__":
    main()
