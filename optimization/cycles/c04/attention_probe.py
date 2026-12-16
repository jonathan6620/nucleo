"""C04 attention semantics: original 18 cases plus six chunk-boundary cases."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from evaluate import assert_idle, error, save
from native_runtime import NativeStack

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "c01"


def main(output: Path) -> None:
    output.mkdir(exist_ok=False)
    report: dict[str, Any] = {"status": "running", "cases": [], "equivalent": False}
    save(output / "result.json", report)
    try:
        assert_idle()
        torch.cuda.set_stream(torch.cuda.default_stream())
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_num_threads(4)
        native = NativeStack(ROOT / "stack_stage.so", BASE / "prepared/weights")
        generator = torch.Generator(device="cuda").manual_seed(2702)
        specifications = ((1, 1, 0, 4), (33, 3, 2, 4), (129, 3, 2, 4), (257, 96, 7, 3))
        report["expected_cases"] = len(specifications) * 2 * 3
        for n, rows, r0, heads in specifications:
            stride = n + 7
            raw = torch.randn(rows, n, 4, heads, 32, device="cuda", generator=generator) * 0.3
            bias = torch.randn(heads, n, stride, device="cuda", generator=generator) * 0.3
            q, k, v, gate = [raw[:, :, i].permute(0, 2, 1, 3) for i in range(4)]
            scale = 32**-0.5
            for transposed in (False, True):
                for mask_kind in ("none", "partial", "all_masked"):
                    mask = torch.ones(n, n, device="cuda")
                    if mask_kind == "partial":
                        mask[:, ::3] = 0
                        mask[::5, :] = 0
                    elif mask_kind == "all_masked":
                        mask.zero_()
                    logits = (q * scale) @ k.transpose(-1, -2) + bias[:, :, :n][None]
                    if mask_kind != "none":
                        selected = mask.T[r0 : r0 + rows] if transposed else mask[r0 : r0 + rows]
                        logits = logits + (selected[:, None, None, :] <= 0).float() * -1e9
                    reference = (
                        ((logits.softmax(-1) @ v) * gate.sigmoid()).permute(0, 2, 1, 3).contiguous()
                    )
                    values = [torch.empty_like(reference), torch.empty_like(reference)]
                    probe_mask = None if mask_kind == "none" else mask
                    # Load both GEMM batch shapes (full and tail) and CUDA kernels
                    # before the observed calls or their allocation-token audit.
                    for candidate, observed in enumerate(values):
                        for _ in range(2):
                            native.attention_probe(
                                raw,
                                bias,
                                probe_mask,
                                observed,
                                r0=r0,
                                transposed=transposed,
                                scale=scale,
                                candidate=bool(candidate),
                            )
                    torch.cuda.synchronize()
                    before = native.memory_token()
                    stats_before = torch.cuda.memory_stats()
                    assert before[3] == 1, "Native VMM path active in attention probe"
                    for candidate, observed in enumerate(values):
                        native.attention_probe(
                            raw,
                            bias,
                            probe_mask,
                            observed,
                            r0=r0,
                            transposed=transposed,
                            scale=scale,
                            candidate=bool(candidate),
                        )
                    torch.cuda.synchronize()
                    after = native.memory_token()
                    stats_after = torch.cuda.memory_stats()
                    memory: dict[str, Any] = {
                        "before": list(before),
                        "after": list(after),
                        "allocator_retries": stats_after["num_alloc_retries"]
                        - stats_before["num_alloc_retries"],
                        "allocator_ooms": stats_after["num_ooms"] - stats_before["num_ooms"],
                        "free_bytes_after": torch.cuda.mem_get_info()[0],
                    }
                    assert after == before, "Native scratch changed during prepared attention probe"
                    assert memory["allocator_retries"] == memory["allocator_ooms"] == 0
                    assert memory["free_bytes_after"] >= 1024**3
                    comparisons = {
                        "baseline_vs_torch": error(reference, values[0], 1e-4),
                        "candidate_vs_torch": error(reference, values[1], 1e-4),
                        "candidate_vs_baseline": error(values[0], values[1], 1e-4),
                    }
                    report["cases"].append(
                        {
                            "tokens": n,
                            "rows": rows,
                            "r0": r0,
                            "heads": heads,
                            "bias_stride": stride,
                            "transposed": transposed,
                            "mask": mask_kind,
                            "comparisons": comparisons,
                            "memory": memory,
                            "chunk_boundary": n == 257,
                            "passed": all(value["passed"] for value in comparisons.values()),
                        }
                    )
        report["equivalent"] = len(report["cases"]) == report["expected_cases"] and all(
            row["passed"] for row in report["cases"]
        )
        report["status"] = "completed" if report["equivalent"] else "rejected_numerically"
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save(output / "result.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    with torch.inference_mode():
        main(Path(parser.parse_args().output))
