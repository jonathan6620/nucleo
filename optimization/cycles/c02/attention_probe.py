"""Independent attention semantics checks, including masks and partial tiles."""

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
        torch.set_num_threads(4)
        native = NativeStack(ROOT / "stack_stage.so", BASE / "prepared/weights")
        generator = torch.Generator(device="cuda").manual_seed(2702)
        for n in (1, 33, 129):
            rows, r0, heads = (1, 0, 4) if n == 1 else (3, 2, 4)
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
                    values = []
                    for candidate in (0, 1):
                        observed = torch.empty_like(reference)
                        native.check(
                            native.lib.native_attention_probe(
                                raw.data_ptr(),
                                bias.data_ptr(),
                                0 if mask_kind == "none" else mask.data_ptr(),
                                observed.data_ptr(),
                                n,
                                heads,
                                stride,
                                r0,
                                rows,
                                int(transposed),
                                scale,
                                candidate,
                                1,
                            )
                        )
                        torch.cuda.synchronize()
                        values.append(observed)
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
                            "bias_stride": stride,
                            "transposed": transposed,
                            "mask": mask_kind,
                            "comparisons": comparisons,
                            "passed": all(value["passed"] for value in comparisons.values()),
                        }
                    )
        report["equivalent"] = all(row["passed"] for row in report["cases"])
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
