"""Small CUDA readiness check; not a Nucleo equivalence or speed benchmark."""
from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch


def main() -> None:
    report: dict[str, Any] = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "host": platform.node(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "scope": "FP32/BF16 device readiness only; no Nucleo timing or equivalence claim",
    }
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.backends.cuda.matmul.allow_tf32 = False
    report["gpu"] = torch.cuda.get_device_name(0)
    report["compute_capability"] = torch.cuda.get_device_capability(0)
    report["bf16_supported"] = torch.cuda.is_bf16_supported()
    checks = {}
    for dtype in [torch.float32, torch.bfloat16]:
        matrix = torch.ones((256, 256), device="cuda", dtype=dtype)
        result = matrix @ matrix
        torch.cuda.synchronize()
        checks[str(dtype)] = {
            "finite": bool(torch.isfinite(result).all()),
            "expected_256_everywhere": bool((result == 256).all()),
        }
    report["checks"] = checks
    report["ready"] = all(v["finite"] and v["expected_256_everywhere"] for v in checks.values())
    report["free_bytes"], report["total_bytes"] = torch.cuda.mem_get_info()
    output = Path(__file__).with_name("readiness.json")
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    if not report["ready"]:
        raise RuntimeError("GPU readiness check failed")


if __name__ == "__main__":
    main()
