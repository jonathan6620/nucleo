"""Native-library compatibility only; synthetic input, no scientific speed claim."""

from __future__ import annotations

import ctypes
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent


def main() -> None:
    hashes = json.loads((ROOT / "native_inputs.json").read_text())
    for name, expected in hashes.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError("Native input hash mismatch: " + name)
    torch.cuda.init()
    torch.cuda.set_stream(torch.cuda.default_stream())
    if torch.cuda.mem_get_info()[0] < 2 * 2**30:
        raise RuntimeError("Insufficient headroom for the bounded local probe")
    lib = ctypes.CDLL(str(ROOT / "native/native_stage.so"))
    lib.native_init.argtypes = [ctypes.c_char_p, ctypes.c_void_p]
    lib.native_init.restype = None
    lib.native_run.argtypes = (
        [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    )
    lib.native_run.restype = None
    lib.native_scratch_bytes.restype = ctypes.c_size_t
    lib.native_short_pair.argtypes = [ctypes.c_int]
    lib.native_short_pair.restype = ctypes.c_int
    ctypes.c_bool.in_dll(lib, "MASK_ALL_ONES").value = True
    ctypes.c_double.in_dll(lib, "SHORT_PAIR_TIMES").value = 18
    lib.native_init(str(ROOT / "native/weights").encode(), 1)
    rows = []
    n = 128
    with torch.inference_mode():
        for fast in [False, True]:
            pair_dtype = torch.bfloat16 if fast else torch.float32
            pair = torch.arange(n * n * 128, device="cuda", dtype=torch.float32)
            pair = (pair.remainder(31) / 32).reshape(n, n, 128).to(pair_dtype)
            single = torch.arange(n * 384, device="cuda", dtype=torch.float32)
            single = (single.remainder(17) / 32).reshape(n, 384)
            mask = torch.ones(n, n, device="cuda")
            seq = torch.ones(n, device="cuda")
            if lib.native_short_pair(n):
                raise RuntimeError("Unexpected low-memory execution path")
            lib.native_run(
                pair.data_ptr(),
                single.data_ptr(),
                mask.data_ptr(),
                seq.data_ptr(),
                n,
                6,
                int(fast),
                0,
                1,
            )
            torch.cuda.synchronize()
            finite = bool(torch.isfinite(pair).all() and torch.isfinite(single).all())
            rows.append(
                {
                    "fast": fast,
                    "tokens": n,
                    "prefixes": 6,
                    "finite": finite,
                    "native_scratch_bytes": lib.native_scratch_bytes(),
                }
            )
            if not finite:
                raise RuntimeError("Nonfinite native probe output")
    report: dict[str, Any] = {
        "ready": True,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "inputs_sha256": hashes,
        "cases": rows,
        "scope": "Synthetic 128-token native forward smoke test; not equivalence or timing validation",
        "free_bytes_after": torch.cuda.mem_get_info()[0],
    }
    (ROOT / "native_readiness.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
