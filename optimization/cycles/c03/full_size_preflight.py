"""CPU-only byte inventories for the pinned N1434 native-stack feasibility review."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

CAPTURE_SHA = "f22f07e7b879679f2bf7d4ff8661854fbca139ea91231dcb34f61cde2f5d8b47"
HEADERS = {
    "common.cuh": "a0fb31ba1b8b68f63ba139ca4bc135a92f66895c8b0bcf535144a95fb6134b65",
    "pairtrack.cuh": "3786ea9c6c3339ff19e73e9e67c789035cf734025a2ce639f546ec12adff85c3",
    "trunk.cuh": "cd5f3ecf428e36def1288db34153c273f413facd78f52f4ce407bc4a46d33437",
}


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def inventory(study: Path) -> dict[str, Any]:
    captured = json.loads((study / "export/capture.json").read_text())
    manifest = json.loads((study / "cycles/c02/prepared/weights48/stack.json").read_text())
    source = study / "cycles/c03/build_receipts/20261216T151822Z/native_source/af3/src"
    checks = [
        captured["s_shape"] == [1434, 384],
        captured["z_shape"] == [1434, 1434, 128],
        captured["s_dtype"] == captured["z_dtype"] == "torch.bfloat16",
        manifest["block_count"] == 48,
        manifest["execution_test"] is False,
        manifest["files"]["model.bin"]["bytes"] == 589602816,
        digest(study / "export/capture.pt") == CAPTURE_SHA,
        all(digest(source / name) == expected for name, expected in HEADERS.items()),
    ]
    if not all(checks):
        raise ValueError("Pinned capture, export receipt or source does not match this review")
    n, c, cs, heads = 1434, 128, 384, 16
    pairs, padded, chunk, gib = n * n, (n + 7) // 8 * 8, 64 << 20, 1 << 30
    z = pairs * c * 4
    single, masks, weights = n * cs * 4, (pairs + n) * 4, 589602816
    plane = padded * padded * c * 4
    tri = 3 * plane + z + 4 * chunk * 4
    block_rows = (chunk // c) // padded // 8 * 8
    fixed = plane + (chunk // (4 * c)) * (4 + 5 * c * 4)
    blocked = fixed + 2 * block_rows * padded * c * 4
    mixed_tri = 2 * plane
    st32 = 4 * pairs * heads * 4 + z + 6 * single
    st16 = pairs * heads * 10 + 3 * single
    tr16 = n * (cs + 3 * 4 * cs) * 2
    grid16 = pairs * 16 * 4 + 4 * n * padded * 2
    grid16 += (256 * n + 128) * 4 * c * 2 + 256 * n * c * 2
    mixed_base = z + weights + weights // 2 + mixed_tri + 2 * single + masks
    values = {
        "pair_fp32": z,
        "pair_bf16": z // 2,
        "single_fp32": single,
        "masks": masks,
        "weights_fp32_48": weights,
        "mixed_weight_mirror": weights // 2,
        "shortpair_room_required": 18 * z,
        "strict_harness_base_lower_bound": 4 * (z + single) + masks + 2 * weights,
        "strict_harness_validation_lower_bound": 7 * (z + single) + masks + 2 * weights,
        "strict_whole_triangle_scratch_min": tri,
        "strict_native_whole_lower_bound": z + single + masks + weights + tri,
        "whole_triangle_lever_request": 5 * plane // 2,
        "strict_blocked_triangle_initial_width": blocked,
        "strict_blocked_triangle_width1024": fixed + 2 * 1024 * padded * c * 4,
        "mixed_whole_triangle": mixed_tri,
        "mixed_blocked_triangle_initial_width": plane // 2 + 3 * block_rows * padded * c * 2,
        "mixed_blocked_triangle_width1024": plane // 2 + 3 * 1024 * padded * c * 2,
        "strict_transition_chunk": 65536 * (c + 3 * 4 * c) * 4,
        "strict_transition_whole_request": pairs * (c + 3 * 4 * c) * 4,
        "mixed_grid_rows256": grid16,
        "strict_single_scratch": st32,
        "mixed_single_scratch": st16,
        "proposed_strict_blocked_reused_stage_inventory": z
        + z // 2
        + weights
        + blocked
        + 2 * single
        + masks,
        "proposed_mixed_warmed_grid_inventory": mixed_base + st16 + tr16 + grid16,
    }
    for rows in (91, 256):
        values[f"strict_grid_rows{rows}"] = (
            pairs * 4 * 4 + chunk * 4 + 4 * n * padded * 4 + rows * n * c * 4 * 8 + 128 * 4 * c * 4
        )
    return {
        "scope": "CPU arithmetic only; named branch inventories, not measured peaks or fit proof",
        "tokens": n,
        "padded_tokens": padded,
        "initial_triangle_block_rows": block_rows,
        "capture_sha256": CAPTURE_SHA,
        "header_sha256": HEADERS,
        "weights_file_verification": "Existing export receipt only; model.bin is not read",
        "budget_gib": 5,
        "omitted": ["derived weights", "CUDA/cuBLAS context and workspaces", "allocator pools"],
        "allocations": {key: {"bytes": value, "gib": value / gib} for key, value in values.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path(__file__).resolve().parents[2])
    print(json.dumps(inventory(parser.parse_args().study), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
