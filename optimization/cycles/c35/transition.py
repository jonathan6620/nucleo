"""Exercise in-place transition residuals in the frozen C33 view comparison."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

WORKER = Path(__file__).resolve().parents[1] / "c32/compare_stack.py"
PIN = "8454943dc6f4a05f61a0589c9730d0697ac2a29c1cf6d891eee25d4f05ddd729"


def add_transition(z: Any, layer: Any, chunks: int) -> None:
    import torch

    if (
        layer.training
        or torch.is_grad_enabled()
        or z.dtype != torch.bfloat16
        or z.shape not in ((128, 128, 128), (256, 256, 128))
        or not z.is_contiguous()
        or chunks not in (1, 8)
    ):
        raise ValueError("Expected a tested contiguous BF16 crop in inference mode")
    # Each row is independent. Consume a chunk completely before overwriting
    # those rows, avoiding both the output assembly and the subsequent copy.
    flat = z.view(-1, 128)
    for rows in (flat,) if chunks == 1 else flat.chunk(chunks, dim=0):
        y = layer.layernorm1(rows)
        a = torch.nn.functional.silu(layer.linear_no_bias_a(y), inplace=True)
        b = layer.linear_no_bias_b(y)
        del y
        b.mul_(a)
        del a
        rows.add_(layer.linear_no_bias(b))
        del b


def program() -> str:
    """Change only the candidate residual, argument parsing and provenance."""
    raw = WORKER.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise RuntimeError("C33 harness changed")
    source = raw.decode()
    for before, after in (
        (
            "z += block.pair_transition(z)",
            "add_transition(z, block.pair_transition, args.chunks)",
        ),
        (
            "args = parser.parse_args()",
            'parser.add_argument("--chunks", type=int, choices=(1,8), required=True)\n    args = parser.parse_args()\n    require(args.variant == "view", "Expected the C33 view route")',
        ),
        (
            '"schema": "nucleo_c32_bf16_stack_v1",',
            '"schema": "nucleo_c35_bf16_transition_v1", "chunks": args.chunks, "worker_pin": PIN,',
        ),
        ("original transitions and single", "direct pair residual and original single"),
    ):
        if source.count(before) != 1:
            raise ValueError(f"Unexpected C33 site {before}")
        source = source.replace(before, after)
    return source


def main() -> int:
    namespace: dict[str, Any] = dict(
        __name__="c35_comparison",
        __file__=__file__,
        add_transition=add_transition,
        PIN=PIN,
    )
    exec(compile(program(), str(WORKER), "exec", dont_inherit=True), namespace)
    return int(namespace["main"]())


if __name__ == "__main__":
    raise SystemExit(main())
