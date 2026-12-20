"""Skip the output assembly for a single attention chunk on C33's two crops."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

WORKER = Path(__file__).resolve().parents[1] / "c32/compare_stack.py"
PIN = "8454943dc6f4a05f61a0589c9730d0697ac2a29c1cf6d891eee25d4f05ddd729"


def program() -> str:
    raw = WORKER.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise RuntimeError("C33 harness changed")
    source = raw.decode()
    start = source.index("        def hybrid_step(")
    end = source.index("        def candidate_passed(", start)
    step = source[start:end]
    # Only the candidate calls are eligible. The saved original prefix and
    # the timed reference must keep their original 256-row chunking.
    if step.count("chunk_size=256,") != 2:
        raise RuntimeError("Expected exactly two attention calls per block")
    step = step.replace("chunk_size=256,", "chunk_size=None,")
    source = source[:start] + step + source[end:]
    return source.replace(
        '"schema": "nucleo_c32_bf16_stack_v1",',
        '"schema": "nucleo_c36_attention_v1", "worker_pin": PIN, "attention_chunk_size": None,',
    ).replace(
        "args = parser.parse_args()",
        """args = parser.parse_args()
    require(args.variant == "view" and args.tokens in (128,256), "Single-chunk crop only")""",
    )


def main() -> int:
    namespace: dict[str, Any] = dict(
        __name__="c36_comparison", __file__=__file__, PIN=PIN
    )
    exec(compile(program(), str(WORKER), "exec", dont_inherit=True), namespace)
    return int(namespace["main"]())


if __name__ == "__main__":
    raise SystemExit(main())
