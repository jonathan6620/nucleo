"""Test an explicit GPU index for the C38 deterministic scatter, including map creation."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any

C38 = Path(__file__).resolve().parents[1] / "c38"
WORKER = "3fc4a943a324427a1927cf0e1461b908fec011ab6884bf6ed0a092d7938eaeb2"


def flat_mean(
    torch: Any, *, src: Any, index: Any, dim: int, dim_size: int, reduce: str
) -> Any:
    """One sample, token index per atom, average all channels independently."""
    if (
        src.ndim != 3
        or src.shape[0] != 1
        or index.ndim != 1
        or index.numel() != src.shape[1]
        or dim != -2
        or not isinstance(dim_size, int)
        or dim_size <= 0
        or reduce != "mean"
        or src.device != index.device
        or src.dtype != torch.float32
        or index.dtype != torch.int64
        or not torch.are_deterministic_algorithms_enabled()
    ):
        raise ValueError("Unsupported deterministic scatter input")
    width = src.shape[-1]
    columns = torch.arange(width, device=src.device, dtype=index.dtype)
    # Give the same flattened destination keys directly to the 1-D reduction.
    # No CPU size/stride arrays and no retained per-target index cache.
    keys = (index[:, None] * width + columns).reshape(-1)
    sums = src.new_zeros(dim_size * width).scatter_add_(0, keys, src.reshape(-1))
    counts = src.new_zeros(dim_size).scatter_add_(0, index, src.new_ones(index.shape))
    return sums.view(1, dim_size, width).div_(counts.clamp_min_(1).view(1, dim_size, 1))


def program() -> str:
    raw = (C38 / "compare.py").read_bytes()
    if hashlib.sha256(raw).hexdigest() != WORKER:
        raise ValueError("C38 worker changed")
    source = raw.decode()
    site = """                    torch.use_deterministic_algorithms(True)
                    return scatter(**kwargs)"""
    assert source.count(site) == 1
    # After both original replays and all change/precision controls, use the
    # checked flat route alone in the warmups, separate trace and timing pairs.
    return source.replace(
        site,
        """                    torch.use_deterministic_algorithms(True)
                    value = flat_mean(torch, **kwargs)
                    if len(calls)<=20:
                        expected = scatter(**kwargs)
                        same = original.equal_bytes(expected, value, torch)
                        report.setdefault("flat_checks",[]).append(same)
                        original.require(same, "Flat scatter changed a value")
                    return value""",
    )


def main() -> int:
    sys.path.insert(0, str(C38))
    namespace: dict[str, Any] = dict(
        __name__="c39_worker", __file__=__file__, flat_mean=flat_mean
    )
    exec(
        compile(program(), str(C38 / "compare.py"), "exec", dont_inherit=True),
        namespace,
    )
    return int(namespace["main"]())


if __name__ == "__main__":
    raise SystemExit(main())
