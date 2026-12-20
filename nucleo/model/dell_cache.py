"""Opt-in cache for one inference sampler call on the 6 GB Dell.

The sampler keeps pair_z, the atom conditioning and s_trunk fixed. Only
the noisy coordinates and noise level change between steps. The model owns
no persistent cache, so reusing it for a new target cannot reuse old tensors.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

# One conditioned atom pair and single representation, six local attention
# biases and 24 token biases cost under 96 MiB at the admitted shape.
_MIN_FREE = (1024 + 256) * 1024**2
active_cache: ContextVar[dict[object, Any] | None] = ContextVar(
    "nucleo_dell_cache", default=None
)


def eligible(inputs: dict[str, Any], torch: Any) -> bool:
    net = inputs.get("denoise_net")
    pair = inputs.get("pair_z")
    features = inputs.get("input_feature_dict", {})
    atoms = features.get("atom_to_token_idx")
    if (
        torch.is_grad_enabled()
        or net is None
        or getattr(net, "training", True)
        or inputs.get("N_sample") != 1
        or not inputs.get("enable_efficient_fusion")
        or not inputs.get("inplace_safe")
        or inputs.get("p_lm") is None
        or inputs.get("c_l") is None
        or pair is None
        or not pair.is_cuda
        or tuple(pair.shape) != (128, 128, 128)
        or atoms is None
        or atoms.ndim != 1
        or not 0 < atoms.numel() <= 2816
        or features.get("atom_template_d_lm") is not None
    ):
        return False
    token = net.diffusion_transformer
    if (token.n_blocks, token.n_heads) != (24, 16):
        return False
    for component in (net.atom_attention_encoder, net.atom_attention_decoder):
        block = component.atom_transformer
        if (block.n_blocks, block.n_heads, block.n_queries, block.n_keys) != (
            3,
            4,
            32,
            128,
        ):
            return False
    cuda = torch.cuda
    device = pair.device
    if "RTX 4050" not in cuda.get_device_name(device):
        return False
    free = cuda.mem_get_info(device)[0]
    # Loading the checkpoint can leave several GiB of unused allocator blocks.
    # Release them once if necessary, then check actual driver headroom.
    if (
        free < _MIN_FREE
        and cuda.memory_reserved(device) - cuda.memory_allocated(device)
        >= _MIN_FREE - free
    ):
        with cuda.device(device):
            cuda.empty_cache()
        free = cuda.mem_get_info(device)[0]
    return bool(free >= _MIN_FREE)


@contextmanager
def sampling_cache(inputs: dict[str, Any], *, enabled: bool) -> Iterator[None]:
    cache: dict[object, Any] | None = None
    if enabled and os.getenv("NUCLEO_DELL_CACHE") == "1":
        import torch

        if eligible(inputs, torch):
            cache = {}
    token = active_cache.set(cache)
    try:
        yield
    finally:
        active_cache.reset(token)
        if cache is not None:
            cache.clear()
