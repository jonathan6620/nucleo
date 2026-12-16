"""Export the complete trained Pairformer block, with exhaustive key accounting."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def export_block(state: dict[str, Any], directory: Path) -> dict[str, Any]:
    import torch

    directory.mkdir(exist_ok=False)
    used: set[str] = set()
    tensors: dict[str, Any] = {}
    metadata: dict[str, int] = {}

    def get(name: str) -> Any:
        used.add(name)
        return state[name].detach().float().cpu()

    def norm(dst: str, src: str, suffix: str = "") -> None:
        tensors[dst + "Scale"] = get(src + ".weight")
        tensors[dst + "Offset"] = get(src + ".bias")

    def linear(dst: str, src: str) -> None:
        tensors[dst] = get(src + ".weight").T.contiguous()

    for src, direction in [("tri_mul_out", "Outgoing"), ("tri_mul_in", "Incoming")]:
        p = "block.triangleMultiplication" + direction + "."
        norm(p + "leftNormInput", src + ".layer_norm_in")
        norm(p + "centerNorm", src + ".layer_norm_out")
        for target, a, b in [
            ("projection", "linear_a_p", "linear_b_p"),
            ("gate", "linear_a_g", "linear_b_g"),
        ]:
            a_weight = get(src + "." + a + ".weight")
            b_weight = get(src + "." + b + ".weight")
            # Native incoming is B^T A; Nucleo incoming is A^T B.
            if src == "tri_mul_in":
                a_weight, b_weight = b_weight, a_weight
            # Native triGateK consumes [a0,b0,a1,b1,...], not two channel halves.
            tensors[p + target] = (
                torch.stack([a_weight, b_weight], dim=1)
                .reshape(-1, a_weight.shape[1])
                .T.contiguous()
            )
        linear(p + "outputProjection", src + ".linear_z")
        linear(p + "gatingLinear", src + ".linear_g")
    for src, number in [("tri_att_start", 1), ("tri_att_end", 2)]:
        p = f"block.pairAttention{number}."
        metadata[p + "heads"], metadata[p + "dimension"] = 4, 32
        norm(p + "actNorm", src + ".layer_norm")
        linear(p + "pairBiasProjection", src + ".linear")
        for dst, leaf in [
            ("qProjection", "q"),
            ("kProjection", "k"),
            ("vProjection", "v"),
            ("gatingQuery", "g"),
            ("outputProjection", "o"),
        ]:
            # Grid attention stores q/k/g as (out,in), v/o as (in,out).
            if leaf in ("q", "k", "g"):
                tensors[p + dst] = get(src + ".mha.linear_" + leaf + ".weight")
            else:
                linear(p + dst, src + ".mha.linear_" + leaf)
    for src, dst in [
        ("pair_transition", "pairTransition"),
        ("single_transition", "singleTransition"),
    ]:
        p = "block." + dst + "."
        norm(p + "inputLayerNorm", src + ".layernorm1")
        tensors[p + "transition1"] = torch.cat(
            [
                get(src + ".linear_no_bias_a.weight"),
                get(src + ".linear_no_bias_b.weight"),
            ],
            0,
        ).T.contiguous()
        linear(p + "transition2", src + ".linear_no_bias")
    src = "attention_pair_bias"
    norm("block.singlePairLogitsNorm", src + ".layernorm_z")
    linear("block.singlePairLogitsProjection", src + ".linear_nobias_z")
    p = "block.singleAttention."
    metadata[p + "heads"], metadata[p + "dimension"] = 16, 24
    norm(p + "layerNorm", src + ".layernorm_a")
    for dst, leaf in [
        ("qProjection", "q"),
        ("kProjection", "k"),
        ("vProjection", "v"),
        ("gatingQuery", "g"),
        ("outputProjection", "o"),
    ]:
        linear(p + dst, src + ".attention.linear_" + leaf)
    tensors[p + "qBias"] = get(src + ".attention.linear_q.bias")
    if used != set(state):
        raise ValueError(f"Unmapped checkpoint tensors: {sorted(set(state) - used)}")
    entries = [f"m {k} {v}" for k, v in metadata.items()]
    offset = 0
    with (directory / "model.bin").open("wb") as handle:
        for name, tensor in tensors.items():
            tensor = tensor.contiguous()
            handle.write(tensor.numpy().astype("<f4").tobytes())
            entries.append(f"t {name} {offset} {tensor.numel()}")
            offset += tensor.numel()
    (directory / "model.idx").write_text("\n".join(entries) + "\n")
    return {
        "source_tensors": len(used),
        "native_tensors": len(tensors),
        "unmapped": [],
        "parameters": offset,
        "storage": "original parameters exported as float32; no quantization",
        "shape_map": {name: list(t.shape) for name, t in tensors.items()},
    }
