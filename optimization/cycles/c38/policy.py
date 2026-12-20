"""Run only the original CUDA library. Rebuild the reference cache after changing precision."""

from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path
from typing import Any

CYCLES = Path(__file__).resolve().parents[1]
ORIGINAL = CYCLES / "c34/export_attempt01/n128_denoiser/original_panel_outputs.pt"
PROBE = CYCLES / "c37/export_attempt01/n128_denoiser/result.json"


def precision(torch: Any, matmul: bool, cudnn: bool) -> None:
    torch.backends.cuda.matmul.allow_tf32 = matmul
    torch.backends.cudnn.allow_tf32 = cudnn
    if (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32) != (
        matmul,
        cudnn,
    ):
        raise RuntimeError("Requested TF32 policy was not applied")


def replay(scope: dict[str, Any], base: Any) -> None:
    torch = scope["torch"]
    precision(torch, True, True)
    try:
        output = scope["model"](**scope["uncached"]).detach().cpu()
        saved = torch.load(ORIGINAL, map_location="cpu", weights_only=True)
        base.require(
            base.equal_bytes(saved["original_uncached"], output, torch),
            "C34 original replay changed",
        )
    finally:
        precision(torch, False, False)


def configure(scope: dict[str, Any], base: Any) -> dict[str, Any]:
    torch, model, inputs, report = (
        scope[k] for k in ("torch", "model", "uncached", "report")
    )
    base.require(
        torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32,
        "Expected the C34 policy",
    )
    base.require(inputs["enable_efficient_fusion"], "Expected fused pair bias")
    replay(scope, base)
    report["precision_test"] = {
        "effective_matmul_tf32": False,
        "effective_cudnn_tf32": False,
        "cache": "Rebuilt from captured trunk after disabling both TF32 flags. Legacy original_captured_cache arm uses this rebuild.",
        "original_replay": True,
        "comparisons": {},
    }
    f = inputs["input_feature_dict"]
    pair = model.diffusion_conditioning.prepare_cache(
        f["relp"], inputs["z_trunk"], False
    )
    p, c = model.atom_attention_encoder.prepare_cache(
        f["ref_pos"],
        f["ref_charge"],
        f["ref_mask"],
        f["ref_element"],
        f["ref_atom_name_chars"],
        f["atom_to_token_idx"],
        f["d_lm"],
        f["v_lm"],
        f["pad_info"],
        "",
        pair,
        False,
        f.get("atom_template_d_lm"),
        f.get("atom_template_pair_mask_lm"),
        f.get("atom_template_inject_mode", "both"),
    )
    return dict(inputs, z_trunk=None, pair_z=pair, p_lm=p, c_l=c)


def contrasts(scope: dict[str, Any], base: Any) -> None:
    from nucleo.model.modules.transformer import AttentionPairBias

    torch, observed, inputs, report, model, support, panel = (
        scope[k]
        for k in (
            "torch",
            "observations",
            "uncached",
            "report",
            "model",
            "support",
            "panel",
        )
    )
    func = torch.nn.functional
    conv = func.conv2d
    calls = 0

    def bias_only(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        if (
            sys._getframe(1).f_code
            is not AttentionPairBias.standard_multihead_attention.__code__
        ):
            return conv(*args, **kwargs)
        calls += 1
        try:
            torch.backends.cudnn.allow_tf32 = False
            return conv(*args, **kwargs)
        finally:
            torch.backends.cudnn.allow_tf32 = True

    try:
        precision(torch, False, True)
        mixed = model(**inputs).detach().cpu()
        func.conv2d = bias_only
        isolated = model(**inputs).detach().cpu()
    finally:
        func.conv2d = conv
        precision(torch, False, False)
    full = observed["original_uncached"]
    native = observed["native_uncached"]
    reference = json.loads(PROBE.read_text())["debug"]["fp32_panels"][panel]
    row = {
        "convolutions": calls,
        "cudnn_enabled": base.error(support, mixed, native, torch),
        "isolated": base.error(support, isolated, native, torch),
        "isolated_matches_full": base.equal_bytes(isolated, full, torch),
        "cached_matches_full": base.equal_bytes(
            observed["original_captured_cache"], full, torch
        ),
        "cudnn_delta": base.error(support, full, mixed, torch),
    }
    report["precision_test"]["comparisons"][panel] = row
    base.require(
        calls == 24 and row["cached_matches_full"], "Cache or attention control changed"
    )
    base.require(
        row["cudnn_enabled"] == reference,
        "Uninstrumented library did not reproduce C37",
    )
    base.require(
        row["isolated_matches_full"],
        "Disabling only bias convolutions failed to reproduce full-precision output",
    )


def program(base: Any) -> str:
    source = inspect.getsource(base.compare)
    for site, extra in (
        (
            "            uncached = dict(entry, z_trunk=z, pair_z=None, p_lm=None, c_l=None)",
            "            entry = policy.configure(locals(), original)",
        ),
        (
            '                report["panels"].append(row)',
            "                policy.contrasts(locals(), original)",
        ),
        (
            '            report["equivalent"] = bool(numerical_pass)',
            '            policy.replay(locals(), original)\n            report["precision_test"]["restored_replay"] = True',
        ),
    ):
        if source.count(site) != 1:
            raise ValueError(site)
        source = source.replace(site, site + "\n" + extra)
    return source
