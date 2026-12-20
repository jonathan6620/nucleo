"""C39 controls with one native preparation per binding and both caches warm."""

from __future__ import annotations
import ctypes as ct
import hashlib
import importlib
import json
import sys
from pathlib import Path
from typing import Any

CYCLES = Path(__file__).resolve().parents[1]
PANEL = CYCLES / "c39/export_attempt01/n128_denoiser"


def enable(native: Any) -> None:
    fn = native.library.nucleo_denoiser_enable_cache
    fn.argtypes = [ct.c_void_p, ct.c_void_p]
    fn.restype = ct.c_int
    if fn(native.context, ct.c_void_p(native.stream)) != 0:
        raise RuntimeError("Native shared cache unavailable")


def rebind(scope: dict[str, Any], base: Any) -> None:
    torch, native, report, maps, feat, x, sigma, out = (
        scope[k]
        for k in ("torch", "native", "report", "maps", "feat", "x", "sigma", "output")
    )
    # Keep C39's field names for the precision controls and compare every metric.
    reference = json.loads((PANEL / "result.json").read_text())
    base.require(
        report["panels"] == reference["panels"], "Control panel differs from C39"
    )
    prior = torch.load(
        PANEL / "original_panel_outputs.pt", map_location="cpu", weights_only=True
    )
    original = prior["native_uncached"]
    base.require(
        base.equal_bytes(original, scope["original_outputs"]["native_uncached"], torch),
        "Cache changed native output",
    )
    base.require(
        native.stats()["preparation_calls"] == 1, "Unexpected first binding count"
    )
    for generation in (2, 3):
        inputs = dict(feat, s_trunk=feat["s_trunk"] * 0.97) if generation == 2 else feat
        native.bind(
            features=inputs,
            atom_to_token=maps["atom_to_token_idx"].numpy(),
            atom_to_slot=maps["atom_to_tokatom_idx"].numpy(),
            tokens=scope["args"].tokens,
            generation=generation,
        )
        scope["reset"]("original")
        native.warm(x, sigma, out)
        out.zero_()
        native.step(x, sigma, out)
        native.synchronize()
        actual = out.unsqueeze(0).detach().cpu()
        base.require(
            torch.isfinite(actual).all().item()
            and base.equal_bytes(original, actual, torch) == (generation == 3),
            "Feature rebind/reset failed",
        )
        base.require(
            native.stats()["preparation_calls"] == generation,
            "Incorrect preparation count",
        )
    report["cache_test"] = dict(
        c39_match=True,
        changed=True,
        restored=True,
        scope="The native_uncached control key refers to the cached library in C40.",
    )


def program(source: str) -> str:
    for site, replacement in (
        (
            '            report["native_build"] = {',
            '            policy.enable(native)\n            report["native_build"] = {',
        ),
        (
            "            if not numerical_pass:",
            "            if numerical_pass:\n                policy.rebind(locals(),original)\n            if not numerical_pass:",
        ),
        (
            'if arm == "native_uncached":',
            'if arm in ("native_uncached","native_cached"):',
        ),
        (
            'measured = ("original_uncached", "native_uncached")',
            'measured = ("original_captured_cache", "native_cached")',
        ),
        (
            'stats["preparation_calls"] == 2 * stats["warm_calls"] + stats["step_calls"]',
            'stats["preparation_calls"] == stats["bind_calls"] == 3',
        ),
        (
            "Native uncached preparation was omitted or duplicated",
            "Expected one native preparation per binding",
        ),
        (
            'row["gpu_ms"]["original_uncached"] / row["gpu_ms"]["native_uncached"]',
            'row["gpu_ms"]["original_captured_cache"] / row["gpu_ms"]["native_cached"]',
        ),
        (
            "Both uncached; preparation inside each operation. Cached production denoiser ",
            "Both caches warm in matched FP32. Setup ",
        ),
    ):
        if source.count(site) != 1:
            raise ValueError(site)
        source = source.replace(site, replacement)
    return source


def main() -> int:
    path = CYCLES / "c39/compare.py"
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "fb4f56e023eb10d7207af8a91e891689352968fae5e9cfe552da4aefd0bc7eb8"
    ):
        raise ValueError(path)
    sys.path[:0] = [str(path.parent), str(CYCLES / "c38")]
    c39 = importlib.import_module("compare")
    policy: Any = importlib.import_module("policy")
    previous = policy.program
    policy.program = lambda base: program(previous(base))
    policy.enable = enable
    policy.rebind = rebind
    namespace: dict[str, Any] = dict(
        __name__="c40_worker", __file__=__file__, flat_mean=c39.flat_mean
    )
    exec(compile(c39.program(), str(path), "exec", dont_inherit=True), namespace)
    return int(namespace["main"]())


if __name__ == "__main__":
    raise SystemExit(main())
