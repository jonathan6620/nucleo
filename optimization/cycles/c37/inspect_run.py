"""Trace the N128 mismatch without using any instrumented call for timing."""

from __future__ import annotations

import ctypes as ct
from pathlib import Path
from typing import Any

C34 = Path(__file__).resolve().parents[1] / "c34/export_attempt01/n128_denoiser"
COND = "diffusion_conditioning."
PROJECTIONS = {
    "relpe": "pair.relative",
    "layernorm_z": "pair.normalized",
    "linear_no_bias_z": "pair.projected",
    "layernorm_s": "single.normalized",
    "linear_no_bias_s": "single.projected",
    "fourier_embedding": "noise.fourier",
    "linear_no_bias_n": "noise.projected",
}
ATOMS = (
    "atom.cond",
    "atom.skip",
    "diffusion.encoder.blocks.",
    "diffusion.decoder.blocks.",
)


class Trace:
    def __init__(self, native: Any, torch: Any) -> None:
        self.torch = torch
        lib = native.library
        self.reset = lib.nucleo_denoiser_trace_reset
        self.reset.argtypes = [ct.c_int, ct.c_int]
        self.reset.restype = None
        self.copy = lib.nucleo_denoiser_trace_read
        self.control = lib.nucleo_denoiser_trace_control
        for f in (self.copy, self.control):
            f.argtypes = [ct.c_char_p, ct.c_void_p, ct.c_size_t]
        self.copy.restype = ct.c_size_t
        self.control.restype = ct.c_int

    def read(self, key: str) -> Any:
        count = self.copy(key.encode(), None, 0)
        if not 0 < count <= 1 << 24:
            raise ValueError("Missing native boundary " + key)
        x = self.torch.empty(count, dtype=self.torch.float32, device="cpu")
        if self.copy(key.encode(), x.data_ptr(), count) != count:
            raise ValueError(key)
        return x

    def inject(self, key: str, value: Any) -> None:
        src = value.detach().cpu().float().contiguous().view(-1)
        if key.startswith(ATOMS):
            if src.numel() != 2745 * 128:
                raise ValueError("Atom shape")
            padded = self.torch.zeros(2752 * 128, dtype=self.torch.float32)
            padded[: src.numel()] = src
            src = padded
        if self.control(key.encode(), src.data_ptr(), src.numel()):
            raise ValueError(key)


def reference(
    model: Any, inputs: dict[str, Any], torch: Any
) -> tuple[Any, dict[str, Any]]:
    captured: dict[str, Any] = {}
    handles = []

    def hook(key: str, index: int | None = None) -> Any:
        def collect(_module: Any, _args: Any, out: Any) -> None:
            value = out if index is None else out[index]
            if key in captured:
                raise ValueError("Duplicate " + key)
            captured[key] = value.detach().cpu().clone()

        return collect

    for name, mod in model.named_modules():
        if name.startswith(COND) and name[len(COND) :] in PROJECTIONS:
            handles.append(
                mod.register_forward_hook(hook(PROJECTIONS[name[len(COND) :]]))
            )
        if name == "diffusion_conditioning":
            for i, key in enumerate(("single.final", "pair")):
                handles.append(mod.register_forward_hook(hook(key, i)))
        if name == "atom_attention_encoder":
            for i, key in enumerate(
                ("token_base", "atom.skip", "atom.cond", "atom.pair")
            ):
                handles.append(mod.register_forward_hook(hook(key, i)))
        if name in (
            "linear_no_bias_s",
            "diffusion_transformer",
            "layernorm_a",
            "atom_attention_decoder",
        ):
            key = {
                "linear_no_bias_s": "single.embedding",
                "diffusion_transformer": "tokens.output",
                "layernorm_a": "tokens.norm",
                "atom_attention_decoder": "update",
            }[name]
            handles.append(mod.register_forward_hook(hook(key)))
        if type(mod).__name__ == "DiffusionTransformerBlock":
            index = int(name.split(".")[-1])
            if name.startswith("diffusion_transformer.") and index < 23:
                handles.append(
                    mod.register_forward_hook(hook(f"tokens.in{index + 1}", 0))
                )
            elif name.startswith("atom_attention_") and index < 2:
                part = "encoder" if "encoder" in name else "decoder"
                handles.append(
                    mod.register_forward_hook(
                        hook(f"diffusion.{part}.blocks.{index + 1}.input", 0)
                    )
                )
    try:
        plain = model(**inputs).detach().cpu()
    finally:
        for handle in handles:
            handle.remove()
    captured["tokens.input"] = captured.pop("token_base") + captured["single.embedding"]
    captured["scaled"] = (
        (
            inputs["x_noisy"]
            / torch.sqrt(model.sigma_data**2 + inputs["t_hat_noise_level"] ** 2)[
                ..., None, None
            ]
        )
        .detach()
        .cpu()
    )
    return plain, captured


def investigate(scope: dict[str, Any], source: Any) -> None:
    (
        torch,
        native,
        model,
        inputs,
        support,
        layout,
        guard,
        reset,
        dispatch,
        report,
        args,
        outputs,
    ) = (
        scope[k]
        for k in (
            "torch",
            "native",
            "model",
            "uncached",
            "support",
            "layout",
            "guard",
            "reset",
            "dispatch",
            "report",
            "args",
            "original_outputs",
        )
    )
    require = source.require
    trace = Trace(native, torch)
    require(
        torch.backends.cuda.matmul.allow_tf32 and native.tf32,
        "Expected C34 TF32 policy",
    )
    gold = torch.load(
        C34 / "original_panel_outputs.pt", map_location="cpu", weights_only=True
    )
    diag: dict[str, Any] = {
        "timing": False,
        "c34_replay": all(
            source.equal_bytes(outputs[k], v, torch) for k, v in gold.items()
        ),
        "precision": {},
    }
    report["debug"] = diag
    require(diag["c34_replay"], "Probe build failed to replay the C34 endpoints")
    dense = torch.tensor(layout.flat_to_dense.copy(), dtype=torch.long)

    def run_native() -> Any:
        value = dispatch("native_uncached").detach().cpu()
        native.synchronize()
        guard.check()
        return value

    def original(tf32: bool, watch: bool = False) -> tuple[Any, dict[str, Any]]:
        try:
            torch.backends.cuda.matmul.allow_tf32 = tf32
            if watch:
                return reference(model, inputs, torch)
            return dispatch("original_uncached").detach().cpu(), {}
        finally:
            torch.backends.cuda.matmul.allow_tf32 = True

    def measure(a: Any, b: Any) -> dict[str, Any]:
        require(
            a.shape == b.shape and a.dtype == b.dtype, "Boundary type/shape mismatch"
        )
        return dict(source.error(support, a.contiguous(), b.contiguous(), torch))

    def at(key: str, expected: Any) -> Any:
        y = trace.read(key)
        if key.startswith(ATOMS):
            require(y.numel() == 2752 * 128 and expected.numel() == 2745 * 128, key)
            y = y[: expected.numel()]
        elif key in ("scaled", "update"):
            y = y.view(128 * 24, 3)[dense]
        return y.view_as(expected)

    def persist() -> None:
        source.save(args.output / "result.json", report)

    def baseline(tf32: bool) -> tuple[Any, Any, dict[str, Any]]:
        reset("original")
        plain, _ = original(tf32)
        seen, snap = original(tf32, True)
        trace.reset(False, tf32)
        regular = run_native()
        trace.reset(True, tf32)
        viewed = run_native()
        controls = {
            "original": source.equal_bytes(plain, seen, torch),
            "native": source.equal_bytes(regular, viewed, torch),
        }
        require(all(controls.values()), "Observation changed output")
        if tf32:
            require(
                source.equal_bytes(plain, gold["original_uncached"], torch)
                and source.equal_bytes(regular, gold["native_uncached"], torch),
                "Replays changed",
            )
        row = {
            "observation": controls,
            "endpoint": measure(plain, regular),
            "boundaries": {},
        }
        diag["precision"][str(tf32)] = row
        persist()
        for key, value in snap.items():
            row["boundaries"][key] = measure(value, at(key, value))
        persist()
        return plain, regular, snap

    try:
        plain, regular, snap = baseline(True)
        diag["substitutions"] = {}
        # Restore reference values to isolate the contribution of upstream
        # drift. Intermediate substitutions are diagnostics, never candidates.
        experiments = {
            "pair_norm": ["pair.normalized"],
            "pair": ["pair"],
            "single": ["single.final"],
            "conditioning": ["pair", "single.final"],
            "atom_inputs": ["atom.cond", "atom.pair"],
            "token_input": ["tokens.input"],
            "token_context": ["tokens.input", "single.final", "pair"],
            "token_output": ["tokens.norm"],
            "decoder_inputs": ["tokens.norm", "atom.skip", "atom.cond", "atom.pair"],
        }
        for name, keys in experiments.items():
            trace.reset(True, True)
            # The padded positions have no corresponding original activations.
            # Keep those seven rows zero in both skip and condition controls.
            for key in keys:
                trace.inject(key, snap[key])
            current = run_native()
            diag["substitutions"][name] = {
                "restored": keys,
                "endpoint": measure(plain, current),
                "downstream": {
                    k: measure(snap[k], at(k, snap[k]))
                    for k in (
                        "pair",
                        "atom.skip",
                        "tokens.input",
                        "tokens.output",
                        "update",
                    )
                    if k not in keys
                },
            }
        persist()
        full, native_full, _ = baseline(False)
        diag["original_policy_delta"] = measure(plain, full)
        diag["native_policy_delta"] = measure(regular, native_full)
        diag["fp32_panels"] = {"original": measure(full, native_full)}
        trace.reset(False, False)
        for panel in ("changed_coordinates", "changed_sigma", "original_reset"):
            reset(panel)
            value, _ = original(False)
            trial = run_native()
            expected = panel == "original_reset"
            require(
                source.equal_bytes(value, full, torch) == expected
                and source.equal_bytes(trial, native_full, torch) == expected,
                "FP32 change/reset mismatch",
            )
            diag["fp32_panels"][panel] = measure(value, trial)
        trace.reset(False, True)
        reset("original")
        diag["restored"] = source.equal_bytes(regular, run_native(), torch)
        require(diag["restored"], "Native state was not restored")
        persist()
    finally:
        trace.reset(False, True)
