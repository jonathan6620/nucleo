"""Strict ctypes owner for the experimental uncached FP32 denoiser seam.

This module does not patch Nucleo or implement a sampler. Callers supply already
FP32, contiguous resident inputs and preallocated outputs. No implicit cast,
feature regeneration, device transfer, RNG use or fallback occurs here.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import importlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from flat_layout import AtomLayout, make_layout
from numpy.typing import NDArray

PAYLOAD_SHA = "19863ff1d6db118e8616486e048efaa2654045cf19ce2ed0da43cfd980688e3b"
INDEX_SHA = "9f796111be58fbaf815612b70bd232667c9ed3623cdd73b5d4aa8aadb58a6f52"
PAYLOAD_BYTES = 813031748
FEATURES = (
    "s_inputs",
    "s_trunk",
    "z_trunk",
    "relp",
    "ref_pos",
    "ref_charge",
    "ref_mask",
    "ref_element",
    "ref_name",
    "d_lm",
    "v_lm",
    "pad_mask",
)
STATS = (
    "abi_version",
    "ready",
    "bound",
    "warmed",
    "generation",
    "tokens",
    "atoms",
    "bind_calls",
    "warm_calls",
    "step_calls",
    "preparation_calls",
    "mem_generation",
    "scratch_releases",
    "scratch_bytes",
    "scratch_count",
    "canonical_payload_bytes",
    "device_weight_bytes",
    "derived_weight_bytes",
    "wf_count",
    "wh_count",
    "wlen_count",
    "pointer_fingerprint",
)


class Config(ct.Structure):
    _fields_ = [
        (x, ct.c_uint32)
        for x in (
            "abi_version",
            "tf32",
            "samples",
            "use_conditioning",
            "shared_cache",
            "atom_template_both",
            "inference_dropout",
            "fp32",
        )
    ]


class TensorView(ct.Structure):
    _fields_ = [("data", ct.c_void_p), ("elements", ct.c_uint64)]


class FeatureView(ct.Structure):
    _fields_ = [
        ("abi_version", ct.c_uint32),
        ("tokens", ct.c_int32),
        ("atoms", ct.c_int32),
        ("reserved", ct.c_uint32),
        ("generation", ct.c_uint64),
        ("host_atom_to_token", ct.c_void_p),
        ("host_atom_to_slot", ct.c_void_p),
        *[(name, TensorView) for name in FEATURES],
    ]


class WeightView(ct.Structure):
    _fields_ = [("name", ct.c_char_p), ("offset_bytes", ct.c_uint64), ("length_bytes", ct.c_uint64)]


class StatsView(ct.Structure):
    _fields_ = [(name, ct.c_uint64) for name in STATS]


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def signature(value: Any) -> tuple[Any, ...]:
    return (
        value.data_ptr(),
        tuple(value.shape),
        tuple(value.stride()),
        str(value.dtype),
        str(value.device),
        value.storage_offset(),
        value._version,
    )


class NativeDenoiser:
    """One DSO/model per fresh process; targets may be rebound with new generations.

    Use an isolated worker: retained upstream CUDA error macros may terminate it.
    destroy releases owned runtime state; re-creation in that process is unsupported.
    """

    def __init__(
        self,
        *,
        library: Path,
        build_receipt: Path,
        expected_build_sha256: str,
        weights: Path,
        index: Path,
        stream: int = 1,
    ) -> None:
        require(len(expected_build_sha256) == 64, "An independent build receipt pin is required")
        require(digest(build_receipt) == expected_build_sha256, "Build receipt changed")
        build = json.loads(build_receipt.read_text())
        require(build["schema"] == "nucleo_fp32_uncached_denoiser_build_v1", "Wrong build schema")
        require(build["status"] == "compiled", "Denoiser has not compiled successfully")
        require(digest(library) == build["library_sha256"], "Denoiser binary changed")
        require(digest(index) == INDEX_SHA, "Canonical export ledger changed")
        require(
            weights.stat().st_size == PAYLOAD_BYTES and digest(weights) == PAYLOAD_SHA,
            "Canonical weights.bin content changed",
        )
        ledger = json.loads(index.read_text())
        records = ledger["records"]
        require(
            len(records) == 737 and ledger["storage"]["sha256"] == PAYLOAD_SHA,
            "Canonical weight coverage changed",
        )
        self.torch = importlib.import_module("torch")
        require(self.torch.cuda.is_initialized(), "Initialize the intended CUDA device first")
        require(stream == 1, "First comparison admits only explicit legacy CUDA stream1")
        require(not self.torch.is_autocast_enabled("cuda"), "FP32 seam cannot run under autocast")
        self.device = self.torch.cuda.current_device()
        self.stream = stream
        self.library = ct.CDLL(str(library.resolve()), mode=ct.RTLD_LOCAL)
        self._declare()
        require(self.library.nucleo_denoiser_abi_version() == 1, "Wrong native ABI version")
        require(
            self.library.nucleo_denoiser_expected_weights_sha256().decode() == PAYLOAD_SHA,
            "Library was built for another payload",
        )
        layout = (ct.c_uint64 * 10)()
        self._call("abi_layout", layout, 10)
        expected = [
            ct.sizeof(Config),
            ct.sizeof(FeatureView),
            ct.sizeof(TensorView),
            ct.sizeof(WeightView),
            ct.sizeof(StatsView),
            FeatureView.generation.offset,
            FeatureView.host_atom_to_token.offset,
            FeatureView.s_inputs.offset,
            FeatureView.pad_mask.offset,
            len(STATS),
        ]
        require(list(layout) == expected, "Python/native ABI struct layout mismatch")
        self.context = ct.c_void_p()
        names = [record["name"].encode() for record in records]
        table = (WeightView * len(records))(
            *[
                WeightView(name, record["offset_bytes"], record["length_bytes"])
                for name, record in zip(names, records, strict=True)
            ]
        )
        tf32 = bool(self.torch.backends.cuda.matmul.allow_tf32)
        config = Config(1, int(tf32), 1, 1, 0, 0, 0, 1)
        self._call(
            "create",
            str(weights.resolve()).encode(),
            PAYLOAD_SHA.encode(),
            table,
            len(records),
            ct.byref(config),
            ct.c_void_p(stream),
            ct.byref(self.context),
        )
        self.tf32 = tf32
        self.generation = 0
        self.features: dict[str, Any] = {}
        self.tokens = self.atoms = 0
        self.warmed = False
        self.poisoned = False
        self.owners: tuple[Any, ...] = ()
        self.signatures: dict[str, tuple[Any, ...]] = {}
        self.pending: dict[int, Any] = {}

    def _declare(self) -> None:
        declarations: dict[str, tuple[Any, list[Any]]] = {
            "abi_version": (ct.c_int, []),
            "last_error": (ct.c_char_p, []),
            "expected_weights_sha256": (ct.c_char_p, []),
            "abi_layout": (ct.c_int, [ct.POINTER(ct.c_uint64), ct.c_size_t]),
            "create": (
                ct.c_int,
                [
                    ct.c_char_p,
                    ct.c_char_p,
                    ct.POINTER(WeightView),
                    ct.c_size_t,
                    ct.POINTER(Config),
                    ct.c_void_p,
                    ct.POINTER(ct.c_void_p),
                ],
            ),
            "bind": (ct.c_int, [ct.c_void_p, ct.POINTER(FeatureView), ct.c_void_p]),
            "warm": (ct.c_int, [ct.c_void_p] * 5),
            "step": (ct.c_int, [ct.c_void_p] * 5),
            "stats": (ct.c_int, [ct.c_void_p, ct.POINTER(StatsView)]),
            "view": (ct.c_int, [ct.c_void_p, ct.c_char_p, ct.POINTER(ct.c_uint64), ct.c_size_t]),
            "synchronize": (ct.c_int, [ct.c_void_p, ct.c_void_p]),
            "destroy": (ct.c_int, [ct.c_void_p]),
        }
        for name, (result, args) in declarations.items():
            function = getattr(self.library, "nucleo_denoiser_" + name)
            function.restype, function.argtypes = result, args

    def _call(self, name: str, *args: Any) -> None:
        code = getattr(self.library, "nucleo_denoiser_" + name)(*args)
        if code != 0:
            message = self.library.nucleo_denoiser_last_error()
            raise RuntimeError(
                f"Native denoiser {name} failed ({code}): "
                + (message.decode() if message else "No native error text")
            )

    def _tensor(self, value: Any, shape: tuple[int, ...]) -> TensorView:
        require(type(value) is self.torch.Tensor, "Expected an ordinary Torch tensor")
        require(
            value.device.type == "cuda" and value.device.index == self.device,
            "Expected a resident tensor on the bound CUDA device",
        )
        require(
            value.dtype == self.torch.float32 and tuple(value.shape) == shape,
            f"Expected FP32 shape {shape}; no implicit conversion is admitted",
        )
        require(
            value.is_contiguous() and not value.requires_grad,
            "Contiguous no-gradient inputs are required",
        )
        return TensorView(value.data_ptr(), value.numel())

    def bind(
        self,
        features: dict[str, Any],
        atom_to_token: NDArray[Any],
        atom_to_slot: NDArray[Any],
        *,
        tokens: int,
        generation: int,
    ) -> AtomLayout:
        require(bool(self.context.value) and not self.poisoned, "Denoiser context is unavailable")
        require(tokens in (128, 256), "Initial denoiser scope is N128/N256")
        require(
            type(generation) is int and self.generation < generation < 2**64,
            "Target generation must strictly increase",
        )
        require(set(features) == set(FEATURES), "Feature field set differs from admitted ABI")
        layout = make_layout(atom_to_token, atom_to_slot, tokens=tokens)
        require(
            np.unique(atom_to_token).size == tokens,
            "Every declared token must contain a physical atom; padded tokens are unsupported",
        )
        n, a, b = tokens, layout.atoms, layout.windows
        shapes = [
            (n, 449),
            (n, 384),
            (n, n, 128),
            (n, n, 139),
            (a, 3),
            (a,),
            (a,),
            (a, 128),
            (a, 4, 64),
            (b, 32, 128, 3),
            (b, 32, 128, 1),
            (b, 32, 128, 1),
        ]
        views = [
            self._tensor(features[name], shape)
            for name, shape in zip(FEATURES, shapes, strict=True)
        ]
        # These are derived immutable host maps; original CPU indices remain unchanged.
        token = np.array(atom_to_token, dtype=np.int32, copy=True, order="C")
        slot = np.array(atom_to_slot, dtype=np.int32, copy=True, order="C")
        token.setflags(write=False)
        slot.setflags(write=False)
        view = FeatureView(1, n, a, 0, generation, token.ctypes.data, slot.ctypes.data, *views)
        self.warmed = False
        try:
            self._call("bind", self.context, ct.byref(view), ct.c_void_p(self.stream))
        except Exception:
            self.poisoned = True
            self.owners = (*self.owners, features, token, slot, view)
            raise
        self.pending.clear()  # Successful bind synchronizes the bound native stream.
        self.generation, self.tokens, self.atoms = generation, n, a
        self.features = dict(features)
        self.signatures = {name: signature(value) for name, value in self.features.items()}
        self.owners = (token, slot, view, layout)
        self.warmed = False
        return layout

    def _call_views(self, x: Any, sigma: Any, out: Any) -> tuple[ct.c_void_p, ...]:
        require(
            bool(self.context.value) and bool(self.features) and not self.poisoned,
            "Bind a healthy target before execution",
        )
        require(self.torch.cuda.current_device() == self.device, "Current CUDA device changed")
        require(
            self.torch.cuda.current_stream(self.device).cuda_stream
            == self.torch.cuda.default_stream(self.device).cuda_stream,
            "Only the original default Torch stream is admitted for producers and consumers",
        )
        require(not self.torch.is_autocast_enabled("cuda"), "FP32 seam cannot run under autocast")
        require(
            bool(self.torch.backends.cuda.matmul.allow_tf32) == self.tf32,
            "TF32 policy changed after creation",
        )
        require(
            all(signature(value) == self.signatures[name] for name, value in self.features.items()),
            "Bound feature pointer/layout/value version changed; bind a new generation",
        )
        views = [
            self._tensor(x, (self.atoms, 3)),
            self._tensor(sigma, (1,)),
            self._tensor(out, (self.atoms, 3)),
        ]
        start, end = out.data_ptr(), out.data_ptr() + out.numel() * 4
        for value in (x, sigma, *self.features.values()):
            other, other_end = value.data_ptr(), value.data_ptr() + value.numel() * 4
            require(end <= other or other_end <= start, "Output overlaps a borrowed input")
        return tuple(ct.c_void_p(view.data) for view in views)

    def warm(self, x: Any, sigma: Any, out: Any) -> None:
        pointers = self._call_views(x, sigma, out)
        self.warmed = False
        try:
            self._call("warm", self.context, *pointers, ct.c_void_p(self.stream))
        except Exception:
            self.poisoned = True
            raise
        self.pending.clear()  # Native warm synchronizes before returning.
        self.warmed = True

    def step(self, x: Any, sigma: Any, out: Any) -> None:
        require(self.warmed, "Exact-shape warmup is required")
        pointers = self._call_views(x, sigma, out)
        for value in (x, sigma, out):
            self.pending[id(value)] = value
        try:
            self._call("step", self.context, *pointers, ct.c_void_p(self.stream))
        except Exception:
            self.warmed = False
            self.poisoned = True
            raise

    def synchronize(self) -> None:
        """Drain the explicit native stream and release call owners outside timing."""
        self._call("synchronize", self.context, ct.c_void_p(self.stream))
        self.pending.clear()

    def stats(self) -> dict[str, int]:
        values = StatsView()
        self._call("stats", self.context, ct.byref(values))
        return {name: int(getattr(values, name)) for name in STATS}

    def view(self, name: str) -> tuple[int, int, int, int]:
        values = (ct.c_uint64 * 4)()
        self._call("view", self.context, name.encode(), values, 4)
        return (int(values[0]), int(values[1]), int(values[2]), int(values[3]))

    def close(self) -> None:
        require(bool(self.context.value), "Denoiser context already destroyed")
        self._call("destroy", self.context)
        self.context = ct.c_void_p()
        self.features.clear()
        self.pending.clear()
        self.owners = ()
        self.warmed = False
