"""C08: instance-local, inference-only caches for pinned Pairformer weights.

No tensor activations, class methods, module globals, or model parameters are
replaced. Preparation performs the original weight operations before timing.
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import textwrap
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MethodType, TracebackType
from typing import Any

SOURCE_PINS = {
    "nucleo.model.modules.pairformer": (
        "e29d78e40d624488a266cecdb896aa7d01a8f414cafbaac6e27ba4455abdf544"
    ),
    "nucleo.model.triangular.triangular": (
        "2744d0beec418c3fc65891773e461250b9c698211d870acd20e936fb2e3c5486"
    ),
    "nucleo.model.triangular.layers": (
        "8db44607de20e2ab9a8a01cd8a6f4a76a6bf46c20d83176875fe2dd27f25b171"
    ),
    "nucleo.model.layer_norm.layer_norm": (
        "ec749e68f172d196c2bf0e79e61f58b6dc08632e85241176daf708b956cc2e13"
    ),
}
FUNCTION_PINS = {
    "FusedLayerNorm.forward": "d2c052e3d9a7a965d30e4a4c69004de327d9b3b0ac2e9294adda8b19a653a703",
    "FusedLayerNormAffineFunction.forward": (
        "c28d01ff49bb13ead833fb9d8272634478d0c7d4c363a29756d625cb446b1c93"
    ),
    "TriangleMultiplicativeUpdate.forward": (
        "351bb28078ca8930b207d11a24e85d6217add6cb22dd28fd88bbac6621836e3b"
    ),
}

Signature = tuple[object, ...] | None
CacheKey = tuple[int, str, str]


class CacheInvalidated(RuntimeError):
    """Prepare the cache explicitly outside measured execution before retrying."""


def _signature(tensor: Any) -> Signature:
    if tensor is None:
        return None
    try:
        version = int(tensor._version)
    except RuntimeError as error:
        raise CacheInvalidated(
            "Parameters must have version counters; create/load/move modules "
            "outside torch.inference_mode(), then use torch.no_grad()."
        ) from error
    return (
        id(tensor),
        int(tensor.data_ptr()),
        version,
        str(tensor.device),
        str(tensor.dtype),
        tuple(tensor.shape),
        tuple(tensor.stride()),
    )


def _source(function: Callable[..., Any], name: str) -> str:
    raw = inspect.getsource(function)
    actual = hashlib.sha256(raw.encode()).hexdigest()
    if actual != FUNCTION_PINS[name]:
        raise RuntimeError(f"C08 source mismatch for {name}: {actual}")
    return raw


def _clone(
    function: Callable[..., Any],
    name: str,
    replacements: dict[str, str],
    helpers: dict[str, Callable[..., Any]],
) -> Callable[..., Any]:
    source = _source(function, name)
    for before, after in replacements.items():
        if source.count(before) != 1:
            raise RuntimeError(f"C08 expected one exact weight expression in {name}")
        source = source.replace(before, after, 1)
    namespace = dict(function.__globals__)
    if set(helpers) & namespace.keys():
        raise RuntimeError("C08 helper name collides with original globals")
    namespace.update(helpers)
    exec(
        compile(textwrap.dedent(source), function.__code__.co_filename, "exec", dont_inherit=True),
        namespace,
        namespace,
    )
    return namespace[function.__name__]  # type: ignore[no-any-return]


@dataclass(frozen=True)
class _Spec:
    key: CacheKey
    label: str
    module: Any
    attributes: tuple[str, ...]
    dtype: Any

    def sources(self) -> tuple[Any, ...]:
        values = []
        for attribute in self.attributes:
            value = self.module
            for part in attribute.split("."):
                value = getattr(value, part)
            values.append(value)
        return tuple(values)


@dataclass(frozen=True)
class _Entry:
    sources: tuple[Any, ...]
    signatures: tuple[Signature, ...]
    value: Any
    value_signature: Signature


@dataclass(frozen=True)
class _Binding:
    module: Any
    had_own_forward: bool
    own_forward: Any
    installed: Any


class ParameterCache:
    """Cache only invariant weight operations for the supplied Pairformer blocks.

    Construct/load/move ordinary versioned modules first. Within this context,
    call prepare() before any eval/no-grad CUDA forward. A stale or missing
    entry raises instead of allocating or rebuilding in the hot path.
    """

    def __init__(self, blocks: Sequence[Any], dtypes: Sequence[Any] | None = None) -> None:
        if not blocks or len({id(block) for block in blocks}) != len(blocks):
            raise ValueError("Supply a nonempty sequence of distinct Pairformer blocks")
        self.blocks = tuple(blocks)
        self._requested_dtypes = None if dtypes is None else tuple(dtypes)
        self._torch: Any = None
        self._active = False
        self._prepared = False
        self._generation = 0
        self._specs: dict[CacheKey, _Spec] = {}
        self._entries: dict[CacheKey, _Entry] = {}
        self._bindings: list[_Binding] = []

    def __enter__(self) -> ParameterCache:
        if self._active:
            raise RuntimeError("ParameterCache contexts cannot be nested or reentered")
        self._torch = importlib.import_module("torch")
        modules = {name: importlib.import_module(name) for name in SOURCE_PINS}
        for name, module in modules.items():
            if module.__file__ is None:
                raise RuntimeError(f"C08 requires a source file for {name}")
            actual = hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
            if actual != SOURCE_PINS[name]:
                raise RuntimeError(f"C08 module source mismatch for {name}: {actual}")
        layer_norm = modules["nucleo.model.layer_norm.layer_norm"]
        triangle = modules["nucleo.model.triangular.triangular"]
        pairformer = modules["nucleo.model.modules.pairformer"]
        _source(
            layer_norm.FusedLayerNormAffineFunction.forward, "FusedLayerNormAffineFunction.forward"
        )
        ln_forward = _clone(
            layer_norm.FusedLayerNorm.forward,
            "FusedLayerNorm.forward",
            {
                (
                    "FusedLayerNormAffineFunction.apply(input, self.weight, self.bias, "
                    "self.normalized_shape, self.eps)"
                ): (
                    'FusedLayerNormAffineFunction.apply(input, _c08_affine(self, "weight", '
                    'input.dtype), _c08_affine(self, "bias", input.dtype), '
                    "self.normalized_shape, self.eps)"
                ),
            },
            {"_c08_affine": self._affine},
        )
        tri_forward = _clone(
            triangle.TriangleMultiplicativeUpdate.forward,
            "TriangleMultiplicativeUpdate.forward",
            {
                "torch.cat([self.linear_a_p.weight, self.linear_b_p.weight], 0)": (
                    '_c08_concat(self, "p")'
                ),
                "torch.cat([self.linear_a_g.weight, self.linear_b_g.weight], 0)": (
                    '_c08_concat(self, "g")'
                ),
            },
            {"_c08_concat": self._concat},
        )
        dtypes = (
            (self._torch.bfloat16, self._torch.float32)
            if self._requested_dtypes is None
            else self._requested_dtypes
        )
        if (
            not dtypes
            or len(set(dtypes)) != len(dtypes)
            or not all(dtype in (self._torch.bfloat16, self._torch.float32) for dtype in dtypes)
        ):
            raise ValueError("C08 supports distinct BF16/FP32 affine cache dtypes only")
        self._specs.clear()
        selected: list[tuple[Any, Callable[..., Any]]] = []
        seen: set[int] = set()
        for index, block in enumerate(self.blocks):
            if not isinstance(block, pairformer.PairformerBlock):
                raise TypeError("C08 accepts actual pinned PairformerBlock instances only")
            counts = [0, 0]
            for path, module in block.named_modules():
                if id(module) in seen:
                    raise ValueError("Supplied blocks must not share module instances")
                seen.add(id(module))
                label = f"block{index}.{path}"
                if isinstance(module, layer_norm.FusedLayerNorm):
                    expected = layer_norm.FusedLayerNorm.forward
                    replacement = ln_forward
                    counts[0] += 1
                    for attribute in ("weight", "bias"):
                        for dtype in dtypes:
                            key = (id(module), attribute, str(dtype))
                            self._specs[key] = _Spec(
                                key, f"{label}.{attribute}:{dtype}", module, (attribute,), dtype
                            )
                elif isinstance(module, triangle.TriangleMultiplicativeUpdate):
                    expected = triangle.TriangleMultiplicativeUpdate.forward
                    replacement = tri_forward
                    counts[1] += 1
                    for kind in ("p", "g"):
                        key = (id(module), kind, "concat")
                        self._specs[key] = _Spec(
                            key,
                            f"{label}.{kind}:concat",
                            module,
                            (f"linear_a_{kind}.weight", f"linear_b_{kind}.weight"),
                            None,
                        )
                else:
                    continue
                if getattr(module.forward, "__func__", None) is not expected:
                    raise RuntimeError(f"C08 refuses an already adapted forward: {label}")
                selected.append((module, replacement))
            if counts[0] == 0 or counts[1] != 2:
                raise RuntimeError(
                    f"C08 requires fused LayerNorm and two triangles per block: {counts}"
                )
        self._active = True
        try:
            for module, replacement in selected:
                self._install(module, replacement)
        except BaseException:
            self.close()
            raise
        return self

    def _install(self, module: Any, replacement: Callable[..., Any]) -> None:
        original = module.forward

        def forward(instance: Any, *args: Any, **kwargs: Any) -> Any:
            if not self._active or instance.training or self._torch.is_grad_enabled():
                return original(*args, **kwargs)
            return replacement(instance, *args, **kwargs)

        installed = MethodType(forward, module)
        binding = _Binding(
            module, "forward" in module.__dict__, module.__dict__.get("forward"), installed
        )
        module.forward = installed
        self._bindings.append(binding)

    def _require_active(self) -> None:
        if not self._active:
            raise RuntimeError("Enter ParameterCache before using its cache API")

    def _lookup(self, key: CacheKey) -> Any:
        if not self._prepared or key not in self._entries:
            raise CacheInvalidated("Missing C08 entry; call prepare() outside measured execution")
        spec, entry = self._specs[key], self._entries[key]
        if tuple(_signature(value) for value in spec.sources()) != entry.signatures:
            raise CacheInvalidated(
                f"C08 source changed: {spec.label}; call prepare() outside timing"
            )
        return entry.value

    def _affine(self, module: Any, attribute: str, dtype: Any) -> Any:
        return self._lookup((id(module), attribute, str(dtype)))

    def _concat(self, module: Any, kind: str) -> Any:
        return self._lookup((id(module), kind, "concat"))

    def prepare(self) -> None:
        """Explicitly create or refresh changed entries using original operations."""
        self._require_active()
        if any(block.training for block in self.blocks) or any(
            binding.module.training for binding in self._bindings
        ):
            raise RuntimeError("Call eval() on the supplied blocks before preparing C08")
        entries: dict[CacheKey, _Entry] = {}
        changed = not self._prepared
        with self._torch.inference_mode(False), self._torch.no_grad():
            for key, spec in self._specs.items():
                sources = spec.sources()
                signatures = tuple(_signature(source) for source in sources)
                old = self._entries.get(key)
                if (
                    old is not None
                    and signatures == old.signatures
                    and _signature(old.value) == old.value_signature
                ):
                    entries[key] = old
                    continue
                if spec.dtype is None:
                    value = self._torch.cat(list(sources), 0)
                else:
                    value = None if sources[0] is None else sources[0].to(spec.dtype)
                entries[key] = _Entry(sources, signatures, value, _signature(value))
                changed = True
        self._entries = entries
        self._prepared = True
        if changed:
            self._generation += 1

    def invalidate(self) -> None:
        """Required after unversioned raw-storage/.data writes; never called hot."""
        self._require_active()
        self._entries.clear()
        self._prepared = False
        self._generation += 1

    def validate(self) -> None:
        """Check parameter/cache metadata and installed methods without GPU work."""
        self._require_active()
        if not self._prepared:
            raise CacheInvalidated("C08 has not been prepared")
        for binding in self._bindings:
            if binding.module.__dict__.get("forward") is not binding.installed:
                raise CacheInvalidated("A C08 instance forward was replaced during the context")
        for key, spec in self._specs.items():
            value = self._lookup(key)
            if _signature(value) != self._entries[key].value_signature:
                raise CacheInvalidated(f"C08 cached value changed: {spec.label}")

    def snapshot(self) -> dict[str, Any]:
        """Return JSON-compatible stable generation/pointer/key/byte metadata."""
        self.validate()
        source_pointers = {
            int(source.data_ptr())
            for entry in self._entries.values()
            for source in entry.sources
            if source is not None
        }
        allocated: dict[int, int] = {}
        records: list[dict[str, Any]] = []
        for spec in sorted(self._specs.values(), key=lambda item: item.label):
            entry = self._entries[spec.key]
            value = entry.value
            pointer = 0 if value is None else int(value.data_ptr())
            size = 0 if value is None else int(value.numel() * value.element_size())
            if pointer and pointer not in source_pointers:
                allocated[pointer] = size
            records.append(
                {
                    "key": spec.label,
                    "sources": entry.signatures,
                    "cached": entry.value_signature,
                    "pointer": pointer,
                    "bytes": size,
                }
            )
        return {
            "generation": self._generation,
            "blocks": len(self.blocks),
            "entry_count": len(records),
            "allocated_bytes": sum(allocated.values()),
            "source_pins": dict(SOURCE_PINS),
            "function_pins": dict(FUNCTION_PINS),
            "entries": records,
        }

    def close(self) -> None:
        """Restore the exact previous instance method attributes and drop caches."""
        for binding in reversed(self._bindings):
            if binding.had_own_forward:
                binding.module.forward = binding.own_forward
            else:
                delattr(binding.module, "forward")
        self._bindings.clear()
        self._entries.clear()
        self._specs.clear()
        self._prepared = False
        self._active = False

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
