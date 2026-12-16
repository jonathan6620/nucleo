"""C10: release dead CuEq triangle temporaries in scoped inference forwards."""

from __future__ import annotations

import ast
import hashlib
import importlib
import inspect
import textwrap
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import FunctionType, MethodType, TracebackType
from typing import Any

SOURCE_PINS = {
    "nucleo.model.modules.pairformer": (
        "e29d78e40d624488a266cecdb896aa7d01a8f414cafbaac6e27ba4455abdf544"
    ),
    "nucleo.model.triangular.triangular": (
        "2744d0beec418c3fc65891773e461250b9c698211d870acd20e936fb2e3c5486"
    ),
    "cuequivariance_torch.primitives.triangle": (
        "23cab9b50a655f79472def74b2c07e76ca72b8e5d980b876aa4444e1f4b56b9c"
    ),
    "cuequivariance_ops_torch.triangle_multiplicative_update": (
        "3ab67c528533852a3026f8b3110c1d8960642e5760aaf363e500d2be94e04def"
    ),
}
FUNCTION_PINS = {
    "nucleo_forward": "351bb28078ca8930b207d11a24e85d6217add6cb22dd28fd88bbac6621836e3b",
    "nucleo_kernel": "216c764c74f8f34e969cb5d1824db33d029caed6537647342826bcde6b11fb0c",
    "facade": "da1bd33772a6e22b38d1d5fbc3f9e33f93eeb8506154b9463cc849ce032c8eef",
    "ops_entry": "c4e25e51558bd0a312ace3890a45d394c748abce079a3079c983a8d451732d45",
    "dispatch": "9b2ecd4b1c4d25a00065ea7e7e15160d19e1569f16776d5e3eb09c684ae8cf78",
    "inner": "32f02a7faa661545ff53699fd0e59a860680d71f300295d7d2d3e2af075ef442",
}
REWRITES = {
    "nucleo_kernel": (
        (
            "    from cuequivariance_torch.primitives.triangle "
            "import triangle_multiplicative_update\n",
            "    triangle_multiplicative_update = _c10_facade\n",
        ),
    ),
    "facade": (
        (
            "        from cuequivariance_ops_torch import triangle_multiplicative_update as f\n",
            "        f = _c10_ops_entry\n",
        ),
    ),
    "inner": (
        (
            "    # Output normalization\n",
            "    del ab, a, b\n\n    # Output normalization\n",
        ),
        ("    # Output gating\n", "    del x\n\n    # Output gating\n"),
    ),
}


def rewrite_source(name: str, source: str) -> str:
    """Pure CPU transform: verify the pin and the complete allowed AST diff."""
    actual = hashlib.sha256(source.encode()).hexdigest()
    if actual != FUNCTION_PINS[name]:
        raise RuntimeError(f"C10 function source mismatch for {name}: {actual}")
    changed = source
    for before, after in REWRITES.get(name, ()):
        if changed.count(before) != 1:
            raise RuntimeError(f"C10 expected one exact replacement site for {name}")
        changed = changed.replace(before, after, 1)
    original_tree = ast.parse(textwrap.dedent(source))
    changed_tree = ast.parse(textwrap.dedent(changed))
    if name == "inner":
        original_fn, changed_fn = original_tree.body[0], changed_tree.body[0]
        assert isinstance(original_fn, ast.FunctionDef)
        assert isinstance(changed_fn, ast.FunctionDef)
        deletions = [node for node in changed_fn.body if isinstance(node, ast.Delete)]
        if [ast.dump(node) for node in deletions] != [
            ast.dump(ast.parse("del ab, a, b").body[0]),
            ast.dump(ast.parse("del x").body[0]),
        ]:
            raise RuntimeError("C10 inner change must contain exactly the two approved deletes")
        changed_fn.body = [node for node in changed_fn.body if not isinstance(node, ast.Delete)]
    elif name in ("nucleo_kernel", "facade"):
        before, after = REWRITES[name][0]
        import_node = ast.parse(textwrap.dedent(before)).body[0]
        assignment = ast.parse(textwrap.dedent(after)).body[0]

        class RestoreImport(ast.NodeTransformer):
            replacements = 0

            def visit_Assign(self, node: ast.Assign) -> ast.AST:
                if ast.dump(node) == ast.dump(assignment):
                    self.replacements += 1
                    return import_node
                return node

        restore = RestoreImport()
        changed_tree = restore.visit(changed_tree)
        if restore.replacements != 1:
            raise RuntimeError(f"C10 routing must replace exactly one import in {name}")
    if ast.dump(original_tree) != ast.dump(changed_tree):
        raise RuntimeError(f"C10 has an unapproved AST change in {name}")
    return changed


def _clone(
    original: Callable[..., Any], name: str, overrides: dict[str, Any]
) -> tuple[Callable[..., Any], str]:
    source = inspect.getsource(original)
    changed = rewrite_source(name, source)
    namespace = dict(original.__globals__)
    namespace.update(overrides)
    if changed == source:
        function = FunctionType(
            original.__code__,
            namespace,
            original.__name__,
            original.__defaults__,
            original.__closure__,
        )
        function.__kwdefaults__ = original.__kwdefaults__
        function.__annotations__ = dict(original.__annotations__)
        assert function.__code__ is original.__code__
    else:
        exec(
            compile(
                textwrap.dedent(changed), original.__code__.co_filename, "exec", dont_inherit=True
            ),
            namespace,
            namespace,
        )
        function = namespace[original.__name__]
    function.__qualname__ = original.__qualname__
    function.__module__ = original.__module__
    return function, hashlib.sha256(changed.encode()).hexdigest()


def _parameter_token(blocks: Sequence[Any]) -> tuple[tuple[object, ...], ...]:
    values = []
    for index, block in enumerate(blocks):
        for name, parameter in block.named_parameters():
            try:
                version = int(parameter._version)
            except RuntimeError as error:
                raise RuntimeError("C10 audit requires ordinary versioned parameters") from error
            values.append(
                (
                    f"block{index}.{name}",
                    id(parameter),
                    int(parameter.data_ptr()),
                    version,
                    str(parameter.dtype),
                    str(parameter.device),
                    tuple(parameter.shape),
                    tuple(parameter.stride()),
                )
            )
    return tuple(values)


@dataclass(frozen=True)
class _Binding:
    module: Any
    had_own_forward: bool
    own_forward: Any
    installed: Any


class TriangleMemory:
    """Instance-local CuEq lifetime change for pinned original Pairformer blocks.

    No cache or preparation is needed. Eval/no-grad eager forwards use the
    private chain. Training, grad-enabled, scripting, compilation, and export
    forward calls use their exact original bound methods.
    """

    def __init__(self, blocks: Sequence[Any]) -> None:
        if not blocks or len({id(block) for block in blocks}) != len(blocks):
            raise ValueError("Supply a nonempty sequence of distinct Pairformer blocks")
        self.blocks = tuple(blocks)
        self._active = False
        self._generation = 0
        self._torch: Any = None
        self._export_mode: Callable[[], bool] = lambda: False
        self._bindings: list[_Binding] = []
        self._functions: dict[str, Callable[..., Any]] = {}
        self._transformed_pins: dict[str, str] = {}
        self._parameters: tuple[tuple[object, ...], ...] = ()

    def __enter__(self) -> TriangleMemory:
        if self._active:
            raise RuntimeError("TriangleMemory contexts cannot overlap on the same adapter")
        self._torch = importlib.import_module("torch")
        modules = {name: importlib.import_module(name) for name in SOURCE_PINS}
        for name, module in modules.items():
            if module.__file__ is None:
                raise RuntimeError(f"C10 requires source for {name}")
            actual = hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
            if actual != SOURCE_PINS[name]:
                raise RuntimeError(f"C10 module source mismatch for {name}: {actual}")
        pairformer = modules["nucleo.model.modules.pairformer"]
        nucleo = modules["nucleo.model.triangular.triangular"]
        facade = modules["cuequivariance_torch.primitives.triangle"]
        ops = modules["cuequivariance_ops_torch.triangle_multiplicative_update"]
        package = importlib.import_module("cuequivariance_ops_torch")
        if package.triangle_multiplicative_update is not ops.triangle_multiplicative_update:
            raise RuntimeError("C10 refuses a changed CuEq public import binding")
        expected_links = (
            (
                nucleo.TriangleMultiplicativeUpdate.forward,
                "kernel_triangular_mult",
                nucleo.kernel_triangular_mult,
            ),
            (
                ops.triangle_multiplicative_update,
                "_tri_mul_update_dispatch",
                ops._tri_mul_update_dispatch,
            ),
            (ops._tri_mul_update_dispatch, "_tri_mul_update", ops._tri_mul_update),
        )
        for function, key, expected in expected_links:
            if function.__globals__.get(key) is not expected:
                raise RuntimeError(f"C10 refuses a changed original routing binding: {key}")
        originals = {
            "inner": ops._tri_mul_update,
            "dispatch": ops._tri_mul_update_dispatch,
            "ops_entry": ops.triangle_multiplicative_update,
            "facade": facade.triangle_multiplicative_update,
            "nucleo_kernel": nucleo.kernel_triangular_mult,
            "nucleo_forward": nucleo.TriangleMultiplicativeUpdate.forward,
        }
        routes = {
            "inner": {},
            "dispatch": {"_tri_mul_update": "inner"},
            "ops_entry": {"_tri_mul_update_dispatch": "dispatch"},
            "facade": {"_c10_ops_entry": "ops_entry"},
            "nucleo_kernel": {"_c10_facade": "facade"},
            "nucleo_forward": {"kernel_triangular_mult": "nucleo_kernel"},
        }
        self._functions.clear()
        self._transformed_pins.clear()
        for name, original in originals.items():
            overrides = {key: self._functions[target] for key, target in routes[name].items()}
            if any(key.startswith("_c10_") and key in original.__globals__ for key in overrides):
                raise RuntimeError("C10 private helper name collision")
            function, digest = _clone(original, name, overrides)
            self._functions[name] = function
            self._transformed_pins[name] = digest
        self._export_mode = ops._tri_mul_update_dispatch.__globals__["is_in_export_mode"]
        selected = []
        seen: set[int] = set()
        for block in self.blocks:
            if not isinstance(block, pairformer.PairformerBlock):
                raise TypeError("C10 requires actual pinned PairformerBlock instances")
            count = 0
            for module in block.modules():
                if id(module) in seen:
                    raise ValueError("C10 blocks must not share module instances")
                seen.add(id(module))
                if isinstance(module, nucleo.TriangleMultiplicativeUpdate):
                    if getattr(module.forward, "__func__", None) is not originals["nucleo_forward"]:
                        raise RuntimeError("C10 refuses an already adapted triangle forward")
                    selected.append(module)
                    count += 1
            if count != 2:
                raise RuntimeError(f"C10 requires two triangle modules per block, found {count}")
        self._parameters = _parameter_token(self.blocks)
        self._active = True
        self._generation += 1
        try:
            for module in selected:
                self._install(module)
        except BaseException:
            self.close()
            raise
        return self

    def _install(self, module: Any) -> None:
        original = module.forward

        def forward(instance: Any, *args: Any, **kwargs: Any) -> Any:
            if (
                not self._active
                or instance.training
                or self._torch.is_grad_enabled()
                or self._torch.jit.is_scripting()
                or self._torch.compiler.is_compiling()
                or self._export_mode()
            ):
                return original(*args, **kwargs)
            return self._functions["nucleo_forward"](instance, *args, **kwargs)

        installed = MethodType(forward, module)
        binding = _Binding(
            module, "forward" in module.__dict__, module.__dict__.get("forward"), installed
        )
        module.forward = installed
        self._bindings.append(binding)

    def validate(self) -> None:
        """Check method/parameter invariants without synchronizing or reading CUDA data."""
        if not self._active:
            raise RuntimeError("TriangleMemory context is not active")
        for binding in self._bindings:
            if binding.module.__dict__.get("forward") is not binding.installed:
                raise RuntimeError("A C10 instance forward changed during the context")
        if _parameter_token(self.blocks) != self._parameters:
            raise RuntimeError("C10 parameter identity/version/device/dtype changed")

    def snapshot(self) -> dict[str, Any]:
        """Stable JSON-compatible metadata; this adapter owns no CUDA tensors."""
        self.validate()
        return {
            "generation": self._generation,
            "blocks": len(self.blocks),
            "triangle_modules": len(self._bindings),
            "allocated_bytes": 0,
            "parameters": self._parameters,
            "source_pins": dict(SOURCE_PINS),
            "function_pins": dict(FUNCTION_PINS),
            "transformed_function_pins": dict(self._transformed_pins),
            "routing": {
                name: (id(function), id(function.__code__), function.__code__.co_filename)
                for name, function in self._functions.items()
            },
        }

    def close(self) -> None:
        for binding in reversed(self._bindings):
            if binding.had_own_forward:
                binding.module.forward = binding.own_forward
            else:
                delattr(binding.module, "forward")
        self._bindings.clear()
        self._functions.clear()
        self._transformed_pins.clear()
        self._parameters = ()
        self._active = False

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
