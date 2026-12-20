"""CPU-only checks of generated workers and route isolation."""

import ast
import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

CYCLES = Path(__file__).resolve().parent / "cycles"


def worker(cycle: str, name: str) -> Any:
    path = CYCLES / cycle / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def functions(source: str) -> dict[str, str]:
    tree = ast.parse(source)
    compile(tree, "worker", "exec")
    return {
        node.name: ast.dump(node)
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
    }


class StackRoutes(unittest.TestCase):
    def test_generated_workers(self) -> None:
        parent = functions((CYCLES / "c32/compare_stack.py").read_text())
        for cycle, name in (("c35", "transition"), ("c36", "attention")):
            source = worker(cycle, name).program()
            current = functions(source)
            self.assertEqual(current.keys(), parent.keys())
            self.assertEqual(
                {k for k in current if current[k] != parent[k]},
                {"main", "run", "hybrid_step"},
            )
            self.assertEqual(current["hybrid_step"].count("attr='tri_att_"), 2)
            self.assertEqual(
                source.count("chunk_size=None,"), 2 if cycle == "c36" else 0
            )
            self.assertEqual(
                "add_transition(z, block.pair_transition" in source, cycle == "c35"
            )

    def test_dispatch(self) -> None:
        source = (CYCLES / "c15/dispatch.py").read_text()
        checked = worker("c33", "plan").dispatch(source, "c33")
        self.assertIn("Path(REMOTE).name != ROOT.name", checked)
        for cycle in ("c35", "c36"):
            routed = worker(cycle, "plan").dispatch(checked, cycle)
            self.assertEqual(routed.count("/cycles/" + cycle), 1)
            self.assertNotIn("/cycles/c33", routed)
            self.assertNotIn("/cycles/c15", routed)
            compile(routed, "dispatch", "exec")


class DenoiserRoutes(unittest.TestCase):
    def test_measurement_isolation(self) -> None:
        source = (CYCLES.parent / "native_port/compare_denoiser_v2.py").read_text()
        compare = source[source.index("def compare(") : source.index("def main()")]
        policy = worker("c38", "policy")
        with patch.object(policy.inspect, "getsource", return_value=compare):
            candidate = policy.program(SimpleNamespace(compare=None))
        functions(candidate)
        timing = "            if not numerical_pass:"
        self.assertEqual(
            candidate[candidate.index(timing) :], compare[compare.index(timing) :]
        )
        self.assertLess(
            candidate.index("policy.configure("),
            candidate.index("adapter.NativeDenoiser("),
        )
        self.assertLess(candidate.index("policy.contrasts("), candidate.index(timing))
        baseline = functions((CYCLES / "c38/compare.py").read_text())
        changed = functions(worker("c39", "compare").program())
        self.assertEqual(
            {k for k in baseline if baseline[k] != changed[k]},
            {"main", "diagnostic", "setup", "controlled"},
        )

    def test_precision_controls(self) -> None:
        torch = SimpleNamespace(
            backends=SimpleNamespace(
                cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=True)),
                cudnn=SimpleNamespace(allow_tf32=True),
            )
        )
        policy = worker("c38", "policy")
        for a, b in ((False, True), (False, False), (True, True)):
            policy.precision(torch, a, b)
            self.assertEqual(torch.backends.cuda.matmul.allow_tf32, a)
            self.assertEqual(torch.backends.cudnn.allow_tf32, b)

    def test_dispatch(self) -> None:
        source = (CYCLES / "c19/dispatch_compare_v2.py").read_text()
        baseline = worker("c34", "plan").dispatch(source)
        for cycle in ("c37", "c38", "c39"):
            routed = worker(cycle, "plan").dispatch(baseline)
            self.assertEqual(routed.count(f"cycles/{cycle}/"), 2)
            self.assertNotIn("cycles/c34/", routed)
            compile(routed, "dispatch", "exec")
            if cycle == "c38":
                baseline = routed


if __name__ == "__main__":
    unittest.main()
