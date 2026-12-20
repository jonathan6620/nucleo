"""Keep the imported sampler in module globals. Time only after full parity."""

from __future__ import annotations

import hashlib
import importlib
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent


def worker() -> str:
    path = ROOT.parent / "c41/repeat.py"
    source = path.read_text()
    assert (
        hashlib.sha256(source.encode()).hexdigest()
        == "2384fe2a914499843e59f7a820c714533ce75b16eca52c49ec3c02b1f729c70c"
    )
    for old, new in (
        (
            "                    exec(",
            "                    methods_only:dict[str,Any]={}\n                    exec(",
        ),
        (
            "                        scope,",
            "                        scope, methods_only,",
        ),
        ("scope[method]", "methods_only[method]"),
        (
            "namespace = dict(vars(replay), predict=predict)",
            "namespace = dict(vars(replay), predict=predict, measure=measure, replay=replay,overlay=candidate)",
        ),
        (
            "    exec(compile(worker,",
            """    assert "1200" in worker
    worker=worker.replace("1200","4600")
    exec(compile(worker,""",
        ),
    ):
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    return source


def timed(source: str) -> str:
    for site, replace in (
        (
            'for arm in ("original", "dell_cache"):',
            'for arm in ("dell_cache","original"):',
        ),
        (
            "        runner = original.NucleoInferenceRunner(ConfigDict(cfg))",
            """        begin_setup=time.perf_counter()
        runner = original.NucleoInferenceRunner(ConfigDict(cfg))
        torch.cuda.synchronize()
        report["runner_setup_seconds"]=time.perf_counter()-begin_setup""",
        ),
        (
            '        report["environment"] = bundle.numerical_environment(torch, np)',
            """        measure.benchmark(locals(),replay,overlay)
        report["environment"] = bundle.numerical_environment(torch, np)""",
        ),
    ):
        assert source.count(site) == 1, site
        source = source.replace(site, replace)
    return source


def main() -> int:
    candidate: Any = type(sys)("cache_worker")
    candidate.__file__ = str(ROOT / "repeat.py")
    candidate.candidate = candidate
    candidate.measure = importlib.import_module("measure")
    exec(compile(worker(), candidate.__file__, "exec"), vars(candidate))
    prior = candidate.program
    candidate.program = lambda source: timed(prior(source))
    return int(candidate.main())


if __name__ == "__main__":
    raise SystemExit(main())
