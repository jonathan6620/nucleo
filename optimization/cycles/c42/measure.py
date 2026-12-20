"""Paired, synchronized prediction latency after a complete C41 replay."""

from __future__ import annotations

from contextlib import nullcontext
import copy
import statistics
import time
from typing import Any

CASES = (("base", 101), ("changed", 202), ("changed", 101), ("base", 202))
ARMS = ("original", "dell_cache")


def benchmark(scope: dict[str, Any], replay: Any, candidate: Any) -> None:
    torch, np, runner, bundle, original, guard, report = (
        scope[k]
        for k in ("torch", "np", "runner", "bundle", "original", "guard", "report")
    )
    require = replay.require
    cuda = torch.cuda
    require(
        len(report["panels"]) == 3 and report["panels"][-1]["reset_outputs_equal"],
        "Missing C41 reset",
    )
    rows: list[dict[str, Any]] = []
    report["timings"] = rows

    def run(arm: str, template: str, rng: Any, row: dict[str, Any]) -> tuple[Any, ...]:
        require(
            time.perf_counter() - scope["start"] < scope["args"].max_seconds,
            "Prediction deadline reached",
        )
        working = copy.deepcopy(scope[template])
        with (
            nullcontext()
            if arm == "original"
            else candidate.install(row, enabled=arm == "dell_cache")
        ):
            bundle.restore_rng(rng, torch, np)
            cuda.synchronize()
            guard.check()
            cuda.reset_peak_memory_stats()
            before = cuda.memory_stats()
            start = time.perf_counter()
            prediction = runner.predict(working)
            cuda.synchronize()
            elapsed = time.perf_counter() - start
            stats = cuda.memory_stats()
            guard.check()
            require(
                all(
                    stats.get(k, 0) == before.get(k, 0)
                    for k in ("num_ooms", "num_alloc_retries")
                ),
                "OOM or retry",
            )
            row[arm] = dict(
                seconds=elapsed,
                peak_bytes=cuda.max_memory_allocated(),
                reserved_bytes=cuda.max_memory_reserved(),
                free_bytes=cuda.mem_get_info()[0],
            )
            final = bundle.rng_snapshot(torch, np)
            return (
                replay.cpu_tree(prediction, torch, np),
                final,
                replay.inventory(prediction, torch, np),
                replay.inventory(working, torch, np, normalize_bond_device=True),
            )

    def equal(a: tuple[Any, ...], b: tuple[Any, ...]) -> bool:
        return bool(
            replay.same_tree(a[0], b[0], torch, np)
            and bundle.same_rng(a[1], b[1], torch)
            and replay.same_tree(a[1], b[1], torch, np)
            and a[2:] == b[2:]
        )

    fallback: dict[str, Any] = {}
    disabled = run("disabled", "base", scope["initial_rng"], fallback)
    require(
        equal(disabled, scope["first"]["original"]),
        "Disabled fallback changed prediction",
    )
    report["fallback"] = dict(equal=True, entries=fallback["cache"][0]["entries"])
    del disabled
    prior: dict[tuple[str, int], tuple[Any, ...]] = {}
    for i, (template, seed) in enumerate(CASES * 2):
        original.seed_everything(seed, scope["cfg"]["deterministic"])
        initial = bundle.rng_snapshot(torch, np)
        order = ARMS if (i % 2) == (i // 4) else ARMS[::-1]
        row: dict[str, Any] = dict(template=template, seed=seed, order=list(order))
        results = {arm: run(arm, template, initial, row) for arm in order}
        require(
            equal(results["original"], results["dell_cache"]),
            "Complete prediction parity failed",
        )
        key = (template, seed)
        if key in prior:
            require(equal(prior[key], results["original"]), "Original repeat changed")
        else:
            prior[key] = results["original"]
        row.update(
            equal=True, ratio=row["original"]["seconds"] / row["dell_cache"]["seconds"]
        )
        rows.append(row)
        print("verified pair", i, row, flush=True)
    for template in ("base", "changed"):
        require(
            not replay.same_tree(
                prior[(template, 101)][0], prior[(template, 202)][0], torch, np
            ),
            "Seed change ineffective",
        )
    report["latency"] = {
        "median_seconds": {
            arm: statistics.median(r[arm]["seconds"] for r in rows) for arm in ARMS
        },
        "paired_ratio": statistics.median(r["ratio"] for r in rows),
        "scope": "Synchronized runner.predict with transfers, recycling, sampling, confidence and cache construction. Model load, feature preparation, harness method swap and file writes excluded.",
    }
