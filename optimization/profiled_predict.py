"""Measure the pinned Nucleo runner without changing its feature or model code."""

from __future__ import annotations

import functools
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

PROCESS_START = time.perf_counter()
UPSTREAM = Path(os.environ["NUCLEO_UPSTREAM"])
sys.path.insert(0, str(UPSTREAM))

import torch  # noqa: E402
from runner import predict_rna as upstream  # noqa: E402

ROOT = Path(os.environ["NUCLEO_BENCH_OUTPUT"])
ROOT.mkdir(parents=True, exist_ok=True)
EVENTS = ROOT / "timings.jsonl"
CURRENT: dict[str, Any] = {}
LOADS = 0


def emit(event: str, **fields: Any) -> None:
    with EVENTS.open("a") as handle:
        handle.write(
            json.dumps(
                {
                    "event": event,
                    "pid": os.getpid(),
                    "elapsed_s": time.perf_counter() - PROCESS_START,
                    **CURRENT,
                    **fields,
                }
            )
            + "\n"
        )
        handle.flush()


def synchronize() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def measured(owner: Any, name: str) -> None:
    original = getattr(owner, name)

    @functools.wraps(original)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        synchronize()
        start = time.perf_counter()
        result = original(*args, **kwargs)
        synchronize()
        emit("phase", phase=name, seconds=time.perf_counter() - start)
        return result

    setattr(owner, name, wrapper)


def tensor_digest(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        x = value.detach().cpu().contiguous()
        return {
            "shape": list(x.shape),
            "dtype": str(x.dtype),
            "sha256": hashlib.sha256(x.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest(),
        }
    if isinstance(value, dict):
        return {str(k): tensor_digest(v) for k, v in sorted(value.items())}
    if isinstance(value, (tuple, list)):
        return [tensor_digest(v) for v in value]
    if isinstance(value, (str, float, int, bool)) or value is None:
        return value
    raise TypeError(f"Unhandled feature type: {type(value)}")


original_load = upstream.NucleoInferenceRunner.load_checkpoint


def load_checkpoint(self: Any) -> None:
    global LOADS
    start = time.perf_counter()
    original_load(self)
    synchronize()
    LOADS += 1
    emit("checkpoint_loaded", load_count=LOADS, seconds=time.perf_counter() - start)


original_predict = upstream.NucleoInferenceRunner.predict


def predict(self: Any, data: Any) -> Any:
    start = time.perf_counter()
    features = tensor_digest(data["input_feature_dict"])
    path = ROOT / f"features.{CURRENT['job_id']}.json"
    path.write_text(json.dumps(features, indent=2) + "\n")
    emit(
        "feature_digest",
        seconds=time.perf_counter() - start,
        path=path.name,
        torch_seed=torch.initial_seed(),
        cpu_rng_sha256=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
        cuda_rng_sha256=hashlib.sha256(
            torch.cuda.get_rng_state().cpu().numpy().tobytes()
        ).hexdigest(),
    )
    synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    prediction = original_predict(self, data)
    synchronize()
    emit(
        "prediction",
        seconds=time.perf_counter() - start,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        load_count=LOADS,
        n_tokens=int(data["N_token"]),
        n_atoms=int(data["N_atom"]),
        n_msa=int(data["N_msa"]),
        diffusion_fp32=bool(self.configs.skip_amp.sample_diffusion),
        confidence_fp32=bool(self.configs.skip_amp.confidence_head),
    )
    return prediction


def main(configs: Any) -> None:
    start = time.perf_counter()
    runner = upstream.NucleoInferenceRunner(configs)
    synchronize()
    emit(
        "runner_initialized",
        seconds=time.perf_counter() - start,
        load_count=LOADS,
        gpu=torch.cuda.get_device_name(),
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda,
    )
    jobs = json.loads(Path(os.environ["NUCLEO_BENCH_JOBS"]).read_text())
    for job in jobs:
        CURRENT.clear()
        CURRENT.update(job_id=job["id"], seed=job["seed"])
        configs.input_json_path = job["input"]
        configs.seeds = [job["seed"]]
        configs.dump_dir = str(ROOT / job["id"])
        runner.dump_dir = configs.dump_dir
        runner.error_dir = str(Path(configs.dump_dir) / "ERR")
        Path(runner.error_dir).mkdir(parents=True, exist_ok=True)
        runner.init_dumper(
            need_atom_confidence=configs.need_atom_confidence,
            sorted_by_ranking_score=configs.sorted_by_ranking_score,
        )
        start = time.perf_counter()
        emit("job_started", input=job["input"])
        upstream.infer_predict(runner, configs)
        synchronize()
        models = [p for p in Path(configs.dump_dir).rglob("*.cif") if not p.is_symlink()]
        errors = [p for p in Path(runner.error_dir).glob("*") if p.stat().st_size]
        if len(models) != 1 or errors:
            raise RuntimeError(f"{job['id']}: {len(models)} models, errors={errors}")
        emit(
            "job_completed",
            seconds=time.perf_counter() - start,
            model=str(models[0].relative_to(ROOT)),
            load_count=LOADS,
        )
    emit("process_completed", load_count=LOADS, jobs=len(jobs))


upstream.NucleoInferenceRunner.load_checkpoint = load_checkpoint
upstream.NucleoInferenceRunner.predict = predict
upstream.main = main
for method in ("init_model",):
    measured(upstream.NucleoInferenceRunner, method)
for method in (
    "get_pairformer_output",
    "sample_diffusion",
    "run_confidence_head",
    "run_chemical_mapping_head",
):
    measured(upstream.Nucleo, method)

if __name__ == "__main__":
    upstream.run()
