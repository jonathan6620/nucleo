"""Capture the pinned release on the Dell. Validation only.

Use fp32 for strict FP32 and bf16 for the normal production precision.
By default the release runs as supplied, with no changes inside prediction.
Append --ordered to reproduce the existing Dell deterministic scatter control.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
from optimization.cycles.c03 import production_probe as gate
from runner import predict_rna as release


def observe_msa(stack: ExitStack, fields: Any) -> dict[str, Any]:
    """Record the long panel's release row order and actual per-pass draws."""
    from nucleo.model import utils

    indices = vars(utils)["sample_indices"]
    draws: list[dict[str, Any]] = []
    msa = fields["msa"].detach().cpu().numpy()
    assert msa.ndim == 2 and np.all((msa >= 0) & (msa < 32))

    def observed(*args: Any, **kwargs: Any) -> Any:
        result = indices(*args, **kwargs)
        rows = result.detach().cpu().numpy().astype("<i4")
        draws.append(
            dict(count=len(rows), sha256=hashlib.sha256(rows.tobytes()).hexdigest())
        )
        return result

    stack.enter_context(patch.object(utils, "sample_indices", observed))
    return dict(
        shape=list(msa.shape),
        msa_sha256=hashlib.sha256(msa.astype("u1").tobytes()).hexdigest(),
        nonzero_deletions={
            k: int(np.count_nonzero(fields[k].detach().cpu().numpy()))
            for k in ("has_deletion", "deletion_value")
        },
        draws=draws,
    )


def trace_release(stack: ExitStack, trace: list[str]) -> None:
    """Observe an unmodified v1.0.2 checkout under the original reduction control."""
    from nucleo.model import nucleo, utils
    from optimization.cycles.c20.compare_transfer import tensor_hash

    # Capture the exact module bindings replaced by patch.object below.
    scatter = vars(utils)["scatter"]
    sampler = vars(nucleo)["sample_diffusion"]

    def ordered(**kwargs: Any) -> Any:
        if sys._getframe(1).f_code is not utils.aggregate_atom_to_token.__code__:
            return scatter(**kwargs)
        prior = torch.are_deterministic_algorithms_enabled()
        warn = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            return scatter(**kwargs)
        finally:
            torch.use_deterministic_algorithms(prior, warn_only=warn)

    def sample(**inputs: Any) -> Any:
        denoise = inputs["denoise_net"]

        def record(**kwargs: Any) -> Any:
            result = denoise(**kwargs)
            for tensor in (kwargs["x_noisy"], kwargs["t_hat_noise_level"], result):
                trace.append(tensor_hash(tensor, torch))
            return result

        inputs["denoise_net"] = record
        return sampler(**inputs)

    stack.enter_context(patch.object(utils, "scatter", ordered))
    stack.enter_context(patch.object(nucleo, "sample_diffusion", sample))


if not __debug__:
    raise RuntimeError("Use Python assertions for validation")
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("dest", type=Path)
parser.add_argument("seeds")
parser.add_argument("targets")
parser.add_argument("samples", type=int)
parser.add_argument("precision", choices=("fp32", "bf16"))
parser.add_argument("--ordered", action="store_true")
profiles = parser.add_mutually_exclusive_group()
profiles.add_argument(
    "--conditioning",
    action="store_true",
    help="Use the pinned post-CASP conditioning cases. Point --inputs to casp17/.",
)
profiles.add_argument(
    "--distilled2",
    type=Path,
    help="Distilled-2.pt for a campaign replay. Set --inputs to the casp17 folder.",
)
profiles.add_argument(
    "--pdb2",
    type=Path,
    help="PDB-2.pt for a nonempty template pool. Set --inputs to casp17/.",
)
profiles.add_argument(
    "--pdb1",
    type=Path,
    help="PDB-1.pt for a template-free pool. Set --inputs to casp17/.",
)
parser.add_argument(
    "--chunk-size",
    type=int,
    choices=(64, 128, 256),
    help="Use the release's inference chunk setting. Diffusion samples stay together.",
)
parser.add_argument(
    "--allocator-mib",
    type=int,
    help="Bound the PyTorch caching allocator on small GPUs without changing model settings",
)
parser.add_argument(
    "--source-v104",
    type=Path,
    help="Verified Nucleo v1.0.4 source for the CASP17 panel",
)
parser.add_argument(
    "--inputs", type=Path, default=Path("agentic/benchmark/inputs_public")
)
opt = parser.parse_args()
ordered = opt.ordered
out = opt.dest.resolve()
seeds = [int(i) for i in opt.seeds.split(",")]
targets = opt.targets.split(",")
samples = opt.samples
precision = opt.precision
assert seeds and len(set(seeds)) == len(seeds) and all(0 <= s < 2**32 for s in seeds)
assert (
    samples > 0
    and len(set(targets)) == len(targets)
    and all(name.isalnum() for name in targets)
)
base = Path.cwd()
source = opt.source_v104.resolve() if opt.source_v104 else base / "pristine"
assert Path(release.__file__).resolve() == source / "runner/predict_rna.py"
source_digest = (
    "b1da2799f9307488a7f88108f465a770497411aa0c3c1264a5e17ccaad2ed3c6"
    if opt.source_v104
    else "c00821bdc05f1589e320ee2214abaa9c54c270617890b7ceef5ab745a67663b0"
)
assert gate.digest(source / "sources.sha256") == source_digest
for line in (source / "sources.sha256").read_text().splitlines():
    digest, filename = line.split()
    assert gate.digest(source / filename) == digest, filename
campaign = None
alignment = None
template = None
conditioned = {}
if opt.conditioning:
    assert opt.source_v104 and not opt.distilled2 and not ordered
    assert opt.chunk_size is None and opt.allocator_mib is None
    assert precision == "fp32" and samples == 5 and seeds == [101]
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "casp17/conditioning"))
    from cases import panel

    conditioned = panel(opt.inputs)
    assert all(name in conditioned for name in targets)
if opt.distilled2 or opt.pdb2 or opt.pdb1:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "casp17"))
    from campaigns import SELECTIONS
    from long_cases import POOLS, long_case

    assert opt.source_v104 and not ordered
    assert len(targets) == 1
    if targets[0] in POOLS:
        campaign = long_case(targets[0], opt.inputs)
        assert opt.chunk_size == 64
    else:
        assert opt.chunk_size is None
        campaign = SELECTIONS[targets[0]]
    targets = [campaign.target]
    checkpoint = (opt.pdb2 or opt.pdb1 or opt.distilled2).resolve()
    checkpoint_sha = campaign.checkpoint_sha
    assert campaign.member == (
        "PDB-2" if opt.pdb2 else "PDB-1" if opt.pdb1 else "Distilled-2"
    )
    assert checkpoint.name == f"{campaign.member}.pt"
    campaign.verify_record(opt.inputs)
    alignment = campaign.msa(opt.inputs)
    template = campaign.template_path(opt.inputs)
    assert seeds == [campaign.seed] and samples == campaign.samples
else:
    checkpoint = base / "release_data/checkpoints/nucleo_post_casp.pt"
    checkpoint_sha = gate.CHECKPOINT_SHA
assert gate.digest(checkpoint) == checkpoint_sha
if opt.allocator_mib is not None:
    total = torch.cuda.get_device_properties(0).total_memory
    fraction = opt.allocator_mib * 2**20 / total
    if not 0 < fraction <= 1:
        parser.error("--allocator-mib must be positive and fit on the device")
    torch.cuda.set_per_process_memory_fraction(fraction, 0)
out.mkdir()
inputs = out / "inputs.json"
paths = {
    name: campaign.input(opt.inputs) if campaign else opt.inputs / name / "input.json"
    for name in targets
}
data = []
lengths: dict[str, int] = {}
sources: dict[str, str] = {}
for name, p in paths.items():
    if conditioned:
        recipe = conditioned[name]
        data.append(recipe.original())
        lengths[name] = len(recipe.seq)
        sources[name] = recipe.identity()
        continue
    sources[name] = gate.digest(p)
    (job,) = json.loads(p.read_bytes())
    assert job["name"] == name and set(job) == {"sequences", "name"}
    assert len(job["sequences"]) in (1, 2)
    lengths[name] = 0
    for chain in job["sequences"]:
        assert set(chain) == {"rnaSequence"}
        rna = chain["rnaSequence"]
        assert rna["count"] == 1 and set(rna) == {"sequence", "count"}
        assert rna["sequence"] and not set(rna["sequence"]) - set("ACGU")
        lengths[name] += len(rna["sequence"])
    if alignment:
        job["sequences"][0]["rnaSequence"]["unpairedMsaPath"] = str(alignment.resolve())
    if template:
        job["conditioning"] = {"template_csv_files": {"A": str(template.resolve())}}
    data.append(job)
gate.save(inputs, data)
argv = [
    "predict_rna.py",
    "--model_name",
    checkpoint.stem,
    "--load_checkpoint_dir",
    str(checkpoint.parent),
    "--input_json_path",
    str(inputs),
    "--dump_dir",
    str(out / "output"),
    "--use_wandb",
    "False",
    "--load_strict",
    "True",
    "--seeds",
    ",".join(map(str, seeds)),
    "--sample_diffusion.N_sample",
    str(samples),
]
if conditioned:
    argv += [
        "--data.template.enable_3D",
        "True",
        "--use_msa",
        "True",
        "--num_workers",
        "0",
        "--ranking.top_n",
        "0",
        "--postprocess.recipe",
        "none",
    ]
if campaign:
    # The July fleet passed its own model ID and used four passes. The
    # published checkpoint now pins ten, so explicitly restore the recipe.
    argv += [
        "--model.N_cycle",
        "4",
        "--override_ckpt_config",
        "true",
        "--use_msa",
        str(bool(alignment)),
        "--data.template.enable_3D",
        str(bool(template)),
        "--num_workers",
        "0",
        "--ranking.top_n",
        "0",
        "--postprocess.recipe",
        "none",
    ]
if opt.chunk_size is not None:
    argv += ["--infer_setting.chunk_size", str(opt.chunk_size)]
if precision == "fp32":
    torch.backends.cudnn.allow_tf32 = False
    argv += [
        "--dtype",
        "fp32",
        "--enable_tf32",
        "False",
        "--triangle_attention",
        "torch",
        "--triangle_multiplicative",
        "torch",
    ]
common = dict(
    source_digest=source_digest,
    ordered=ordered,
    runner=gate.digest(Path(release.__file__)),
    probe=gate.digest(Path(__file__)),
    checkpoint_sha256=checkpoint_sha,
    sources=sources,
    cudnn_tf32=torch.backends.cudnn.allow_tf32,
    samples=samples,
    dtype=precision,
    cmd=list(argv),
    torch=str(torch.__version__),
    allocator_mib=opt.allocator_mib,
    chunk_size=opt.chunk_size,
)
if campaign:
    common["campaign"] = campaign.name
    common["msa_sha256"] = gate.digest(alignment) if alignment else None
    common["template_sha256"] = gate.digest(template) if template else None
seen: dict[tuple[int, str], dict[str, Any]] = {}
guard = gate.DeviceGuard()
predict = release.NucleoInferenceRunner.predict


def capture(runner: Any, data: Any) -> Any:
    guard.check()
    seed, idx = divmod(len(seen), len(targets))
    seed = seeds[seed]
    name = targets[idx]
    torch.cuda.reset_peak_memory_stats()
    assert name == data["sample_name"] and lengths[name] == int(data["N_token"])
    if opt.chunk_size is not None:
        assert runner.configs.infer_setting.chunk_size == opt.chunk_size
        assert runner.configs.infer_setting.sample_diffusion_chunk_size == 5
    assert runner.configs.dtype == precision and not runner.configs.inference_dropout
    features = {}
    if conditioned:
        cfg = runner.configs
        assert cfg.model.N_cycle == 10 and cfg.sample_diffusion.N_step == 200
        assert (
            cfg.sample_diffusion.N_sample
            == cfg.infer_setting.sample_diffusion_chunk_size
            == 5
        )
        assert cfg.sorted_by_ranking_score and cfg.use_msa
        assert (
            cfg.data.template.enable_3D
            and cfg.model.template_embedder.empty_returns_zero
        )
        assert cfg.model.contact_map_module.enable
        for key in (
            "contact_map",
            "contact_map_mask",
            "template_coords",
            "template_coords_mask",
        ):
            value = data["input_feature_dict"].get(key)
            if value is not None:
                features[key] = value.detach().cpu().float().numpy().copy()
    if campaign:
        cfg = runner.configs
        assert cfg.model.N_cycle == 4 and cfg.sample_diffusion.N_step == 200
        assert (
            cfg.sample_diffusion.N_sample == campaign.samples
            and cfg.infer_setting.sample_diffusion_chunk_size == 5
        )
        assert cfg.sorted_by_ranking_score and cfg.use_msa == bool(alignment)
        assert not cfg.model.template_embedder.empty_returns_zero
        assert not cfg.model.contact_map_module.enable
        assert cfg.data.template.enable_3D == bool(template)
        assert not any(
            getattr(cfg.data.template, f"enable_{k}", False)
            for k in ("1D", "2D", "contact", "atom_template")
        )
        assert int(data["N_msa"]) == campaign.msa_rows, (
            int(data["N_msa"]),
            campaign.msa_rows,
        )
        if campaign.template:
            for key in ("template_coords", "template_coords_mask"):
                value = data["input_feature_dict"][key]
                features[key] = value.detach().cpu().float().numpy().copy()
            mask = features["template_coords_mask"]
            assert int(mask.sum()) == campaign.template.slots * campaign.template.points
    assert torch.initial_seed() == seed and torch.cuda.initial_seed() == seed
    if precision == "fp32":
        assert not torch.backends.cudnn.allow_tf32
        assert not torch.backends.cuda.matmul.allow_tf32
    trace: list[str] = []
    msa_trace = None
    with ExitStack() as stack:
        if ordered:
            trace_release(stack, trace)
        if campaign and opt.chunk_size is not None:
            msa_trace = observe_msa(stack, data["input_feature_dict"])
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            result = predict(runner, data)
        finally:
            print(
                "allocator peak MiB",
                name,
                torch.cuda.max_memory_allocated() / 2**20,
                "reserved",
                torch.cuda.max_memory_reserved() / 2**20,
                flush=True,
            )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
    guard.check()
    if ordered:
        assert len(trace) == 600 * ((samples + 4) // 5)
    assert result["coordinate"].shape == (samples, int(data["N_atom"]), 3)
    path = out / str(seed) / "trace" / name
    path.mkdir(parents=True)
    coords = result["coordinate"].detach().cpu().float().numpy()
    assert np.isfinite(coords).all()
    with (path / "coords.bin").open("xb") as f:
        coords.tofile(f)
    seen[seed, name] = dict(
        trajectory_sha256=hashlib.sha256("".join(trace).encode()).hexdigest()
        if ordered
        else "",
        coordinates=gate.digest(path / "coords.bin"),
        prediction_s=elapsed,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
    )
    if conditioned or template:
        with (path / "features.npz").open("xb") as f:
            np.savez(f, **features)
        seen[seed, name]["features"] = gate.digest(path / "features.npz")
    if conditioned or campaign:
        seen[seed, name]["msa_rows"] = int(data["N_msa"])
    if msa_trace is not None:
        seen[seed, name]["msa_trace"] = msa_trace
    print("checked", seed, name, samples, precision, flush=True)
    return result


def observed(runner: Any, data: Any) -> Any:
    try:
        return capture(runner, data)
    except Exception as error:
        # The production runner normally continues after a failed target.
        # An incomplete reference cannot be used, and later rows would be mislabelled.
        raise SystemExit(
            f"Aborting reference capture for {data['sample_name']}: {error}"
        ) from error


try:
    with (
        patch.object(sys, "argv", argv),
        patch.object(release.NucleoInferenceRunner, "predict", observed),
    ):
        release.run()
    assert len(seen) == len(seeds) * len(targets)
    guard.check()
finally:
    guard.close()
    gate.save(out / "guard.json", guard.receipt())
guard.check()
for seed in seeds:
    directory = out / str(seed)
    results = out / "output"
    (directory / "output").symlink_to(results, target_is_directory=True)
    cases = {}
    for name in targets:
        pred = results / name / f"seed_{seed}/predictions"
        names = [
            f"{kind}sample_{i}.{ext}"
            for i in range(samples)
            for kind, ext in [("", "cif"), ("summary_confidence_", "json")]
        ]
        files = {k: gate.digest(pred / f"{name}_seed_{seed}_{k}") for k in names}
        cases[name] = dict(**seen[seed, name], files=files)
    gate.save(
        directory / "result.json",
        dict(**common, status="passed", seed=seed, cases=cases, guard=guard.receipt()),
    )
print("Release verification passed", seeds, targets, flush=True)
