"""Validation shared by live and offline CASP17 base and server evaluations."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIT = HERE.parents[1]
sys.path[:0] = [str(HERE.parent), str(KIT / "validation"), str(KIT)]
from campaigns import MEMBERS, Campaign  # noqa: E402
from long_cases import POOLS, LongCampaign  # noqa: E402
from candidate import Prediction, read_prepared, release_files  # noqa: E402
from panel import CONFIDENCE, SOURCE, Row, require, sha, write  # noqa: E402
from predict import Job  # noqa: E402

# A different zstd version can compress the same records differently.
COMPRESSED = "b7e740ec22ff00097eb70077a0e1527581abf562c7c976201fcd5589a7c57a9c"
PDB1_COMPRESSED = "26157d999917d676686c099496f50e304f82f22e6e006f6c46d92376597172f0"
PDB2_COMPRESSED = "fd8c8d9ed96e548a173e9d1248a39d03f933d448012494daf93c9c3980466216"
RUNNER = "e4596f5379535c3ad12e7e700cfafbe3442b11baafab5b8bc64cc00c295894c8"
# The original Distilled-2 captures predate the optional conditioning panel.
FLEET_PROBE = "7640f632feabd251221dcce56aca4332fcac4e1ea17f3bcfdc1fdc2e10f8752a"
# Each saved reference can use only a probe that implemented that profile.
PDB2_SERVER_PROBE = "448e5a5ba3cf825ab008142493e925a9d58bee6e3e2498ad29ff84335d13224d"
CONDITION_PROBE = "43cbc28df701177adf6adc5636eca1783e2413844263b26c81a4d1078c125c7d"
SHORT_PROBE = "4cfcb1964e3dda38b1c497907fe7e2552bef72f6db96759e23cad2c88a150bc8"
SCORER = "42fa579004f07997d1753bb409fa16bb9c446b8f9ed63e0421d8150460a42d50"
LONG_SMOKE = "27c861c138fb4174dfbb68865e980361f5ecf9eb5eaa93e40081f1bc5e935637"
SMOKE = {
    "R2452Base": "1698d43c46e5938232b78ad5526fa929c22d2fe8e8aa85437520eb1b3246758a",
    "R2454Base": "cdb6736d512f9900b7fad95b9f67d15e8a18e0d6ba5d78840a4e3d23e1446841",
    "R2454RegA": "b3d895ccb6073907901620dd92d3e8c640b61292f93e5d5340697fa145dbec1f",
    "R2452Core": "e05a171f074a5172bdadeb22f9e9236c1dd55d93f90cb6251f9fb1b467e4c809",
    "R2452Ext": "1f3542956e2a49fc7a9fcb6b857c4d06bba198dfd430e39855a6955a001019cb",
    "R2454": "12ec32b62e91029cf0f52cb278b63edf02737ca56bad8c3318907a7451daa352",
    "R2452": "c9cfaff7dba41783a2ce5de491c59763fbc2713de4ca311e4ffd130d7b98b431",
}


def read(path: Path) -> Row:
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError(f"Expected an object in {path}")
    return value


def score_fixture(case: Campaign) -> Row:
    if isinstance(case, LongCampaign):
        path = HERE / "long-smoke.json"
        require(sha(path) == LONG_SMOKE, "Long score-only control changed")
        controls = read(path)
        require(set(controls) == set(POOLS), "Incomplete long score panel")
        fixture: Row = controls[case.key]
        return fixture
    path = HERE / f"{case.key}.json"
    require(sha(path) == SMOKE[case.key], "Score-only control changed")
    return read(path)


def check_scorer(repo: Path) -> str:
    names = ("__init__", "align", "contract", "exclusions", "prep", "score", "tools")
    paths = [repo / "benchmark/scoring" / f"{name}.py" for name in names]
    table = "".join(f"{p.name} {sha(p)}\n" for p in paths)
    require(
        hashlib.sha256(table.encode()).hexdigest() == SCORER,
        "Expected the Nucleo v1.0.4 scoring modules",
    )
    return SCORER


def check_weights(weights: Path, case: Campaign) -> str:
    expected = case.weight_receipt
    require(
        [m.receipt for m in MEMBERS.values() if (weights / m.receipt).exists()]
        == [expected],
        f"Need only the {case.member} weight receipt",
    )
    info = read(weights / expected)
    blob = weights / "nucleo1.bin.zst"
    compressed = sha(blob)
    require(
        info
        == dict(
            checkpoint_sha256=case.checkpoint_sha,
            raw_sha256=case.raw_sha,
            compressed_sha256=compressed,
            templates=bool(case.template),
        ),
        f"{case.member} weight receipt or blob differs",
    )
    known = {
        "PDB-1": PDB1_COMPRESSED,
        "PDB-2": PDB2_COMPRESSED,
        "Distilled-2": COMPRESSED,
    }
    if compressed != known[case.member]:
        verify_blob(blob, case.raw_sha)
    return compressed


def verify_blob(blob: Path, expected: str) -> None:
    with subprocess.Popen(["zstd", "-qdc", str(blob)], stdout=subprocess.PIPE) as child:
        if child.stdout is None:
            raise RuntimeError("Missing decompression stream")
        digest = hashlib.sha256()
        while chunk := child.stdout.read(8 << 20):
            digest.update(chunk)
        require(
            child.wait(timeout=60) == 0 and digest.hexdigest() == expected,
            "Unexpected uncompressed weights",
        )


def validate_predictions(case: Campaign, predictions: list[Prediction]) -> None:
    validate_draws(case.samples, predictions)


def validate_draws(samples: int, predictions: list[Prediction]) -> None:
    indices = list(range(samples))
    require(
        sorted(p.rank for p in predictions) == indices
        and sorted(p.draw for p in predictions if p.draw is not None) == indices,
        "Missing or duplicate campaign draws or ranks",
    )
    for pred in predictions:
        require(
            all(math.isfinite(float(pred.confidence[k])) for k in CONFIDENCE),
            "Non-finite confidence",
        )
        require(
            0 <= float(pred.confidence["plddt"]) <= 100
            and all(
                0 <= float(pred.confidence[k]) <= 1 for k in ("ptm", "iptm", "ptm_rna")
            )
            and float(pred.confidence["has_clash"]) in (0, 1),
            "Out-of-range confidence",
        )
    scores = [
        float(p.confidence["ranking_score"])
        for p in sorted(predictions, key=lambda p: p.rank)
    ]
    require(scores == sorted(scores, reverse=True), "Ranking scores are out of order")


# Primary long-pool captures predate the observer for sampled MSA indices.
LONG_PRIMARY = "c598d8d5f03a9265eb8b1efa92e26b481828ec37358d347001742e3f288828b8"


def check_reference(case: Campaign, run: Row, dtype: str) -> None:
    guard = run["guard"]
    probes = {sha(KIT / "validation/reference.py")}
    if case.member == "Distilled-2":
        probes.update((FLEET_PROBE, CONDITION_PROBE))
    if not isinstance(case, LongCampaign):
        probes.add(SHORT_PROBE)
    else:
        probes.add(LONG_PRIMARY)
    if (
        case.member == "PDB-2"
        and case.group == "server"
        and not isinstance(case, LongCampaign)
    ):
        probes.add(PDB2_SERVER_PROBE)
    require(
        dtype in ("fp32", "bf16")
        and run["status"] == "passed"
        and run["runner"] == RUNNER
        and run["source_digest"] == SOURCE
        and run["probe"] in probes
        and run["checkpoint_sha256"] == case.checkpoint_sha
        and run["seed"] == case.seed
        and run["samples"] == case.samples
        and run["campaign"] == case.name
        and run["dtype"] == dtype
        and not run["ordered"]
        and (dtype != "fp32" or not run["cudnn_tf32"])
        and run["sources"] == {case.target: case.input_sha}
        and run["msa_sha256"] == case.msa_sha
        and run.get("template_sha256") == case.template_sha
        and set(run["cases"]) == {case.target}
        and not guard["failure"]
        and not guard["other_compute_pids"]
        and guard["samples"] > 0
        and guard["minimum_observed_free_bytes"]
        >= guard["required_free_bytes"]
        >= 1024**3,
        "Wrong or incomplete Nucleo v1.0.4 reference",
    )
    args = run["cmd"]
    require(
        args[0] == "predict_rna.py" and len(args) % 2 == 1, "Invalid capture command"
    )
    options = dict(zip(args[1::2], args[2::2], strict=True))
    require(len(options) * 2 == len(args) - 1, "Duplicate capture option")
    for path in ("--load_checkpoint_dir", "--input_json_path", "--dump_dir"):
        require(bool(options.pop(path)), "Missing capture path")
    expected = {
        "--model_name": case.member,
        "--use_wandb": "False",
        "--load_strict": "True",
        "--seeds": str(case.seed),
        "--sample_diffusion.N_sample": str(case.samples),
        "--model.N_cycle": "4",
        "--override_ckpt_config": "true",
        "--use_msa": str(bool(case.msa_sha)),
        "--data.template.enable_3D": str(bool(case.template)),
        "--num_workers": "0",
        "--ranking.top_n": "0",
        "--postprocess.recipe": "none",
    }
    if isinstance(case, LongCampaign):
        require(run["chunk_size"] == 64, "Wrong reference chunk size")
        expected["--infer_setting.chunk_size"] = "64"
    if dtype == "fp32":
        expected.update(
            {
                "--dtype": "fp32",
                "--enable_tf32": "False",
                "--triangle_attention": "torch",
                "--triangle_multiplicative": "torch",
            }
        )
    require(options == expected, "Wrong capture settings")


def original(case: Campaign, root: Path, dtype: str = "fp32") -> list[Prediction]:
    folder = root / str(case.seed)
    run = read(folder / "result.json")
    check_reference(case, run, dtype)
    info = run["cases"][case.target]
    if case.member != "Distilled-2" or "msa_rows" in info:
        require(info["msa_rows"] == case.msa_rows, "Wrong MSA depth")
    if case.template:
        require(
            sha(folder / "trace" / case.target / "features.npz") == info["features"],
            "Changed template features",
        )
    return load_draws(
        folder, run["cases"][case.target], case.target, case.samples, case.seed
    )


def load_draws(
    folder: Path, info: Row, name: str, samples: int, seed: int
) -> list[Prediction]:
    from score_pairs import order, verify

    ranked = release_files(folder / "output", name, samples, seed)
    for p in ranked:
        verify(p.path, info["files"][f"sample_{p.rank}.cif"])
        summary = f"summary_confidence_sample_{p.rank}.json"
        verify(
            p.path.with_name(f"{name}_seed_{seed}_{summary}"),
            info["files"][summary],
        )
    trace = folder / "trace" / name / "coords.bin"
    verify(trace, info["coordinates"])
    ranks = order(trace, [p.path for p in ranked])
    result = [
        Prediction(ranked[r].path, r, i, ranked[r].confidence)
        for i, r in enumerate(ranks)
    ]
    validate_draws(samples, result)
    return result


def batch_hashes(directory: Path) -> dict[str, str]:
    return {
        p.relative_to(directory).as_posix(): sha(p)
        for p in sorted(directory.rglob("*"))
        if p.is_file() and p.name != "receipt.json"
    }


def check_native(case: Campaign, process: Row) -> None:
    require(
        process["flags"] == case.native_flags()
        and process["sampler_confirmations"] == 1,
        "Wrong native settings or fallback to a different sampler",
    )
    guard = process["guard"]
    if guard is not None:
        require(
            guard["min_free_mib"] >= 1024 and guard["maps_checked"] > 0,
            "Incomplete native GPU guard",
        )


def record(case: Campaign, directory: Path, process: Row, weights: str) -> None:
    check_native(case, process)
    require(
        process["compressed_weights_sha256"] == weights, "Weights changed during run"
    )
    write(
        directory / "receipt.json",
        dict(
            name=case.name,
            checkpoint_sha256=case.checkpoint_sha,
            raw_sha256=case.raw_sha,
            template_sha256=case.template_sha,
            process=process,
            files=batch_hashes(directory),
        ),
    )


def replay(
    case: Campaign, directory: Path, jobs: list[Job]
) -> tuple[list[Prediction], Row]:
    info = read(directory / "receipt.json")
    require(
        info["name"] == case.name
        and info["checkpoint_sha256"] == case.checkpoint_sha
        and info["raw_sha256"] == case.raw_sha
        and info.get("template_sha256") == case.template_sha,
        "Wrong replay profile",
    )
    process = info["process"]
    check_native(case, process)
    require(
        info["files"] == batch_hashes(directory)
        and sha(directory / "log") == process["log_sha256"]
        and (directory / "log")
        .read_text()
        .count(f"nucleo1: release RNA conformers, first seed {case.seed}\n")
        == 1,
        "Replay data changed",
    )
    data = read_prepared(directory, jobs, case.samples)
    return data[case.target], process
