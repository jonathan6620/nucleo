"""Validate the releases and compare all raw draws, including controls."""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIT = HERE.parents[1]
sys.path[:0] = [
    str(HERE),
    str(HERE.parent),
    str(HERE.parent / "fleet"),
    str(KIT / "validation"),
]
from cases import Case, SEED  # noqa: E402
from candidate import Prediction  # noqa: E402
from check_atoms import atoms  # noqa: E402
from decimal_control import audit_pair  # noqa: E402
from evaluate import compare_original, geometry  # noqa: E402
from metrics import check_all_atoms  # noqa: E402
from panel import N, CHECKPOINT, SOURCE, Row, require, sha  # noqa: E402
from receipts import (  # noqa: E402
    CONDITION_PROBE,
    RUNNER,
    SHORT_PROBE,
    load_draws,
    read,
    validate_draws,
)
from score_pairs import verify  # noqa: E402

Batch = dict[str, list[Prediction]]


def reference(root: Path, cases: dict[str, Case]) -> tuple[Row, Batch]:
    folder = root / str(SEED)
    doc = read(folder / "result.json")
    guard = doc["guard"]
    require(
        doc["status"] == "passed"
        and doc["runner"] == RUNNER
        and doc["source_digest"] == SOURCE
        and doc["probe"]
        in {CONDITION_PROBE, SHORT_PROBE, sha(KIT / "validation/reference.py")}
        and doc["checkpoint_sha256"] == CHECKPOINT
        and doc["dtype"] == "fp32"
        and not doc["ordered"]
        and not doc["cudnn_tf32"]
        and doc["allocator_mib"] is None
        and doc["chunk_size"] is None
        and (doc["seed"], doc["samples"]) == (SEED, N)
        and doc["sources"] == {name: case.identity() for name, case in cases.items()}
        and set(doc["cases"]) == set(cases)
        and not guard["failure"]
        and not guard["other_compute_pids"]
        and guard["samples"] > 0
        and guard["minimum_observed_free_bytes"]
        >= guard["required_free_bytes"]
        >= 1024**3,
        "Wrong original model, input, precision, seed, sample count or device guard",
    )
    cmd = doc["cmd"]
    require(cmd[0] == "predict_rna.py" and len(cmd) % 2 == 1, "Wrong release runner")
    settings = dict(zip(cmd[1::2], cmd[2::2], strict=True))
    require(2 * len(settings) == len(cmd) - 1, "Duplicate release option")
    for key in ("--load_checkpoint_dir", "--input_json_path", "--dump_dir"):
        require(settings.pop(key), "Missing capture path")
    require(
        settings
        == {
            "--model_name": "nucleo_post_casp",
            "--load_strict": "True",
            "--use_wandb": "False",
            "--seeds": str(SEED),
            "--sample_diffusion.N_sample": str(N),
            "--data.template.enable_3D": "True",
            "--use_msa": "True",
            "--num_workers": "0",
            "--ranking.top_n": "0",
            "--postprocess.recipe": "none",
            "--dtype": "fp32",
            "--enable_tf32": "False",
            "--triangle_attention": "torch",
            "--triangle_multiplicative": "torch",
        },
        "Changed release settings",
    )
    results = {}
    for name, case in cases.items():
        info = doc["cases"][name]
        require(
            info["msa_rows"] == (14 if case.msa else 2),
            f"Unexpected MSA depth in {name}",
        )
        verify(folder / "trace" / name / "features.npz", info["features"])
        results[name] = load_draws(folder, info, name, N, SEED)
    return doc, results


def compare(case: Case, predictions: Batch, original: Batch) -> Row:
    observed, ref = predictions[case.name], original[case.name]
    validate_draws(N, observed)
    d = compare_original(case.name, observed, ref, length=len(case.seq))
    return check_all_atoms(d, observed, ref, len(atoms(ref[0].path)[0]))


def notation(case: Case, pairs: Row, predictions: Batch, original: Batch) -> list[Row]:
    """Diagnose near-identical structures that miss TM without changing the gate."""
    controls = []
    for row in pairs["rows"]:
        if row["tm"] >= 0.9999 or max(row["c1p"], row["all_atom_rmsd"]) > 0.05:
            continue
        draw = row["draw"]
        (item,) = (p for p in predictions[case.name] if p.draw == draw)
        ref = original[case.name][draw]
        result = audit_pair(item.path, ref.path, row["tm"], len(case.seq))
        controls.append(dict(draw=draw, **result))
    return controls


def change(case: Case, batch: Batch) -> Row:
    """Compare corresponding draws to the same sequence with one input removed."""
    if not case.control:
        return {}
    rows = []
    for p in batch[case.name]:
        (base,) = (q for q in batch[case.control] if q.draw == p.draw)
        rows.append(geometry(p.path, base.path, len(case.seq)))
    return dict(
        control=case.control,
        min_tm=min(r["tm"] for r in rows),
        max_c1p=max(r["c1p"] for r in rows),
    )
