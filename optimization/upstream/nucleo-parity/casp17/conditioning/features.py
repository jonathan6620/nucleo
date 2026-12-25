"""Check C++ contact features and template geometry against captured Nucleo inputs."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cases import Case  # noqa: E402
from panel import Row, require, sha, write  # noqa: E402

Array = np.ndarray[Any, Any]


def build_model(exe: Path, case: Case, directory: Path) -> Path:
    """Use the branch's no-weights CLI in the same checkout as cf-af3."""
    job = directory / "input.json"
    dst = directory / "model"
    write(job, case.native().af3())
    subprocess.run(
        [
            str(exe.resolve(strict=True)),
            "af3-featurise",
            str(dst),
            "--no-weights",
            "--family=nucleo1",
            f"--seed={case.seed}",
            *(["--max-msa=1"] if case.single_query else []),
            f"--job={job}",
        ],
        cwd=directory,
        timeout=90,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    return dst


def export(exe: Path, case: Case, directory: Path) -> dict[str, Array]:
    return read_features(build_model(exe, case, directory), case)


def read_features(dst: Path, case: Case) -> dict[str, Array]:
    blob = (dst / "model.bin").read_bytes()
    fields = {}
    for line in (dst / "model.idx").read_text().splitlines():
        kind, name, *tokens = line.split()
        if (
            not name.startswith(("batch.contactMap", "batch.rnaTemplate"))
            and name != "batch.tokens"
        ):
            continue
        require(name not in fields, "Duplicate feature")
        if kind == "m":
            require(
                len(tokens) == 1 and float(tokens[0]).is_integer(), "Unexpected scalar"
            )
            fields[name] = np.asarray(float(tokens[0]))
        else:
            start, count = map(int, tokens)
            require(
                kind == "t" and start >= 0 and count == len(case.seq) ** 2,
                "Unexpected matrix",
            )
            fields[name] = np.frombuffer(
                blob, dtype="<f4", offset=4 * start, count=count
            ).reshape(len(case.seq), -1)
            require(np.isfinite(fields[name]).all(), f"Nonfinite {name}")
    require(
        float(fields.pop("batch.tokens")) == len(case.seq), "Unexpected sequence length"
    )
    return fields


def distances(coords: Array, mask: Array) -> tuple[Array, Array]:
    # The C++ branch packs pairwise distances directly. This tests its
    # input mapping, independent of torch.cdist's algorithm above 25 nt.
    delta = coords[:, None, :] - coords[None, :, :]
    d = np.sqrt(np.sum(np.square(delta.astype(np.float64)), axis=-1).astype(np.float32))
    d *= np.outer(mask, mask)
    bins = np.zeros_like(d)
    for i in range(39):
        low = 3.25 + 1.25 * i
        bins[(low < d) & (d < low + 1.25)] = i + 1
    return d, bins


def compare(case: Case, original: dict[str, Array], native: dict[str, Array]) -> Row:
    n = len(case.seq)
    blank = np.zeros((n, n), dtype=np.float32)
    raw_mask = original.get("contact_map_mask", blank)
    require(np.isin(raw_mask, (0, 1)).all(), "Invalid reference contact mask")
    mask = raw_mask > 0
    values = original.get("contact_map", blank) * mask
    for item in (mask, values):
        require(
            item.shape == (n, n)
            and np.array_equal(item, item.T)
            and not item.diagonal().any(),
            "Invalid original contacts",
        )
    ncontacts = int(mask.sum()) // 2
    expected = {"HairpinSS": 14, "KnotSS": 9, "Signed": 5, "Priority": 5}.get(
        case.name, 0
    )
    contact_diff = int(
        np.count_nonzero(native.get("batch.contactMap", blank) != values)
    )
    mask_diff = int(np.count_nonzero(native.get("batch.contactMapMask", blank) != mask))
    coords = original.get("template_coords", np.empty((0, n, 3), dtype=np.float32))
    masks = original.get("template_coords_mask", np.empty((0, n), dtype=np.float32))
    require(
        coords.shape == (len(masks), n, 3)
        and masks.shape == (len(masks), n)
        and np.isin(masks, (0, 1)).all()
        and np.isfinite(coords[masks > 0]).all(),
        "Invalid reference template",
    )
    coverage = []
    nslots = int(native.get("batch.rnaTemplates", 0))
    max_delta = 0.0
    wrong_bins = 0
    for i, (xyz, keep) in enumerate(zip(coords, masks, strict=True)):
        if not keep.any():
            continue
        coverage.append(int(keep.sum()))
        d, b = distances(np.where(keep[:, None], xyz, 0), keep)
        base = f"batch.rnaTemplate.{i}."
        if base + "distance" not in native or base + "bin" not in native:
            raise ValueError(f"Missing slot {i} in {case.name}")
        max_delta = max(max_delta, float(np.max(np.abs(native[base + "distance"] - d))))
        wrong_bins += int(np.count_nonzero(native[base + "bin"] != b))
    expected_slots = [s.count("ATOM  ") for s in case.template_slots()]
    checks = dict(
        contacts=ncontacts == expected and contact_diff == mask_diff == 0,
        slots=nslots == len(coverage) and coverage == expected_slots,
        distances=max_delta <= 1e-5,
        bins=wrong_bins == 0,
    )
    return dict(
        passed=all(checks.values()),
        checks=checks,
        known_pairs=ncontacts,
        wrong_contact_entries=contact_diff,
        wrong_mask_entries=mask_diff,
        covered_tokens=coverage,
        max_distance_delta=max_delta,
        wrong_bins=wrong_bins,
    )


def assess(case: Case, exe: Path, path: Path, digest: str) -> Row:
    require(sha(path) == digest, "Changed release feature capture")
    with (
        tempfile.TemporaryDirectory() as tmp,
        np.load(path, allow_pickle=False) as data,
    ):
        return compare(case, dict(data), export(exe, case, Path(tmp)))
