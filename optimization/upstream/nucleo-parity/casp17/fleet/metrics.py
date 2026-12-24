"""Numerical checks for the archived file and the aligned FP32 replay."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from campaigns import Campaign
from candidate import Prediction
from check_atoms import atoms
from evaluate import compare_original, geometry
from panel import CONFIDENCE, TARGETS, Row, require, sha
from summarize import confidence_limits


def strict_geometry(pair: Row) -> bool:
    return bool(0.9999 <= pair["tm"] <= 1 and 0 <= pair["c1p"] <= 0.05)


def direct(
    case: Campaign, candidates: list[Prediction], oracle: list[Prediction]
) -> Row:
    """Account for each original draw, including the second diffusion chunk."""
    result = compare_original(case.target, candidates, oracle, case.samples)
    return check_all_atoms(result, candidates, oracle, case.atoms + 1)


def check_all_atoms(
    result: Row, candidates: list[Prediction], oracle: list[Prediction], atom_count: int
) -> Row:
    from scoring import score

    for row, ref in zip(result["rows"], oracle, strict=True):
        (candidate,) = (item for item in candidates if item.draw == ref.draw)
        labels, p = atoms(candidate.path)
        expected, q = atoms(ref.path)
        require(
            labels == expected and len(labels) == atom_count,
            "Atom names, count, or order differ",
        )
        require(np.array_equal(p[:, 4], q[:, 4]), "Unexpected occupancy")
        row["all_atom_rmsd"] = round(float(score._kabsch_rmsd(p[:, :3], q[:, :3])), 6)
        row["max_b_delta"] = round(float(np.abs(p[:, 3] - q[:, 3]).max()), 5)
    worst = max(row["all_atom_rmsd"] for row in result["rows"])
    result["summary"].update(
        max_all_atom_rmsd=worst,
        atoms_per_sample=atom_count,
        max_b_delta=max(row["max_b_delta"] for row in result["rows"]),
    )
    result["checks"]["all_atoms"] = worst <= 0.05
    result["checks"]["atom_plddt"] = result["summary"]["max_b_delta"] <= 0.05
    result["passed"] = all(result["checks"].values())
    return result


def fingerprint(case: Campaign, candidates: list[Prediction], archived: Path) -> Row:
    """Use only rank, confidence and public-reference scores for a portable smoke test."""

    def one(item: Prediction) -> Row:
        labels, _ = atoms(item.path)
        require(len(labels) == case.atoms + 1, "Wrong atom count")
        return dict(
            draw=item.draw,
            rank=item.rank,
            confidence={k: float(item.confidence[k]) for k in CONFIDENCE},
            **geometry(item.path, archived, TARGETS[case.target]),
        )

    with ThreadPoolExecutor(4) as pool:
        rows = list(
            pool.map(
                one,
                sorted(candidates, key=lambda p: p.draw if p.draw is not None else -1),
            )
        )
    return dict(
        name=case.name,
        seed=case.seed,
        msa_sha256=case.msa_sha,
        archived_sha256=sha(archived),
        rows=rows,
    )


def smoke(case: Campaign, report: Row, reference: Row) -> Row:
    """Triage only. Agreement of two scores to a third structure cannot prove parity."""
    for key in ("name", "seed", "msa_sha256", "archived_sha256"):
        require(report[key] == reference[key], f"Wrong smoke reference {key}")
    rows = report["rows"]
    refs = reference["rows"]
    require(len(rows) == len(refs) == case.samples, "Incomplete smoke report")
    require(
        all(
            sorted(r["rank"] for r in group) == list(range(case.samples))
            for group in (rows, refs)
        ),
        "Invalid smoke ranks",
    )
    require(
        all(
            0 <= r["tm"] <= 1
            and 0 <= r["c1p"] < math.inf
            and all(math.isfinite(r["confidence"][k]) for k in CONFIDENCE)
            for r in [*rows, *refs]
        ),
        "Invalid smoke measurement",
    )
    pairs = list(zip(rows, refs, strict=True))
    require(
        all(a["draw"] == b["draw"] == i for i, (a, b) in enumerate(pairs)),
        "Wrong smoke draw order",
    )
    fields = {
        k: max(abs(p["confidence"][k] - r["confidence"][k]) for p, r in pairs)
        for k in CONFIDENCE
    }
    matches = sum(p["rank"] == r["rank"] for p, r in pairs)
    delta = {k: max(abs(p[k] - r[k]) for p, r in pairs) for k in ("tm", "c1p")}
    # Share the existing confidence tolerances. These geometry tolerances
    # measure the change of each score against one fixed *third* structure.
    checks = confidence_limits(fields)
    checks["ranks"] = matches == case.samples
    checks.update(tm_delta=delta["tm"] <= 0.001, c1p_delta=delta["c1p"] <= 0.005)
    return dict(
        checks=checks,
        passed=all(checks.values()),
        matched_ranks=matches,
        max_abs_confidence_delta=fields,
        max_abs_score_delta=delta,
    )
