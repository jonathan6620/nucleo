"""Score an already selected native run with Nucleo's benchmark/scoring."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import sys
from pathlib import Path
from statistics import fmean
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import panel
import summary


def evaluate(run: Path, root: Path) -> list[dict[str, Any]]:
    selection = json.loads((run / "selected.json").read_bytes())
    if selection != panel.select(run):
        raise ValueError("the selected predictions or their input files changed")
    # No reference is opened until the confidence-only selection is verified.
    sys.path.insert(0, str(root / "benchmark"))
    scorer = importlib.import_module("scoring.score")
    if (
        not scorer.__file__
        or Path(scorer.__file__).resolve()
        != (root / "benchmark/scoring/score.py").resolve()
    ):
        raise ValueError("use the requested Nucleo checkout for scoring")
    rows = []
    for n, chosen in selection["choices"].items():
        spec = panel.PANEL[n]
        entry = spec["reference"]
        panel.checked(root, entry)
        scores: dict[str, tuple[float, float]] = {}
        for row in chosen["top"] + chosen["defaults"]:
            name = row["model"]
            if name in scores:
                continue
            rec = scorer.score_pair(run / name, root / entry["path"], target_key=n)
            if not (
                rec.tm.is_ok
                and rec.lddt_ost.is_ok
                and rec.tm_seqid.is_ok
                and float(rec.tm_seqid) == 1.0
                and rec.n_model_res == spec["length"]
                and rec.n_model_chains == rec.n_ref_chains == 1
                and rec.identity >= 0.85
                and rec.coverage >= 0.85
            ):
                raise ValueError(f"incomplete benchmark score for {name}")
            pair = (float(rec.tm), float(rec.lddt_ost))
            if not all(math.isfinite(v) and 0 <= v <= 1 for v in pair):
                raise ValueError(f"invalid benchmark score for {name}")
            scores[name] = pair
        top = [scores[r["model"]] for r in chosen["top"]]
        defaults = [scores[r["model"]][0] for r in chosen["defaults"]]
        count = len(spec["slots"]) if selection["mode"] == "matched" else 0
        row = {
            "target": n,
            "length": spec["length"],
            "condition": "faster_template" if count else "faster_msa",
            "templates": count,
            "default_tm": fmean(defaults),
            "first_tm": top[0][0],
            "best_tm": max(v[0] for v in top),
            "best_lddt": max(v[1] for v in top),
        }
        for key in summary.METRICS:
            row[key] = f"{row[key]:.6f}"
        rows.append(row)
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument(
        "--nucleo",
        type=Path,
        default=HERE.parents[3],
        help="Nucleo checkout with benchmark/scoring and public references",
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("choose a fresh score file")
    rows = evaluate(args.run.resolve(), args.nucleo.resolve())
    with args.out.open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=summary.COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
