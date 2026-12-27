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
import relax_panel
import summary


def evaluate(
    run: Path, root: Path, *, tm_only: bool = False, relaxed: Path | None = None
) -> list[dict[str, Any]]:
    if relaxed is None:
        selection = json.loads((run / "selected.json").read_bytes())
        if selection != panel.select(run):
            raise ValueError("the selected predictions or their input files changed")
    else:
        selection = relax_panel.screen(run, relaxed)
        run = relaxed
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
        scores: dict[str, tuple[float, ...]] = {}
        for row in chosen["top"] + chosen.get("defaults", []):
            name = row["model"]
            if name in scores:
                continue
            rec = scorer.score_pair(
                run / name, root / entry["path"], target_key=n, tm_only=tm_only
            )
            if not (
                rec.tm.is_ok
                and (tm_only or rec.lddt_ost.is_ok)
                and rec.tm_seqid.is_ok
                and float(rec.tm_seqid) == 1.0
                and rec.n_model_res == spec["length"]
                and rec.n_model_chains == rec.n_ref_chains == 1
                and rec.identity >= 0.85
                and rec.coverage >= 0.85
            ):
                raise ValueError(f"incomplete benchmark score for {name}")
            pair = (float(rec.tm),) if tm_only else (float(rec.tm), float(rec.lddt_ost))
            if not all(math.isfinite(v) and 0 <= v <= 1 for v in pair):
                raise ValueError(f"invalid benchmark score for {name}")
            scores[name] = pair
        top = [scores[r["model"]] for r in chosen["top"]]
        count = len(spec["slots"]) if selection["mode"] == "matched" else 0
        tier = "quick" if selection.get("quick") else "faster"
        if selection.get("runner") == "release":
            tier = "release_quick" if selection.get("quick") else "release_full"
        if relaxed is not None:
            tier += "_relaxed"
            if chosen.get("use_cuda"):
                tier += "_cuda"
            if chosen.get("reuse_hydrogens"):
                tier += "_reuse"
        row = {
            "target": n,
            "length": spec["length"],
            "condition": f"{tier}_template" if count else f"{tier}_msa",
            "templates": count,
        }
        if relaxed is None:
            row["default_tm"] = fmean(scores[r["model"]][0] for r in chosen["defaults"])
        else:
            row["kept"] = len(top)
        if top:
            row["first_tm"] = top[0][0]
            row["best_tm"] = max(v[0] for v in top)
        if top and not tm_only:
            row["best_lddt"] = max(v[1] for v in top)
        for key in summary.METRICS:
            if key in row:
                row[key] = f"{row[key]:.6f}"
        rows.append(row)
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument(
        "--nucleo",
        type=Path,
        default=HERE / "../../../..",
        help="Nucleo checkout with benchmark/scoring and public references",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--relaxed", type=Path, help="score the checked selections from relax_panel.py"
    )
    p.add_argument(
        "--tm-only",
        action="store_true",
        help="run Nucleo's US-align scoring only and omit the lDDT column",
    )
    args = p.parse_args()
    if args.out.exists():
        p.error("choose a fresh score file")
    rows = evaluate(
        args.run.resolve(),
        args.nucleo.resolve(),
        tm_only=args.tm_only,
        relaxed=args.relaxed.resolve() if args.relaxed else None,
    )
    columns = [k for k in summary.COLUMNS if not args.tm_only or k != "best_lddt"]
    if args.relaxed:
        columns[columns.index("default_tm")] = "kept"
    with args.out.open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
