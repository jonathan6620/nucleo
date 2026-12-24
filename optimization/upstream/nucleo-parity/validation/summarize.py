"""Reduce hash-checked score_pairs.py files without mixing sample counts or builds."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

Row = dict[str, Any]


def mean(values: list[float]) -> float:
    return round(statistics.fmean(values), 9)


def stats(rows: list[Row]) -> dict[str, Any]:
    grouped: dict[tuple[int, str], list[Row]] = defaultdict(list)
    for r in rows:
        grouped[r["seed"], r["target"]].append(r)
    same = [r["against_impl"] for r in rows]
    worst = max(rows, key=lambda r: r["against_impl"]["rmsd_c1p_kabsch"])
    info: dict[str, Any] = dict(
        pairs=len(rows),
        jobs=len(grouped),
        min_tm=min(r["tm"] for r in same),
        mean_tm=mean([r["tm"] for r in same]),
        mean_c1p_rmsd=mean([r["rmsd_c1p_kabsch"] for r in same]),
        max_c1p_rmsd=worst["against_impl"]["rmsd_c1p_kabsch"],
        worst_rmsd=dict(target=worst["target"], seed=worst["seed"], draw=worst["draw"]),
        matched_ranks=sum(r["candidate_rank"] == r["rank"] for r in rows),
        matched_first=sum(r["candidate_rank"] == r["rank"] == 0 for r in rows),
        max_abs_confidence_delta={
            key: round(
                max(
                    abs(float(a) - float(b))
                    for a, b in (r["confidence"][key] for r in rows)
                ),
                9,
            )
            for key in rows[0]["confidence"]
        },
    )
    for method, rank in (("torch", "rank"), ("cuda", "candidate_rank")):
        # Compare the same number of draws per target and seed. The best by
        # experimental TM is an oracle and differs from the predicted rank 0.
        best = [max(g, key=lambda r: r[method]["tm"])[method] for g in grouped.values()]
        info[method] = dict(
            all_tm=mean([r[method]["tm"] for r in rows]),
            selected_tm=mean([r[method]["tm"] for r in rows if r[rank] == 0]),
            best_tm=mean([r["tm"] for r in best]),
            c1p_rmsd_at_best_tm=mean([r["rmsd_c1p_kabsch"] for r in best]),
        )
    return info


def limits(summary: dict[str, Any]) -> dict[str, bool]:
    return dict(
        tm=summary["min_tm"] >= 0.9999,
        c1p=summary["max_c1p_rmsd"] <= 0.05,
        ranks=summary["matched_ranks"] == summary["pairs"],
        **confidence_limits(summary["max_abs_confidence_delta"]),
    )


def confidence_limits(c: dict[str, float]) -> dict[str, bool]:
    return dict(
        clash=c["has_clash"] == 0,
        rank_score=c["ranking_score"] <= 0.0001,
        plddt=c["plddt"] <= 0.05,
        ptm=max(c["ptm"], c["iptm"], c["ptm_rna"]) <= 0.001,
    )


def combine(files: list[Path], precision: str) -> dict[str, Any]:
    rows: list[Row] = []
    fixed: dict[str, Any] = {}
    receipt = []
    observed: set[tuple[str, int]] = set()
    for file in files:
        data = file.read_bytes()
        r = json.loads(data)
        label = {
            key: r[key]
            for key in (
                "native_binary",
                "torch_version",
                "runner",
                "checkpoint",
                "samples",
                "ordered",
            )
        }
        label["flags"] = [
            x for x in r["settings"] if not x.startswith(("--seed=", "--seeds="))
        ]
        if fixed and fixed != label:
            raise ValueError(f"Incompatible settings in {file}")
        fixed = label
        if r["original_dtype"] not in (precision, None):
            raise ValueError(f"Mixed reference precision in {file}")
        if precision == "fp32" and r.get("cudnn_tf32") is True:
            raise ValueError(f"Unexpected TF32 in {file}")
        n = r["samples"]
        batch = []
        for name, _ in r["jobs"]:
            group = [v for v in r["rows"] if v["target"] == name]
            seed = group[0]["seed"]
            if (name, seed) in observed:
                raise ValueError(f"Duplicate job {seed}, {name}")
            observed.add((name, seed))
            if any(
                v["seed"] != seed
                or v["against_impl"]["coverage"] != 1
                or v["against_impl"]["identity"] != 1
                for v in group
            ):
                raise ValueError("Incomplete correspondence")
            for key in ("draw", "rank", "candidate_rank"):
                if sorted(v[key] for v in group) != list(range(n)):
                    raise ValueError(f"{name} incorrect {key}")
            batch.extend(group)
        if len(batch) != len(r["rows"]):
            raise ValueError("Unmatched jobs")
        rows.extend(batch)
        receipt.append(
            dict(
                name=file.name,
                sha256=hashlib.sha256(data).hexdigest(),
                original_probe=r["original_probe"],
                native_s=round(r["wall_s"], 4),
                min_free_mib=r["guard"]["min_free_mib"],
                maps_checked=r["guard"]["maps_checked"],
                observed_streams=r["verified_streams"],
            )
        )
    summary = stats(rows)
    by_seed = {
        s: stats([r for r in rows if r["seed"] == s])
        for s in sorted({r["seed"] for r in rows})
    }
    by_target = {
        s: stats([r for r in rows if r["target"] == s])
        for s in sorted({r["target"] for r in rows})
    }
    columns = [
        "target",
        "seed",
        "draw",
        "rank",
        "candidate_rank",
        "tm_to_original",
        "c1p_rmsd_to_original",
        "original_tm_to_reference",
        "native_tm_to_reference",
        "original_rank_score",
        "native_rank_score",
    ]
    data_rows = [
        [
            r["target"],
            r["seed"],
            r["draw"],
            r["rank"],
            r["candidate_rank"],
            r["against_impl"]["tm"],
            r["against_impl"]["rmsd_c1p_kabsch"],
            r["torch"]["tm"],
            r["cuda"]["tm"],
            *r["confidence"]["ranking_score"],
        ]
        for r in rows
    ]
    return dict(
        settings=fixed,
        reference_precision=precision,
        summary=summary,
        agreement=limits(summary),
        receipts=receipt,
        by_seed=by_seed,
        by_target=by_target,
        columns=columns,
        draws=data_rows,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--precision", choices=("fp32", "bf16"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Enforce the documented paired numerical tolerances",
    )
    args = parser.parse_args()
    report = combine(args.files, args.precision)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(report["summary"], sort_keys=True))
    if args.check and not all(report["agreement"].values()):
        raise SystemExit(f"Agreement checks failed: {report['agreement']}")


if __name__ == "__main__":
    main()
