"""Validate the matched, reversed, stock, replay and repeat reports. Export only measurements."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_conditioning as check  # noqa: E402
from cases import SEED, panel  # noqa: E402
from panel import (  # noqa: E402
    CHECKPOINT,
    CONFIDENCE,
    N,
    QUICK,
    RELEASE,
    Row,
    require,
    sha,
    summarize_draws,
    write,
)
from prepare_nucleo import CONDITION_RAW  # noqa: E402
from receipts import CONDITION_PROBE, SCORER, SHORT_PROBE, batch_hashes, read  # noqa: E402
from summarize import limits  # noqa: E402


def passed(p: Row) -> bool:
    tests = limits(
        dict(
            min_tm=p["tm"],
            max_c1p_rmsd=p["c1p"],
            pairs=1,
            matched_ranks=int(p["rank"] == p["original_rank"]),
            max_abs_confidence_delta=p["abs_delta"],
        )
    )
    return (
        all(tests.values())
        and 0 <= p["all_atom_rmsd"] <= 0.05
        and 0 <= p["max_b_delta"] <= 0.05
    )


def totals(run: Row) -> Row:
    draws = []
    controls = []
    failed = []
    for name, case in run["targets"].items():
        data = case["paired"]
        rows = data["rows"]
        summary = summarize_draws(rows)
        summary.update(
            max_all_atom_rmsd=max(r["all_atom_rmsd"] for r in rows),
            max_b_delta=max(r["max_b_delta"] for r in rows),
            atoms_per_sample=data["summary"]["atoms_per_sample"],
        )
        checks = limits(summary)
        checks.update(
            all_atoms=summary["max_all_atom_rmsd"] <= 0.05,
            atom_plddt=summary["max_b_delta"] <= 0.05,
        )
        ok = all(passed(r) for r in rows)
        features = case["features"]
        require(
            summary == data["summary"]
            and checks == data["checks"]
            and data["passed"] is ok
            and case["short_target"]
            and ((features is None) == (run["mode"] == "repeat"))
            and (
                features is None
                or features["passed"] is all(features["checks"].values())
            )
            and case["passed"] is (ok and (features is None or features["passed"])),
            f"Inconsistent comparisons for {name}",
        )
        if not case["passed"]:
            failed.append(name)
        for diag in case["notation_control"]:
            row = rows[diag["draw"]]
            require(
                row["tm"] == diag["official_tm"] < 0.9999, "Misplaced TM diagnostic"
            )
            controls.append(dict(case=name, **diag))
        draws.extend(rows)
    process = run["native"].get("process")
    if process and process["sampler_confirmations"] != len(run["targets"]):
        failed.append("release_sampler")
    require(
        run["failed_checks"] == failed and run["passed"] is (not failed),
        "Wrong gate verdict",
    )
    return dict(
        passed=run["passed"],
        failed_checks=failed,
        pairs=len(draws),
        numerical_passes=sum(map(passed, draws)),
        matched_ranks=sum(p["rank"] == p["original_rank"] for p in draws),
        min_tm=min(p["tm"] for p in draws),
        max_c1p_rmsd=max(p["c1p"] for p in draws),
        max_all_atom_rmsd=max(p["all_atom_rmsd"] for p in draws),
        max_b_delta=max(p["max_b_delta"] for p in draws),
        max_abs_confidence_delta={
            k: max(p["abs_delta"][k] for p in draws) for k in CONFIDENCE
        },
        notation_control=controls,
        sampler_confirmations=process["sampler_confirmations"] if process else None,
    )


def verified_files(root: Path, expected: Row) -> dict[str, str]:
    receipt = read(root / "receipt.json")
    files = batch_hashes(root)
    require(
        receipt.pop("files") == files and receipt == expected, "Changed native batch"
    )
    return {k: v for k, v in files.items() if Path(k).name.startswith("fold_sample")}


def audit(runs: Path, records: Path) -> Row:
    names = ("matched", "reverse", "stock", "replay", "repeat")
    paths = {k: runs / k / "report.json" for k in names}
    live, rev, stock, replay, repeat = (read(p) for p in paths.values())
    cases = panel(records)
    identity = {name: case.identity() for name, case in cases.items()}
    base = dict(
        release=RELEASE,
        checkpoint_sha256=CHECKPOINT,
        seed=SEED,
        samples=N,
        passes=10,
        steps=200,
        precision="fp32",
        scorer_sha256=SCORER,
        usalign=live["usalign"],
        reference_sha256=live["reference_sha256"],
        reference_source_sha256=live["reference_source_sha256"],
    )
    require(
        live["reference_source_sha256"]
        in {CONDITION_PROBE, SHORT_PROBE, sha(check.KIT / "validation/reference.py")},
        "Unrecognized original capture version",
    )
    for run in (live, rev, stock, replay, repeat):
        require(
            all(run[k] == v for k, v in base.items())
            and list(run["targets"]) == list(cases),
            "Mixed original, scorer or panel",
        )
    require(
        live["mode"] == "native"
        and replay["mode"] == "replay"
        and repeat["mode"] == "repeat"
        and repeat["native"]["original_sha256"] != base["reference_sha256"],
        "Need a live run, native replay and independent repeat",
    )
    native = live["native"]
    build = native["process"]["binary_sha256"]
    require(
        stock["native"]["process"]["binary_sha256"] != build
        and rev["native"]["process"]["binary_sha256"] == build,
        "Wrong controls",
    )
    for run in (live, rev, stock):
        source = run["native"]
        order = list(reversed(cases)) if run is rev else list(cases)
        require(
            source["inputs"] == identity
            and source["order"] == order
            and source["raw_sha256"] == CONDITION_RAW
            and source["features_sha256"] == native["features_sha256"]
            and source["process"]["flags"] == native["process"]["flags"],
            "Changed native inputs or order",
        )
    files = verified_files(runs / "matched/native", native)
    require(
        len(files) == 3 * N * len(cases)
        and files == verified_files(runs / "reverse/native", rev["native"]),
        "Order-dependent outputs",
    )
    verified_files(runs / "stock/native", stock["native"])
    require(
        live["native"] == replay["native"]
        and all(
            live[k] == replay[k] == rev[k]
            for k in ("targets", "passed", "failed_checks")
        ),
        "Replay or reversed-order mismatch",
    )
    require(
        all(
            t["features"] == stock["targets"][name]["features"]
            for name, t in live["targets"].items()
        ),
        "Different input features",
    )

    targets = {}
    for name, case in live["targets"].items():
        f, a = case["features"], case["paired"]["summary"]
        targets[name] = dict(
            tokens=case["tokens"],
            msa_rows=case["msa_rows"],
            known_pairs=f["known_pairs"],
            covered_tokens=f["covered_tokens"],
            features_passed=f["passed"],
            numerical_passes=sum(map(passed, case["paired"]["rows"])),
            matched_ranks=a["matched_ranks"],
            min_tm=a["min_tm"],
            max_c1p_rmsd=a["max_c1p_rmsd"],
            max_all_atom_rmsd=a["max_all_atom_rmsd"],
            effect=case["effect"],
        )
    for kind in ("original", "native"):
        paths[kind + "_archive"] = runs / (kind + ".json")
        doc = read(paths[kind + "_archive"])
        require(
            all(
                doc[k] == base[k]
                for k in ("release", "reference_sha256", "scorer_sha256", "usalign")
            )
            and doc["binary_sha256"] == (build if kind == "native" else None)
            and doc["native_receipt_sha256"]
            == (sha(runs / "matched/native/receipt.json") if kind == "native" else None)
            and set(doc["targets"]) == {n for n in cases if n[:5] in QUICK},
            "Wrong archive inputs",
        )
        for name, t in doc["targets"].items():
            require(t["input_sha256"] == identity[name], "Archive case mismatch")
            official, diag = t["groups"]["server"], t["server_control"]
            require(
                0 <= diag["changed_pairs"] <= N**2
                and all(
                    0 <= d["one_to_one_tm"] <= 1
                    and sorted(d["candidate_rank_for_submission"]) == list(range(N))
                    for d in (official, diag)
                )
                and (
                    diag["changed_pairs"]
                    or all(
                        official[k] == diag[k]
                        for k in ("one_to_one_tm", "candidate_rank_for_submission")
                    )
                ),
                "Invalid archive comparison",
            )
            targets[name][kind + "_server_tm"] = official["one_to_one_tm"]
            if diag["changed_pairs"]:
                targets[name][kind + "_server_control"] = dict(
                    **diag, official_order=official["candidate_rank_for_submission"]
                )
    return dict(
        **base,
        binary_sha256=build,
        raw_sha256=CONDITION_RAW,
        stock_binary_sha256=stock["native"]["process"]["binary_sha256"],
        featurise_sha256=native["features_sha256"],
        repeat_sha256=repeat["native"]["original_sha256"],
        report_sha256={k: sha(p) for k, p in paths.items()},
        reversed_files_identical=len(files),
        replay_matches=True,
        native_elapsed_s=live["elapsed_s"],
        replay_elapsed_s=replay["elapsed_s"],
        matched=totals(live),
        stock=totals(stock),
        repeat=totals(repeat),
        targets=targets,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--records", type=Path, default=check.KIT.parents[2] / "casp17")
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    result = audit(a.runs, a.records)
    write(a.out, result)
    for key in ("matched", "stock", "repeat"):
        row = result[key]
        print(
            key,
            row["numerical_passes"],
            "of",
            row["pairs"],
            "draws.",
            row["matched_ranks"],
            "ranks.",
            row["failed_checks"],
        )
