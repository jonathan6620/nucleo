"""Export two paired runs and their original-runner repeat controls as numbers."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[1] / "validation")]
from campaigns import CAMPAIGNS, DISTILLED2, Campaign  # noqa: E402
from metrics import strict_geometry  # noqa: E402
from panel import RELEASE, Row, require, sha, summarize_draws, write  # noqa: E402
from receipts import SCORER, check_native, read  # noqa: E402
from summarize import limits  # noqa: E402


def paired(case: Campaign, report: Row) -> Row:
    require(
        report["name"] == case.name
        and report["release"] == RELEASE
        and report["scorer_sha256"] == SCORER
        and report["precision"] == "fp32"
        and report["checkpoint_sha256"] == DISTILLED2
        and report["input_sha256"] == case.input_sha
        and report["msa_sha256"] == case.msa_sha
        and report["seed"] == case.seed
        and report["samples"] == case.samples
        and report["file_rank"] == case.rank
        and (report["passes"], report["steps"]) == (4, 200),
        "Unexpected profile",
    )
    data = report["raw_parity"]
    rows = data["rows"]
    summary = summarize_draws(rows, case.samples)
    summary.update(
        max_all_atom_rmsd=max(r["all_atom_rmsd"] for r in rows),
        atoms_per_sample=case.atoms + 1,
        max_b_delta=max(r["max_b_delta"] for r in rows),
    )
    checks = limits(summary)
    checks.update(
        all_atoms=0 <= summary["max_all_atom_rmsd"] <= 0.05,
        atom_plddt=0 <= summary["max_b_delta"] <= 0.05,
    )
    require(
        summary == data["summary"]
        and checks == data["checks"]
        and data["passed"] is all(checks.values()),
        "Inconsistent raw measurements",
    )
    failed = [] if data["passed"] else ["raw"]
    if report["gate"] == "relaxed":
        pair = report["relaxed_parity"]
        require(
            pair["passed"] is strict_geometry(pair)
            and report["archive_match"] is strict_geometry(report["relaxed_to_archive"])
            and report["finalization"]["iterations"] == case.iterations
            and report["finalization"]["atom_count"] == case.atoms,
            "Inconsistent final measurements",
        )
        if not pair["passed"]:
            failed.append("relaxed")
    require(
        report["failed_checks"] == failed and report["passed"] is (not failed),
        "Wrong gate verdict",
    )
    return dict(passed=data["passed"], **summary)


def audit(live: Path, replay: Path, repeat: Path) -> Row:
    result: Row = dict(
        release=RELEASE, checkpoint_sha256=DISTILLED2, scorer_sha256=SCORER, targets={}
    )
    for name, case in CAMPAIGNS.items():
        paths = [root / name / "report.json" for root in (live, replay, repeat)]
        a, b, c = map(read, paths)
        require(
            (a["mode"], b["mode"], c["mode"]) == ("native", "replay", "original")
            and a["gate"] == "raw"
            and b["gate"] == c["gate"] == "relaxed"
            and a["oracle_receipt"] == b["oracle_receipt"] == c["oracle_receipt"]
            and c["oracle_receipt"]
            and c["oracle_receipt"] != c["original_receipt"]
            and a["usalign"] == b["usalign"] == c["usalign"],
            "Expected a live run, CPU replay and independent repeat against one reference",
        )
        check_native(case, a["process"])
        for key in ("process", "scores", "raw_parity", "draw", "raw_to_archive"):
            require(a[key] == b[key], f"Replay mismatch in {key}")
        require(
            b["reference_finalization"] == c["reference_finalization"]
            and b["reference_to_archive"] == c["reference_to_archive"],
            "Reference relaxation changed",
        )
        require(
            a["process"]["binary_sha256"]
            == result.setdefault("binary_sha256", a["process"]["binary_sha256"]),
            "Mixed native builds",
        )
        require(
            result.setdefault("usalign", a["usalign"]) == a["usalign"],
            "Mixed USalign versions",
        )
        paired(case, b)
        result["targets"][name] = dict(
            submission=case.name,
            seed=case.seed,
            file_rank=case.rank,
            draw=a["draw"],
            short_target=a["short_target"],
            flags=a["process"]["flags"],
            elapsed_s=a["elapsed_s"],
            native_process_s=a["process"]["process_s"],
            raw=paired(case, a),
            relaxed=b["relaxed_parity"],
            native_to_archive=b["relaxed_to_archive"],
            archive_match=b["archive_match"],
            original_to_archive=b["reference_to_archive"],
            repeat_raw=paired(case, c),
            repeat_relaxed=c["relaxed_parity"],
            repeat_to_archive=c["relaxed_to_archive"],
            packages=b["finalization"]["packages"],
            iterations=case.iterations,
            final_atoms=case.atoms,
            report_sha256=dict(
                zip(("live", "replay", "repeat"), map(sha, paths), strict=True)
            ),
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("live", "replay", "repeat", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    write(args.out, audit(args.live, args.replay, args.repeat))
