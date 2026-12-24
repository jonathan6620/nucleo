"""Audit live, replay and original repeat checks. Export only compact metrics."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[1] / "validation")]
from campaigns import CAMPAIGNS, DISTILLED2, SELECTIONS, Campaign  # noqa: E402
from metrics import relax_inputs, smoke, strict_geometry, validate_scores  # noqa: E402
from panel import RELEASE, Row, require, sha, summarize_draws, write  # noqa: E402
from receipts import SCORER, check_native, read, score_fixture  # noqa: E402
from summarize import limits  # noqa: E402


def paired(case: Campaign, report: Row) -> Row:
    require(
        report["name"] == case.name
        and report["release"] == RELEASE
        and report["scorer_sha256"] == SCORER
        and report["precision"] == "fp32"
        and report["checkpoint_sha256"] == case.checkpoint_sha
        and report["input_sha256"] == case.input_sha
        and report["table_sha256"] == case.table_sha
        and report["msa_sha256"] == case.msa_sha
        and report.get("template_sha256") == case.template_sha
        and report["seed"] == case.seed
        and report["samples"] == case.samples
        and report["file_rank"] == case.rank
        and (report["passes"], report["steps"]) == (4, 200),
        "Unexpected profile",
    )
    data = report["raw_parity"]
    rows = data["rows"]
    summary = summarize_draws(rows, case.samples)
    require(
        [r["draw"] for r in rows if r["rank"] == case.rank] == [report["draw"]]
        and all(0 <= r["all_atom_rmsd"] and 0 <= r["max_b_delta"] for r in rows),
        "Wrong selected draw or invalid atom metrics",
    )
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
    failed = []
    if case.template and report["mode"] != "original":
        f = report["features"]
        expected = dict(
            contacts=f["known_pairs"]
            == f["wrong_contact_entries"]
            == f["wrong_mask_entries"]
            == 0,
            slots=f["covered_tokens"] == [case.template.points] * case.template.slots,
            distances=0 <= f["max_distance_delta"] <= 1e-5,
            bins=f["wrong_bins"] == 0,
        )
        require(
            f["checks"] == expected and f["passed"] is all(expected.values()),
            "Wrong feature verdict",
        )
        if not f["passed"]:
            failed.append("features")
    if not data["passed"]:
        failed.append("raw")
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


def verify_input_deltas(case: Campaign, folder: Path, report: Row) -> Row:
    paths = (folder / "selected/raw.pdb", folder / "reference/raw.pdb")
    for file, key in zip(
        paths, ("finalization", "reference_finalization"), strict=True
    ):
        require(sha(file) == report[key]["pdb_sha256"], "Relaxation input changed")
    delta = relax_inputs(case, *paths)
    require(report["relax_inputs"] == delta, "Wrong input deltas")
    return delta


def archive_diagnostic(case: Campaign, scores: Row, report: Row | None = None) -> Row:
    """How close did any unrelaxed draw get to the held model? No re-selection."""
    validate_scores(case, scores, score_fixture(case)["archived_sha256"])
    rows = scores["rows"]
    (chosen,) = (r for r in rows if r["rank"] == case.rank)
    if report is not None:
        require(
            chosen["draw"] == report["draw"]
            and report["raw_to_archive"] == dict(tm=chosen["tm"], c1p=chosen["c1p"]),
            "Archive result disagrees with the recorded file rank",
        )
    best = max(rows, key=lambda r: (r["tm"], -r["c1p"], -r["rank"]))
    return dict(selected_tm=chosen["tm"], best_tm=best["tm"], best_rank=best["rank"])


def production_control(case: Campaign, path: Path, paired_report: Row) -> Row:
    """A BF16 original can be compared to a submission, never to an FP32 oracle."""
    r = read(path)
    for key in (
        "name",
        "release",
        "member",
        "group",
        "checkpoint_sha256",
        "scorer_sha256",
        "input_sha256",
        "msa_sha256",
        "template_sha256",
        "table_sha256",
        "seed",
        "samples",
        "passes",
        "steps",
        "usalign",
        "file_rank",
    ):
        require(r[key] == paired_report[key], f"Production control changed {key}")
    match = strict_geometry(r["relaxed_to_archive"])
    require(
        r["mode"] == "original"
        and r["gate"] == "archive"
        and r["precision"] == "bf16"
        and r["oracle_receipt"] is None
        and r["original_receipt"]
        and r["original_receipt"] != paired_report["oracle_receipt"]
        and r["raw_parity"] is None
        and r["relaxed_parity"] is None
        and r["archive_match"] is match
        and r["passed"] is match
        and r["failed_checks"] == ([] if match else ["archive"])
        and r["finalization"]["iterations"] == case.iterations
        and r["finalization"]["atom_count"] == case.atoms,
        "Wrong production archive comparison",
    )
    ranks = archive_diagnostic(case, r["scores"], r)
    return dict(
        draw=r["draw"],
        raw_ranks=ranks,
        final=r["relaxed_to_archive"],
        archive_match=match,
        report_sha256=sha(path),
    )


def audit(
    live: Path,
    replay: Path,
    repeat: Path,
    *,
    expanded: bool = False,
    alternate: Path | None = None,
    production: Path | None = None,
) -> Row:
    require(
        expanded or not (alternate or production), "Extra controls require --expanded"
    )
    result: Row = dict(release=RELEASE, scorer_sha256=SCORER, targets={})
    if not expanded:
        result["checkpoint_sha256"] = DISTILLED2
    cases = SELECTIONS if expanded else CAMPAIGNS
    for name, case in cases.items():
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
        for key in ("features", "notation_control"):
            require(a.get(key) == b.get(key), f"Replay mismatch in {key}")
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
        if expanded:
            for report in (a, b, c):
                require(
                    report["group"] == case.group and report["member"] == case.member,
                    "Wrong campaign",
                )
            fixture = score_fixture(case)
            diagnostic = archive_diagnostic(case, a["scores"], a)
            archive_diagnostic(case, c["scores"], c)
            result["targets"][name].update(
                checkpoint=case.member,
                checkpoint_sha256=case.checkpoint_sha,
                group=case.group,
                msa_sha256=case.msa_sha,
                msa_rows=case.msa_rows,
                template_sha256=case.template_sha,
                features=a.get("features"),
                featurise_sha256=a["process"].get("featurise_sha256"),
                raw_to_archive=a["raw_to_archive"],
                smoke=smoke(case, a["scores"], fixture),
                native_raw_ranks=diagnostic,
                original_raw_ranks=archive_diagnostic(case, fixture),
                notation_control=a["notation_control"],
                repeat_notation_control=c["notation_control"],
                relax_inputs=verify_input_deltas(case, replay / name, b),
                repeat_relax_inputs=verify_input_deltas(case, repeat / name, c),
            )
            target = result["targets"][name]
            if alternate:
                path = alternate / name / "report.json"
                alt = read(path)
                require(
                    alt["mode"] == "replay"
                    and alt["gate"] == "relaxed"
                    and alt["member"] == case.member
                    and alt["group"] == case.group
                    and alt["usalign"] == a["usalign"]
                    and alt["oracle_receipt"] == c["original_receipt"]
                    and alt["process"] == a["process"]
                    and alt["scores"] == a["scores"]
                    and alt["draw"] == a["draw"]
                    and alt["raw_to_archive"] == a["raw_to_archive"]
                    and alt["finalization"] == b["finalization"]
                    and alt["reference_finalization"] == c["finalization"]
                    and alt["reference_to_archive"] == c["relaxed_to_archive"]
                    and alt["relaxed_to_archive"] == b["relaxed_to_archive"],
                    "Alternate comparison changed the native run or the reference",
                )
                target["native_to_repeat"] = dict(
                    raw=paired(case, alt),
                    relaxed=alt["relaxed_parity"],
                    relax_inputs=verify_input_deltas(case, alternate / name, alt),
                    report_sha256=sha(path),
                )
            if production:
                target["original_bf16"] = production_control(
                    case, production / name / "report.json", a
                )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--expanded", action="store_true", help="Audit all base and server cases"
    )
    parser.add_argument(
        "--alternate", type=Path, help="Native replay against the second original"
    )
    parser.add_argument(
        "--production", type=Path, help="BF16 original archive controls"
    )
    for key in ("live", "replay", "repeat", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    write(
        args.out,
        audit(
            args.live,
            args.replay,
            args.repeat,
            expanded=args.expanded,
            alternate=args.alternate,
            production=args.production,
        ),
    )
