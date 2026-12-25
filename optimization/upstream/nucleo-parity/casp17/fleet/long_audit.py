"""Re-score the long panel on CPU, binding each comparison to the original files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check import KIT, compare_inputs  # noqa: E402
from audit import paired  # noqa: E402
from candidate import Prediction  # noqa: E402
from check_atoms import atoms  # noqa: E402
from cases import campaign_case  # noqa: E402
from evaluate import geometry  # noqa: E402
from long_cases import POOLS, ROWS, LongCampaign, Pick, long_case, select_pools  # noqa: E402
from long_finalize import check_failure, inputs, selected_files  # noqa: E402
from long_msa import row_fixture  # noqa: E402
from metrics import direct, fingerprint, relax_inputs, smoke, strict_geometry  # noqa: E402
from panel import RELEASE, TARGETS, Row, require, sha, write  # noqa: E402
from receipts import SCORER, check_scorer, read, score_fixture  # noqa: E402
from summarize import confidence_limits  # noqa: E402

MODES = {"native": "native", "primary": "fp32", "repeat": "fp32", "bf16": "bf16"}
FP32 = ("native", "primary", "repeat")
PAIRS = {
    "native_primary": ("native", "primary"),
    "native_repeat": ("native", "repeat"),
    "repeat_primary": ("repeat", "primary"),
}


def raw_summary(data: Row) -> Row:
    def passes(r: Row) -> bool:
        return (
            strict_geometry(r)
            and r["rank"] == r["original_rank"]
            and r["all_atom_rmsd"] <= 0.05
            and r["max_b_delta"] <= 0.05
            and all(confidence_limits(r["abs_delta"]).values())
        )

    failed = [r for r in data["rows"] if not passes(r)]
    require(data["passed"] is (not failed), "Inconsistent per-draw verdicts")
    return dict(
        **data["summary"],
        passed=data["passed"],
        failed_draws=[r["draw"] for r in failed],
        failures=failed,
        failed_checks=[k for k, v in data["checks"].items() if not v],
    )


def moved_atoms(case: LongCampaign, folder: Path) -> int:
    """Count changes at PDB precision, excluding the four 5' phosphate atoms."""

    def body(path: Path) -> dict[tuple[int, str], list[float]]:
        labels, xyz = atoms(path)
        return {
            (label[1], label[4]): p[:3].tolist()
            for label, p in zip(labels, xyz, strict=True)
            if label[1] != 1 or label[4] not in {"P", "OP1", "OP2", "OP3"}
        }

    raw = body(folder / "raw.pdb")
    final = body(folder / "final.pdb")
    require(
        len(raw) == case.raw_atoms - 4 and raw.keys() == final.keys(),
        "Changed RNA body",
    )
    return sum(raw[k] != final[k] for k in raw)


def finished(
    case: LongCampaign,
    selected: dict[str, tuple[Pick, Path]],
    path: Path,
    mode: str,
    receipt: str,
    by_rank: dict[int, Prediction],
    common: Row,
) -> Row:
    """Verify each run independently, including secondary selections."""
    report = read(path / "report.json")
    require(
        report["pool"] == case.key
        and report["mode"] == mode
        and report["source_receipt"] == receipt
        and report["release"] == RELEASE
        and report["scorer_sha256"] == SCORER
        and report["usalign"] == common["usalign"]
        and set(report["selections"]) == set(selected)
        and set(report["finalizations"]) == {str(p.rank) for p, _ in selected.values()},
        "Wrong source or missing final selections",
    )
    length = TARGETS[case.target]
    result: Row = {}
    for name, (pick, held) in selected.items():
        folder = path / f"rank-{pick.rank}"
        pred = by_rank[pick.rank]
        info = read(folder / "receipt.json")
        expected = [] if pick.finish != "rebuild" else ["P", "OP1", "OP2"]
        require(
            info == report["finalizations"][str(pick.rank)]
            and info["packages"] == common.setdefault("packages", info["packages"]),
            "Changed finalization receipt",
        )
        if "failure" in info:
            check_failure(case, folder, pred, info)
            final = None
        else:
            require(
                info["input_sha256"] == sha(pred.path)
                and info["pdb_sha256"] == sha(folder / "raw.pdb")
                and info["final_sha256"] == sha(folder / "final.pdb")
                and info["atom_count"] == case.atoms
                and info["iterations"] == case.iterations
                and info["restored"] == (case.raw_atoms - 4 if case.iterations else 0)
                and info["rebuilt"] == expected
                and (info["cpu_threads"], info["hydrogen_seed"], info["k"])
                == (1, 101, 0)
                and (case.iterations or info["pdb_sha256"] == info["final_sha256"]),
                "Wrong finalization or changed files",
            )
            final = geometry(folder / "final.pdb", held, length)
        scores = dict(
            rank=pick.rank,
            draw=pred.draw,
            finish=pick.finish,
            archived_sha256=sha(held),
            raw=geometry(pred.path, held, length),
            final=final,
            archive_match=final is not None and strict_geometry(final),
        )
        require(scores == report["selections"][name], "Archive score changed")
        result[name] = {k: scores[k] for k in ("draw", "raw", "final", "archive_match")}
        result[name]["failure"] = info.get("failure")
        result[name]["moved_body_atoms"] = moved_atoms(case, folder) if final else None
    return result


def compare_finals(case: LongCampaign, rank: int, paths: dict[str, Path]) -> Row:
    """Compare files at the recorded rank before and after finalization."""
    result: Row = {}
    length = TARGETS[case.target]
    for key, (left, right) in PAIRS.items():
        first, second = (paths[x] / f"rank-{rank}" for x in (left, right))
        delta = relax_inputs(case, first / "raw.pdb", second / "raw.pdb")
        before = geometry(first / "raw.pdb", second / "raw.pdb", length)
        missing = [
            label
            for label in (left, right)
            if "failure" in read(paths[label] / f"rank-{rank}/receipt.json")
        ]
        pair = (
            dict(tm=None, c1p=None)
            if missing
            else geometry(first / "final.pdb", second / "final.pdb", length)
        )
        result[key] = dict(
            **pair,
            missing=missing,
            passed=not missing and strict_geometry(pair),
            input_geometry=dict(**before, passed=strict_geometry(before)),
            input_delta=delta,
        )
    return result


def identical_input(case: LongCampaign, first: Path, again: Path) -> Row:
    """Check independent CPU reruns using precisely the same FP32 files."""

    def same(relative: str) -> bool:
        a, b = first / relative, again / relative
        require(not a.samefile(b), "Reused the same finalization file")
        return sha(a) == sha(b)

    ranks = {}
    for i in sorted({p.rank for p in POOLS[case.key].picks}):
        rank = f"rank-{i}"
        require(same(f"{rank}/raw.pdb"), "Changed input to CPU repeat")
        failed = ["failure" in read(p / rank / "receipt.json") for p in (first, again)]
        ranks[str(i)] = dict(
            failed=failed[0],
            rerun_failed=failed[1],
            minimized=(
                same(f"{rank}/relax{case.iterations}.pdb")
                if case.iterations and not any(failed)
                else None
            ),
            final=None if any(failed) else same(f"{rank}/final.pdb"),
            receipt=same(f"{rank}/receipt.json"),
        )
    return dict(report=same("report.json"), ranks=ranks)


def fixed_draw(
    preds: dict[str, list[Prediction]],
    pick: Pick,
    held: Path,
    length: int,
    anchor: str = "bf16",
) -> Row | None:
    """Follow a recorded rank's original draw without optimizing against the archive."""
    (chosen,) = (p for p in preds[anchor] if p.rank == pick.rank)
    require(chosen.draw is not None, "Missing anchor draw")
    result: Row = {}
    for label in FP32:
        (sample,) = (p for p in preds[label] if p.draw == chosen.draw)
        if sample.rank != pick.rank:
            result[label] = dict(
                rank=sample.rank, raw=geometry(sample.path, held, length)
            )
    return result or None


def audit_pool(a: argparse.Namespace, case: LongCampaign, msa: Row, common: Row) -> Row:
    records = a.repo / "casp17"
    selected = selected_files(case, a.repo)
    live = a.native / case.key
    run = read(live / "report.json")
    require(
        run["mode"] == "native"
        and run["gate"] == "raw"
        and run["usalign"] == common["usalign"]
        and run["original_receipt"] is None,
        "Expected a live raw comparison",
    )
    paired(case, run)
    process = run["process"]
    require(
        process["binary_sha256"]
        == common.setdefault("binary_sha256", process["binary_sha256"])
        and process == read(live / "native/receipt.json")["process"]
        and process["guard"] is not None
        and (
            not case.template or process["featurise_sha256"] == msa["featurise_sha256"]
        ),
        "Changed native build or missing GPU guard",
    )
    folders = {k: a.captures / f"{k}-{case.key}" for k in MODES}
    folders["native"] = live / "native"
    outputs = {k: a.finished / k / case.key for k in MODES}
    preds: dict[str, list[Prediction]] = {}
    sources: dict[str, str] = {}
    archives: Row = {}
    reruns: Row = {}
    for label, mode in MODES.items():
        ranked, sources[label] = inputs(case, records, folders[label], mode)
        preds[label] = list(ranked.values())
        archives[label] = finished(
            case, selected, outputs[label], mode, sources[label], ranked, common
        )
        if a.refinished and label in FP32:
            again = a.refinished / label / case.key
            check = identical_input(case, outputs[label], again)
            if not check["report"] or any(
                r["failed"] or r["rerun_failed"] for r in check["ranks"].values()
            ):
                # A numerical difference still requires valid inputs and receipts.
                finished(case, selected, again, mode, sources[label], ranked, common)
            else:
                require(
                    all(v["final"] and v["receipt"] for v in check["ranks"].values()),
                    "Repeated final files disagree with their report",
                )
            reruns[label] = check
    require(
        len(set(sources.values())) == len(sources)
        and run["oracle_receipt"] == sources["primary"],
        "Wrong reference or copied repeat",
    )
    captures = {
        k: read(folders[k] / str(case.seed) / "result.json")
        for k in ("primary", "repeat", "bf16")
    }
    for label, capture in captures.items():
        require(
            capture["torch"] == common.setdefault("torch", capture["torch"])
            and capture["source_digest"]
            == common.setdefault("source_digest", capture["source_digest"])
            and capture["probe"]
            == common.setdefault("probes", {}).setdefault(label, capture["probe"]),
            "Mixed original sources or runtime",
        )
    # These timers have different start points. Preserve both for capacity planning.
    ref_times = {
        k: round(r["cases"][case.target]["prediction_s"], 4)
        for k, r in captures.items()
    }
    require(all(t > 0 for t in ref_times.values()), "Missing reference runtime")
    reference = captures["repeat"]
    rows = msa["pools"][case.key]
    features = rows["features"]
    trace = reference["cases"][case.target]["msa_trace"]
    bf16_trace = captures["bf16"]["cases"][case.target]["msa_trace"]
    checks = {k: trace[k] == v for k, v in rows["native"].items()}
    require(
        rows["reference_receipt"] == sources["repeat"]
        and rows["reference"] == trace
        and len(trace["draws"]) == 4
        and trace["shape"] == [case.msa_rows, TARGETS[case.target]]
        and checks == rows["checks"]
        and set(checks) == set(trace)
        and rows["passed"] is (all(checks.values()) and features["passed"]),
        "Wrong row-check evidence",
    )
    if case.template:
        require(features == run["features"], "CSV and original template checks differ")
        recipe = campaign_case(case, records)
        for ref in captures:
            require(
                compare_inputs(recipe, folders["native"], folders[ref])
                == run["features"],
                "Changed template features",
            )
    else:
        require(
            features["passed"] and not features["covered_tokens"], "Unexpected template"
        )
    raw = {}
    for key, (left, right) in PAIRS.items():
        measured = direct(case, preds[left], preds[right])
        if key == "native_primary":
            require(measured == run["raw_parity"], "Live comparison did not replay")
        raw[key] = raw_summary(measured)
        # Small score differences can exchange ranks even when each score
        # meets its absolute tolerance. Retain both values in that case.
        raw[key]["rank_changes"] = [
            dict(
                draw=row["draw"],
                **{
                    label: dict(
                        rank=p.rank, ranking_score=p.confidence["ranking_score"]
                    )
                    for label in (left, right)
                    for p in preds[label]
                    if p.draw == row["draw"]
                },
            )
            for row in measured["rows"]
            if row["rank"] != row["original_rank"]
        ]
    held = selected[case.name][1]
    scores = fingerprint(case, preds["native"], held)
    control = score_fixture(case)
    primary = fingerprint(case, preds["primary"], held)
    repeat = fingerprint(case, preds["repeat"], held)
    require(
        scores == run["scores"]
        and control["archived_sha256"] == sha(held)
        and run["raw_to_archive"] == archives["native"][case.name]["raw"],
        "Score-only reference or live fingerprint disagrees with predictions",
    )
    final_pairs = {
        str(i): compare_finals(case, i, outputs)
        for i in sorted({p.rank for p, _ in selected.values()})
    }
    return dict(
        seed=case.seed,
        member=case.member,
        msa_rows=case.msa_rows,
        row_counts=[d["count"] for d in trace["draws"]],
        row_checks=checks,
        row_fixture_exact=trace == row_fixture(case),
        bf16_same_rows=trace == bf16_trace,
        template=run.get("features"),
        samples=case.samples,
        flags=case.native_flags(),
        native_process_s=process["process_s"],
        native_elapsed_s=run["elapsed_s"],
        original_prediction_s=ref_times,
        original_min_free_mib={
            k: r["guard"]["minimum_observed_free_bytes"] // 2**20
            for k, r in captures.items()
        },
        min_free_mib=process["guard"]["min_free_mib"],
        raw=raw,
        smoke=smoke(case, scores, control),
        primary_fixture_exact=primary == control,
        primary_smoke=smoke(case, primary, control),
        repeat_smoke=smoke(case, repeat, control),
        final_pairs=final_pairs,
        identical_input=reruns or None,
        final_atoms=case.atoms,
        iterations=case.iterations,
        selections={
            name: dict(
                rank=pick.rank,
                finish=pick.finish,
                fixed_primary_draw=fixed_draw(
                    preds, pick, path, TARGETS[case.target], "primary"
                ),
                fixed_bf16_draw=fixed_draw(preds, pick, path, TARGETS[case.target]),
                **{k: v[name] for k, v in archives.items()},
            )
            for name, (pick, path) in selected.items()
        },
        receipt_sha256=sources,
        live_sha256=sha(live / "report.json"),
    )


def repeatability(runs: list[Row]) -> Row | None:
    if all(r["identical_input"] is None for r in runs):
        return None
    require(all(r["identical_input"] for r in runs), "Missing input repeat")
    controls = [r["identical_input"][label] for r in runs for label in FP32]
    ranks = [v for c in controls for v in c["ranks"].values()]
    minimized = [v["minimized"] for v in ranks if v["minimized"] is not None]
    finals = [v["final"] for v in ranks if v["final"] is not None]
    return dict(
        reports=len(controls),
        reports_identical=sum(c["report"] for c in controls),
        files=len(ranks),
        final_pairs=len(finals),
        final_identical=sum(finals),
        failed_twice=sum(v["failed"] and v["rerun_failed"] for v in ranks),
        changed_status=sum(v["failed"] != v["rerun_failed"] for v in ranks),
        receipts_identical=sum(v["receipt"] for v in ranks),
        minimizations=len(minimized),
        minimized_identical=sum(minimized),
    )


def totals(pools: Row) -> Row:
    runs = list(pools.values())
    picks = [p for r in runs for p in r["selections"].values()]
    pairs = [
        r["final_pairs"][str(p["rank"])] for r in runs for p in r["selections"].values()
    ]
    distinct = [pair for r in runs for pair in r["final_pairs"].values()]
    # A draw must independently meet every limit against both FP32 captures.
    # Count a shared B/S rank once at file level and twice at submission level.
    failed = {
        key: set(r["raw"]["native_primary"]["failed_draws"])
        | set(r["raw"]["native_repeat"]["failed_draws"])
        for key, r in pools.items()
    }
    selected = [
        (key, p["native"]["draw"])
        for key, r in pools.items()
        for p in r["selections"].values()
    ]
    require(len(set(selected)) == len(distinct), "Inconsistent selected draws")

    def both(pair: Row) -> bool:
        return bool(
            pair["native_primary"]["passed"] and pair["native_repeat"]["passed"]
        )

    return dict(
        pools=len(runs),
        draws=sum(r["samples"] for r in runs),
        submissions=len(picks),
        changed_draw_vs_bf16={
            k: sum(p[k]["draw"] != p["bf16"]["draw"] for p in picks) for k in FP32
        },
        distinct_files=len(distinct),
        msa_pools=sum(all(r["row_checks"].values()) for r in runs),
        row_fixture_pools=sum(r["row_fixture_exact"] for r in runs),
        bf16_same_row_pools=sum(r["bf16_same_rows"] for r in runs),
        templates=sum(r["template"] is not None for r in runs),
        templates_passed=sum(
            bool(r["template"] and r["template"]["passed"]) for r in runs
        ),
        smoke_pools=sum(r["smoke"]["passed"] for r in runs),
        primary_exact_pools=sum(r["primary_fixture_exact"] for r in runs),
        primary_smoke_pools=sum(r["primary_smoke"]["passed"] for r in runs),
        repeat_smoke_pools=sum(r["repeat_smoke"]["passed"] for r in runs),
        raw={
            k: dict(
                pools_passed=sum(r["raw"][k]["passed"] for r in runs),
                draws_passed=sum(
                    r["samples"] - len(r["raw"][k]["failed_draws"]) for r in runs
                ),
                matched_ranks=sum(r["raw"][k]["matched_ranks"] for r in runs),
            )
            for k in PAIRS
        },
        raw_both=dict(
            draws=sum(r["samples"] - len(failed[k]) for k, r in pools.items()),
            pools=sum(not ids for ids in failed.values()),
            submissions=sum(d not in failed[k] for k, d in selected),
            distinct_files=sum(d not in failed[k] for k, d in set(selected)),
        ),
        final={k: sum(p[k]["passed"] for p in pairs) for k in PAIRS},
        unavailable={k: sum(bool(p[k]["missing"]) for p in pairs) for k in PAIRS},
        final_both=sum(map(both, pairs)),
        input_distinct={
            k: sum(p[k]["input_geometry"]["passed"] for p in distinct) for k in PAIRS
        },
        final_distinct={k: sum(p[k]["passed"] for p in distinct) for k in PAIRS},
        final_distinct_both=sum(map(both, distinct)),
        identical_input=repeatability(runs),
        archive_unavailable={
            k: sum(p[k]["final"] is None for p in picks) for k in MODES
        },
        archive={k: sum(p[k]["archive_match"] for p in picks) for k in MODES},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=KIT.parents[2])
    parser.add_argument("--target", choices=("long", *ROWS, *POOLS), default="long")
    parser.add_argument(
        "--refinished",
        type=Path,
        help="Optional second finalization of the same native, primary and repeat inputs",
    )
    for key in ("native", "captures", "finished", "msa", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    a = parser.parse_args()
    a.repo = a.repo.resolve()
    scorer = check_scorer(a.repo)
    sys.path.insert(0, str(a.repo / "benchmark"))
    from scoring import tools

    msa = read(a.msa)
    require(
        msa["probe_sha256"] == sha(Path(__file__).with_name("msa_rows.cpp")),
        "Different host sampler probe",
    )
    info: Row = dict(
        release=RELEASE,
        scorer_sha256=scorer,
        usalign=tools.assert_usalign(),
        featurise_sha256=msa["featurise_sha256"],
        rng_sha256=msa["rng_sha256"],
        probe_sha256=msa["probe_sha256"],
        msa_report_sha256=sha(a.msa),
    )
    pools = {}
    for key in select_pools(a.target):
        pools[key] = audit_pool(a, long_case(key, a.repo / "casp17"), msa, info)
        print("Verified", key, flush=True)
    require("torch" not in sys.modules, "Unexpected torch import")
    summary = totals(pools)
    write(a.out, dict(**info, pools=pools, summary=summary))
    print(summary)


if __name__ == "__main__":
    main()
