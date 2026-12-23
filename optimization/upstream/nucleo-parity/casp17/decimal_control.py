"""Diagnose exponent notation in the scorer's temporary mmCIF coordinates."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from candidate import read_batch  # noqa: E402
from compact import read_report  # noqa: E402
from panel import (  # noqa: E402
    PANELS,
    RELEASE,
    TARGETS,
    Row,
    load_panel,
    require,
    sha,
    summarize_draws,
    write,
)
from summarize import limits  # noqa: E402


def decimal_text(token: str) -> str:
    if "e" not in token.lower():
        return token
    value = Decimal(token)
    require(value.is_finite() and abs(value.adjusted()) <= 324, "Invalid coordinate")
    return format(value, "f")


def positions(file: Path) -> list[tuple[float, float, float]]:
    import gemmi

    return [
        (a.pos.x, a.pos.y, a.pos.z)
        for chain in gemmi.read_structure(str(file))[0]
        for res in chain
        for a in res
    ]


def fixed_copy(path: Path) -> tuple[Path, int]:
    """Only expand exponents. Check every changed token and every atom."""
    import gemmi

    doc = gemmi.cif.read_file(str(path))
    count = 0
    for axis in "xyz":
        column = doc.sole_block().find_values("_atom_site.Cartn_" + axis)
        for i, old in enumerate(column):
            new = decimal_text(old)
            if new != old:
                column[i] = new
                count += 1
    if not count:
        return path, 0
    copy = path.with_suffix(".fixed.cif")
    require(not copy.exists(), "Existing control file")
    doc.write_file(str(copy))
    changed = [
        (a, b)
        for a, b in zip(path.read_text().split(), copy.read_text().split(), strict=True)
        if a != b
    ]
    require(
        len(changed) == count
        and all(decimal_text(a) == b and Decimal(a) == Decimal(b) for a, b in changed),
        "Only coordinate notation may change",
    )

    require(positions(path) == positions(copy), "Changed atom coordinates")
    return copy, count


def example(repo: Path) -> Row:
    """Reproduce the parser issue with an archived file alone, on CPU."""
    import gemmi
    from scoring import align, prep, tools

    name = "R2351"
    version = tools.assert_usalign()
    _, files = load_panel(repo, (name,))
    source = files[name]["server"][0]
    ref = prep.load(source, is_reference=True)
    with tempfile.TemporaryDirectory() as tmp:
        normal = Path(tmp) / "standard.cif"
        exponent = Path(tmp) / "exponent.cif"
        prep.write_cif(align.reference_chains(ref), normal, canonical_names=True)
        doc = gemmi.cif.read_file(str(normal))
        block = doc.sole_block()
        labels = block.find_values("_atom_site.label_atom_id")
        xs = block.find_values("_atom_site.Cartn_x")
        # Use the first two-digit C1′ x-coordinate so the exponent is nonzero.
        i = next(
            i
            for i, label in enumerate(labels)
            if gemmi.cif.as_string(label) == "C1'" and 10 <= abs(float(xs[i])) < 100
        )
        x = Decimal(xs[i])
        xs[i] = format(x, ".7e")
        require(Decimal(xs[i]) == x, "Exponent conversion would round")
        doc.write_file(str(exponent))
        restored, count = fixed_copy(exponent)
        require(
            count == 1 and positions(normal) == positions(exponent),
            "Expected one formatting change and identical coordinates",
        )
        result = {}
        for label, a, b in (
            ("standard_self", normal, normal),
            ("standard_exponent", normal, exponent),
            ("exponent_standard", exponent, normal),
            ("exponent_self", exponent, exponent),
            ("restored", normal, restored),
        ):
            t = tools.usalign_onregister(
                a, b, n_matched=TARGETS[name], n_ref=TARGETS[name]
            )
            result[label] = dict(
                tm=float(t["tm"]), core_rmsd=float(t["usalign_core_rmsd"])
            )
        return dict(
            release=RELEASE,
            usalign=version,
            target=name,
            input_sha256=sha(source),
            identical_coordinates=True,
            pairs=result,
        )


def audit_pair(model: Path, ref: Path, expected: float, length: int) -> Row:
    from scoring import score, tools

    with tempfile.TemporaryDirectory() as tmp:
        rec = score.score_pair(model, ref, tm_only=True, keep_workdir=Path(tmp))
        require(
            rec.n_matched == rec.n_ref_res == rec.n_model_res == length
            and float(rec.tm) == expected,
            "Cannot reproduce original score",
        )
        m, nm = fixed_copy(Path(tmp) / "model_onreg.cif")
        r, nr = fixed_copy(Path(tmp) / "ref_canon.cif")
        result = tools.usalign_onregister(m, r, n_matched=length, n_ref=length)
        require(float(result["tm_seqid"]) == 1.0, "Unexpected identity")
        return dict(
            model_exponents=nm,
            reference_exponents=nr,
            official_tm=expected,
            decimal_tm=float(result["tm"]),
            official_core_rmsd=float(rec.usalign_core_rmsd),
            decimal_core_rmsd=float(result["usalign_core_rmsd"]),
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--example", action="store_true", help="Use an archived file alone"
    )
    parser.add_argument("--run", type=Path, help="Native run containing report.json")
    parser.add_argument("--oracle", type=Path, help="Reference cache used by that run")
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo.resolve() / "benchmark"))
    if args.example:
        if args.run or args.oracle:
            parser.error("--example does not use a run or a cache")
        demo = example(args.repo)
        write(args.out, demo)
        print(demo["pairs"])
        return 0
    if not args.run or not args.oracle:
        parser.error("Give --example, or both --run and --oracle")
    from evaluate import compare_original, oracle_draws
    from scoring import tools

    report = args.run / "report.json"
    # The original two-case launcher predated panel names.
    panel = json.loads(report.read_bytes()).get("panel", "quick")
    run = read_report(report, panel)
    require(
        run["process"]
        and run["usalign"] == tools.assert_usalign()
        and run["oracle_receipt"] == sha(args.oracle / "result.json"),
        "Expected a native batch and its verified release cache",
    )
    targets = PANELS[panel]
    jobs, _ = load_panel(args.repo, targets)
    predictions = read_batch(args.run / "native", jobs)
    original = oracle_draws(args.oracle, targets)
    checks = {}
    for name in targets:
        bundle = predictions[name]
        saved = run["targets"][name]
        require(
            [sha(p.path) for p in bundle] == saved["ranked_sha256"]
            and compare_original(name, bundle, original[name]) == saved["original"],
            f"Could not replay {name}",
        )
        rows = []
        details = []
        for row in saved["original"]["rows"]:
            i = row["draw"]
            pair = audit_pair(
                bundle[row["rank"]].path,
                original[name][i].path,
                row["tm"],
                TARGETS[name],
            )
            if pair["model_exponents"] or pair["reference_exponents"]:
                details.append(dict(draw=i, **pair))
            else:
                require(pair["decimal_tm"] == row["tm"], "Unchanged inputs diverged")
            rows.append(dict(row, tm=pair["decimal_tm"]))
        summary = summarize_draws(rows)
        checks[name] = dict(
            official=saved["original"]["summary"],
            decimal=summary,
            decimal_checks=limits(summary),
            affected=details,
        )
        print(
            name,
            "official TM minimum",
            checks[name]["official"]["min_tm"],
            "decimal TM minimum",
            summary["min_tm"],
            "affected draws",
            len(details),
        )
    passed = all(all(c["decimal_checks"].values()) for c in checks.values())
    write(
        args.out,
        dict(
            release=RELEASE,
            panel=panel,
            usalign=run["usalign"],
            report_sha256=sha(report),
            official_fp32_match=run["original_fp32_match"],
            decimal_fp32_match=passed,
            targets=checks,
        ),
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
