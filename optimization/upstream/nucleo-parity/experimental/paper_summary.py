"""Compare the five-checkpoint fleet on the 32 public targets in Nucleo's paper."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from statistics import fmean
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import casp_server as casp
import fleet
import fleet_summary as fs
import panel
import paper_fleet

Row = dict[str, Any]
Series = dict[str, Row]
EXTRA = set(paper_fleet.CASES)
CONTROLS = {"9NA1": "shared", "9NBH": "shared", "9NLN": "ordered"}
PANEL = set(panel.PANEL) | EXTRA | {fleet.DIMER}


def references() -> dict[str, set[str]]:
    parts = {}
    for key, size in (("external", 27), ("internal", 5)):
        p = fs.ROOT / f"evals/structure_{key}/targets.tsv"
        with p.open(newline="") as stream:
            entries = [
                r for r in csv.DictReader(stream, delimiter="\t") if r["reference"]
            ]
        names = {r["target"].upper() for r in entries}
        if len(entries) != size or len(names) != size:
            raise ValueError(f"unexpected {key} release size")
        for r in entries:
            spec = fleet.reference(r["target"].upper())
            if (spec["path"], spec["sha256"]) != (
                r["reference"],
                r["reference_sha256"],
            ):
                raise ValueError("reference manifest changed")
            panel.checked(fs.ROOT, spec)
        parts[key] = names
    if (
        len(PANEL) != 32
        or PANEL != parts["external"] | parts["internal"]
        or parts["internal"] != set(fleet.SERVER)
    ):
        raise ValueError("expected a complete 27 plus 5 panel")
    return parts


def write(folder: Path, output: Path) -> None:
    """Collect only the new 16 pairs and three diagnostic native runs."""
    rows = [
        fs.combine(folder / arm / n, n, arm, first_seed=101)
        for n in sorted(EXTRA)
        for arm in fs.ARMS
    ]
    control = [
        fs.combine(folder / arm / n, n, "native", first_seed=101)
        for n, arm in CONTROLS.items()
    ]
    output.mkdir(parents=True)
    for name, table in (("paper_extra.csv", rows), ("paper_controls.csv", control)):
        with (output / name).open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fs.COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)


def assembled(
    folder: Path, initial: Path = HERE, server: Path = HERE
) -> tuple[dict[str, Series], Series]:
    """Use the first complete usual-cache pair for each RNA, including overlaps."""
    references()
    prior = fs.read(initial / "fleet_default.csv")
    new = fs.read(folder / "paper_extra.csv", targets=EXTRA)
    controls = fs.read(
        folder / "paper_controls.csv", targets=set(CONTROLS), arms=("native",)
    )["native"]
    dimer = casp.validate(fs.table(server / "casp17_results.csv"))
    for arm in fs.ARMS:
        if set(prior[arm]) & set(new[arm]) or fleet.DIMER in prior[arm]:
            raise ValueError("duplicate public target")
        prior[arm].update(new[arm])
        prior[arm][fleet.DIMER] = dimer[101, fleet.DIMER, arm]
        if set(prior[arm]) != PANEL:
            raise ValueError(f"incomplete panel for {arm}")
    controls[fleet.DIMER] = dimer[101, fleet.DIMER, "shared"]
    return prior, controls


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--collect",
        type=Path,
        help="new score root with RUNNER/TARGET/{scores,pool}.csv",
    )
    cli.add_argument(
        "--results",
        type=Path,
        help="folder for the two additional tables, fresh for collection",
    )
    cli.add_argument(
        "--initial",
        type=Path,
        default=HERE,
        help="folder containing fleet_default.csv for the first 15 single-chain RNAs",
    )
    cli.add_argument(
        "--server",
        type=Path,
        default=HERE,
        help="folder containing casp17_results.csv for the first R2305 pair",
    )
    cli.add_argument(
        "--view",
        default="means",
        choices=("means", "targets", "controls"),
        help="print one CSV table, keeping all diagnostic controls separate",
    )
    args = cli.parse_args()
    folder = args.results or HERE
    if args.collect:
        if not args.results:
            cli.error("choose a new folder with --results")
        write(args.collect, folder)
    runners, controls = assembled(folder, args.initial, args.server)
    native, release = runners["native"], runners["release"]
    if args.view == "controls":
        print("control,target,metric,standard,changed,release")
        for n, v in sorted(controls.items()):
            for k in ("best5_tm", "best5_lddt", "top1_tm"):
                print(
                    f"{CONTROLS.get(n, 'shared')},{n},{k},{native[n][k]:.5f},{v[k]:.5f},{release[n][k]:.5f}"
                )
        return
    published = [
        fs.published(targets=PANEL, model=m)
        for m in ("nucleo_casp_fleet", "nucleo_post_casp")
    ]
    if args.view == "targets":
        print(
            "target,metric,native,release,native_minus_release,paper_fleet,paper_post_casp"
        )
        for n in sorted(PANEL):
            for k in fs.KEYS:
                a, b = native[n][k], release[n][k]
                values = [a, b, a - b, published[0][n][k], published[1][n][k]]
                print(f"{n},{k}," + ",".join(f"{x:.5f}" for x in values))
        return
    print(
        "group,metric,n,native,release,native_minus_release,lower,upper,paper_fleet,paper_post_casp"
    )
    for group, ids in {"all": PANEL, **references()}.items():
        for metric in (*fs.KEYS, *fs.EXTRA):
            a_panel, b_panel = ({n: arm[n] for n in ids} for arm in (native, release))
            paired = fs.compare(a_panel, b_panel, metric)
            values = [paired[k] for k in ("first", "second", "delta", "lower", "upper")]
            row = [f"{x:.5f}" for x in values]
            for table in published:
                if metric in fs.KEYS:
                    row.append(f"{fmean(table[n][metric] for n in ids):.5f}")
                else:
                    row.append("")
            print(f"{group},{metric},{len(ids)}," + ",".join(row))


if __name__ == "__main__":
    main()
