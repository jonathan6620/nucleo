"""Replay the public post-CASP comparisons. Standard library, no model imports."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
GROUPS = (
    ("9E75", "9LEC", "9CFN"),
    ("9E74", "MOL9", "9NAM"),
    ("9LEL", "MOL13", "9E9Q"),
    ("9K9G", "9K9J", "MOL14"),
    ("9G4J", "9KGG", "TC19Z"),
)
TARGETS = sorted(t for group in GROUPS for t in group)
SLOTS = {
    "9E74": 3,
    "TC19Z": 2,
    **dict.fromkeys(("9LEC", "9LEL", "9E9Q", "9G4J", "9NAM"), 4),
}
FULL = ("release_seq", "native_seq", "release_msa", "native_msa")
SUBSET = ("release_template", "experimental_msa", "experimental_template")
LAYOUTS = {
    "baseline": (FULL, SUBSET),
    "faster": (("faster_msa",), ("faster_template",)),
    "repeat": (("release_repeat",), ()),
}
METRICS = ("default_tm", "first_tm", "best_tm", "best_lddt")
COLUMNS = ("target", "length", "condition", "templates", *METRICS)
Scores = dict[tuple[str, str], dict[str, float]]


def read(path: Path, *, layout: str = "baseline") -> Scores:
    rows: Scores = {}
    panel = json.loads((HERE / "panel.json").read_bytes())
    lengths = {n: info["length"] for n, info in panel.items()}
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != list(COLUMNS):
            raise ValueError("unexpected column names")
        for row in reader:
            target, arm = key = row["target"], row["condition"]
            if None in row or None in row.values() or key in rows:
                raise ValueError(f"malformed or duplicate row {key}")
            n = int(row["length"])
            if n <= 0 or lengths.get(target) != n:
                raise ValueError(f"inconsistent length {key}")
            matched = arm.endswith("_template") or arm == "release_repeat"
            slots = SLOTS.get(target, 0) if matched else 0
            if int(row["templates"]) != slots:
                raise ValueError(f"wrong number of templates {key}")
            values = {k: float(row[k]) for k in METRICS}
            if any(not math.isfinite(v) or not 0 <= v <= 1 for v in values.values()):
                raise ValueError(f"invalid score {key}")
            if values["first_tm"] > values["best_tm"]:
                raise ValueError(f"first exceeds best {key}")
            rows[key] = values
    full, subset = LAYOUTS[layout]
    expected = {(n, a) for n in TARGETS for a in full} | {
        (n, a) for n in SLOTS for a in subset
    }
    if rows.keys() != expected:
        raise ValueError(
            f"unexpected or missing results {sorted(expected ^ rows.keys())}"
        )
    return rows


def elapsed(path: Path) -> tuple[float, float]:
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["targets", "first", "native_s", "release_s"]:
            raise ValueError("unexpected timing columns")
        runs = list(reader)
    native = release = 0.0
    for i, (row, names) in enumerate(zip(runs, GROUPS, strict=True)):
        first = "release" if i % 2 else "native"
        if None in row or row["first"] != first or row["targets"] != " ".join(names):
            raise ValueError(f"unexpected timing group {i}")
        a, b = float(row["native_s"]), float(row["release_s"])
        if not all(math.isfinite(v) and v > 0 for v in (a, b)):
            raise ValueError(f"invalid elapsed time in group {i}")
        native += a
        release += b
    return native, release


def compare(
    rows: Scores, left: str, right: str, names: list[str], metric: str
) -> tuple[float, float, float]:
    a = [rows[t, left][metric] for t in names]
    b = [rows[t, right][metric] for t in names]
    return fmean(a), fmean(b), fmean(y - x for x, y in zip(a, b, strict=True))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path, nargs="?", default=HERE / "baseline.csv")
    p.add_argument("--metric", choices=METRICS, default="best_tm")
    args = p.parse_args()
    rows = read(args.file)
    rows.update(read(HERE / "faster.csv", layout="faster"))
    rows.update(read(HERE / "repeat.csv", layout="repeat"))
    for n in TARGETS:
        suffix = "_template" if n in SLOTS else "_msa"
        for arm in ("release", "faster"):
            rows[n, arm + "_matched"] = rows[n, arm + suffix]
    print(f"{args.metric:>24}  {'candidate':>22}   n     left    right   change")
    for left, right, names in [
        ("faster_msa", "faster_matched", TARGETS),
        ("release_repeat", "faster_matched", TARGETS),
        ("release_matched", "release_repeat", TARGETS),
        ("release_matched", "faster_matched", TARGETS),
        ("faster_msa", "faster_template", sorted(SLOTS)),
        ("release_template", "faster_template", sorted(SLOTS)),
        ("release_msa", "native_msa", TARGETS),
        ("native_seq", "native_msa", TARGETS),
        ("release_msa", "release_template", sorted(SLOTS)),
        ("experimental_msa", "experimental_template", sorted(SLOTS)),
        ("release_template", "native_msa", sorted(SLOTS)),
        ("release_template", "experimental_template", sorted(SLOTS)),
    ]:
        a, b, d = compare(rows, left, right, names, args.metric)
        print(f"{left:>24}  {right:>22}  {len(names):2}  {a:7.4f}  {b:7.4f}  {d:+7.4f}")
    native, release = elapsed(HERE / "timings.csv")
    print(
        f"Matched wall time   native {native:.1f} s   release {release:.1f} s   {release / native:.2f}x"
    )


if __name__ == "__main__":
    main()
