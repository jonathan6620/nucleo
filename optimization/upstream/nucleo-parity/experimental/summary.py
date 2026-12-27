"""Replay the public post-CASP comparisons. Standard library, no model imports."""

from __future__ import annotations

import argparse
import csv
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
METRICS = ("default_tm", "first_tm", "best_tm", "best_lddt")
COLUMNS = ("target", "length", "condition", "templates", *METRICS)
Scores = dict[tuple[str, str], dict[str, float]]


def read(path: Path) -> Scores:
    rows: Scores = {}
    lengths: dict[str, int] = {}
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != list(COLUMNS):
            raise ValueError("unexpected column names")
        for row in reader:
            target, arm = key = row["target"], row["condition"]
            if None in row or None in row.values() or key in rows:
                raise ValueError(f"malformed or duplicate row {key}")
            n = int(row["length"])
            if n <= 0 or lengths.setdefault(target, n) != n:
                raise ValueError(f"inconsistent length {key}")
            slots = SLOTS.get(target, 0) if arm.endswith("_template") else 0
            if int(row["templates"]) != slots:
                raise ValueError(f"wrong number of templates {key}")
            values = {k: float(row[k]) for k in METRICS}
            if any(not math.isfinite(v) or not 0 <= v <= 1 for v in values.values()):
                raise ValueError(f"invalid score {key}")
            if values["first_tm"] > values["best_tm"]:
                raise ValueError(f"first exceeds best {key}")
            rows[key] = values
    expected = {(n, a) for n in TARGETS for a in FULL} | {
        (n, a) for n in SLOTS for a in SUBSET
    }
    if rows.keys() != expected:
        raise ValueError(
            f"unexpected or missing results {sorted(expected ^ rows.keys())}"
        )
    return rows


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
    print(f"{args.metric:>24}  {'candidate':>22}   n     left    right   change")
    for left, right, names in [
        ("release_msa", "native_msa", TARGETS),
        ("native_seq", "native_msa", TARGETS),
        ("release_msa", "release_template", sorted(SLOTS)),
        ("experimental_msa", "experimental_template", sorted(SLOTS)),
        ("release_template", "native_msa", sorted(SLOTS)),
        ("release_template", "experimental_template", sorted(SLOTS)),
    ]:
        a, b, d = compare(rows, left, right, names, args.metric)
        print(f"{left:>24}  {right:>22}  {len(names):2}  {a:7.4f}  {b:7.4f}  {d:+7.4f}")


if __name__ == "__main__":
    main()
