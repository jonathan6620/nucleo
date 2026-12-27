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


def screened(path: Path) -> dict[str, dict[str, float]]:
    """Validate the complete five-per-target comparison including retries."""
    counters = (
        "standard_failed",
        "standard_inverted",
        "standard_pass",
        "guarded_failed",
        "guarded_inverted",
        "guarded_pass",
        "retry_pass",
        "kept",
        "last_rank",
        "relaxations",
        "guarded_kept",
    )
    extra = ("extra_100", "extra_500")
    metrics = ("first_tm", "best_tm", "best_lddt")
    arms = ("native", "release")
    data: Scores = {}
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != [
            "target",
            "runner",
            *counters,
            "ranks",
            *metrics,
            *extra,
        ]:
            raise ValueError("unexpected geometry columns")
        for row in reader:
            key = row["target"], row["runner"]
            if key in data or None in row or None in row.values():
                raise ValueError(f"malformed or duplicate geometry row {key}")
            c = {k: int(row[k]) for k in counters + extra}
            for method in ("standard", "guarded"):
                if sum(c[f"{method}_{k}"] for k in ("failed", "inverted", "pass")) > 5:
                    raise ValueError(f"overlapping geometry counts {key}")
            ranks = list(map(int, row["ranks"].split()))
            a, b, n = c["standard_pass"], c["guarded_pass"], c["retry_pass"]
            if (
                min(c.values()) < 0
                or not max(a, b) <= n <= min(5, a + b)
                or c["kept"] != len(ranks)
                or len(ranks) != 5
                or ranks != sorted(set(ranks))
                or not 1 <= ranks[0] <= ranks[-1] <= 25
                or ranks[-1] != c["last_rank"]
                or sum(r <= 5 for r in ranks) != n
                or not n - a <= c["guarded_kept"] <= 5 - a
                or c["relaxations"] != 2 * ranks[-1] - 5 + c["guarded_kept"]
                or c["extra_100"] + c["extra_500"] > 5 - n
            ):
                raise ValueError(f"inconsistent screen or rank counts {key}")
            scores = {k: float(row[k]) for k in metrics}
            if (
                not all(0 <= v <= 1 for v in scores.values())
                or scores["first_tm"] > scores["best_tm"]
            ):
                raise ValueError(f"invalid screened scores {key}")
            data[key] = {**c, **scores}
    if set(data) != {(n, arm) for arm in arms for n in TARGETS}:
        raise ValueError("missing or unexpected screened targets")
    result = {}
    for arm in arms:
        rows = [data[n, arm] for n in TARGETS]
        result[arm] = {
            **{
                k: sum(r[k] for r in rows) for k in counters + extra if k != "last_rank"
            },
            "max_rank": max(r["last_rank"] for r in rows),
            **{k: fmean(r[k] for r in rows) for k in metrics},
        }
    return result


# Each value gives the worker count and the control for comparing raw ranks.
ISOLATED = {"cpu": (8, "cpu"), "cuda": (1, "cpu")}
RETRIES = {
    "cpu_serial": (8, "cpu_serial"),
    "cpu_parallel": (8, "cpu_serial"),
    "cuda_fresh": (1, "cuda_fresh"),
    "cuda_serial": (1, "cuda_fresh"),
    "cuda_parallel": (4, "cuda_serial"),
}


SCREEN_METRICS = ("first_tm", "best_tm", "best_lddt")


def _screen_row(
    row: dict[str, str], counts: tuple[str, ...], method: str
) -> tuple[list[int], dict[str, float]]:
    name = row["target"]
    order = [int(i) for i in row["ranks"].split()]
    attempts, failures, guarded = (int(row[k]) for k in counts[:3])
    if (
        len(order) != 5
        or order != sorted(set(order))
        or not 1 <= order[0] <= order[-1] <= 25
        or not 0 <= guarded <= 5
        or attempts != 2 * order[-1] - 5 + guarded
        or not 0 <= failures <= attempts - 5
    ):
        raise ValueError(f"inconsistent cleanup counts {name} {method}")
    if "reused" in counts:
        # Each visited rank has exactly one standard attempt. A numerical
        # failure before placement can prevent reuse on its guarded retry.
        repeat = attempts - order[-1]
        reused = int(row["reused"])
        if method == "cuda_fresh":
            if reused != 0:
                raise ValueError(f"fresh placement reused for {name}")
        elif not max(0, repeat - failures) <= reused <= repeat:
            raise ValueError(f"inconsistent reused count for {name} {method}")
    result = {k: float(row[k]) for k in SCREEN_METRICS}
    if (
        not all(0 <= v <= 1 for v in result.values())
        or result["first_tm"] > result["best_tm"]
    ):
        raise ValueError(f"invalid cleanup scores {name} {method}")
    return order, {**result, **{k: int(row[k]) for k in counts}}


def platforms(scores: Path, times: Path, *, retries: bool = False) -> Scores:
    """Verify the paired seeded screens, including ranks and retry counts."""
    label = "method" if retries else "platform"
    groups = RETRIES if retries else ISOLATED
    arms = [(runner, device) for device in groups for runner in ("native", "release")]
    counts: tuple[str, ...] = ("attempts", "failures", "guarded_kept")
    if retries:
        counts += ("reused",)
    metrics = SCREEN_METRICS
    values: Scores = {}
    ranks: dict[tuple[str, str], dict[str, list[int]]] = {k: {} for k in arms}
    with times.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["runner", label, "workers", "seconds"]:
            raise ValueError("unexpected cleanup timing columns")
        for row in reader:
            key = row["runner"], row[label]
            if key not in arms or key in values or None in row or None in row.values():
                raise ValueError(f"invalid cleanup timing row {key}")
            seconds = float(row["seconds"])
            if (
                not math.isfinite(seconds)
                or seconds <= 0
                or int(row["workers"]) != groups[key[1]][0]
            ):
                raise ValueError(f"invalid elapsed time or worker count {key}")
            values[key] = {"seconds": seconds}
    if set(values) != set(arms):
        raise ValueError("missing cleanup timing")
    data: dict[tuple[str, str], list[dict[str, float]]] = {k: [] for k in arms}
    with scores.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != [
            "target",
            "runner",
            label,
            *counts,
            "ranks",
            *metrics,
        ]:
            raise ValueError("unexpected platform columns")
        for row in reader:
            key = row["runner"], row[label]
            name = row["target"]
            if (
                key not in ranks
                or name not in TARGETS
                or name in ranks[key]
                or None in row
                or None in row.values()
            ):
                raise ValueError(f"invalid platform row {name} {key}")
            order, result = _screen_row(row, counts, key[1])
            ranks[key][name] = order
            data[key].append(result)
    if any(set(by_name) != set(TARGETS) for by_name in ranks.values()):
        raise ValueError("incomplete platform results")
    for key, rows in data.items():
        reference = ranks[key[0], groups[key[1]][1]]
        current = ranks[key]
        values[key].update(
            **{k: fmean(r[k] for r in rows) for k in metrics},
            **{k: sum(r[k] for r in rows) for k in counts},
            shared=sum(
                len(set(reference[t]).intersection(current[t])) for t in TARGETS
            ),
            same_first=sum(reference[t][0] == current[t][0] for t in TARGETS),
        )
    return values


def direct(scores: Path, times: Path) -> tuple[dict[str, dict[str, float]], Scores]:
    """Read one timed launch per implementation, including model loading and selection."""
    runners = ("native", "release")
    totals: dict[str, dict[str, float]] = {}
    phases = ("inference_s", "cleanup_s", "wall_s")
    with times.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["runner", "workers", *phases]:
            raise ValueError("unexpected batch timing columns")
        for row in reader:
            runner = row["runner"]
            if (
                runner not in runners
                or runner in totals
                or None in row
                or None in row.values()
                or int(row["workers"]) != 4
            ):
                raise ValueError("invalid batch timing row")
            timing = {k: float(row[k]) for k in phases}
            if not all(math.isfinite(x) and x > 0 for x in timing.values()) or (
                timing["inference_s"] + timing["cleanup_s"] > timing["wall_s"]
            ):
                raise ValueError(f"invalid elapsed time for {runner}")
            totals[runner] = timing
    if set(totals) != set(runners):
        raise ValueError("missing batch timing")

    counts = ("attempts", "failures", "guarded_kept", "reused")
    overlap = ("same_raw", "same_first", "shared")
    results: Scores = {}
    with scores.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != [
            "target",
            "runner",
            *counts,
            "ranks",
            *overlap,
            *SCREEN_METRICS,
        ]:
            raise ValueError("unexpected batch score columns")
        for row in reader:
            key = (row["target"], row["runner"])
            if (
                key[0] not in TARGETS
                or key[1] not in runners
                or key in results
                or None in row
                or None in row.values()
            ):
                raise ValueError(f"invalid batch score row {key}")
            raw, first, shared = (int(row[k]) for k in overlap)
            if not (0 <= raw <= 25 and first in (0, 1) and first <= shared <= 5):
                raise ValueError(f"invalid prediction overlap {key}")
            _, values = _screen_row(row, counts, "cuda_parallel")
            results[key] = {**values, **{k: int(row[k]) for k in overlap}}
    if len(results) != len(TARGETS) * len(runners):
        raise ValueError("incomplete batch scores")
    for runner in runners:
        rows = [results[t, runner] for t in TARGETS]
        totals[runner].update(
            **{k: fmean(r[k] for r in rows) for k in SCREEN_METRICS},
            **{k: sum(r[k] for r in rows) for k in counts + overlap},
        )
    return totals, results


def paired_gaps(rows: Scores, metric: str) -> dict[str, float]:
    """Keep the direction of the change for each RNA, even if the means coincide."""
    return {n: rows[n, "native"][metric] - rows[n, "release"][metric] for n in TARGETS}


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
    print(
        "After relaxation   standard  guarded  retry  kept  attempts  first TM  best TM  best lDDT"
    )
    for arm, r in screened(HERE / "screen.csv").items():
        print(
            f"{arm:>16} {r['standard_pass']:>10.0f} {r['guarded_pass']:>8.0f} "
            f"{r['retry_pass']:>6.0f} {r['kept']:>5.0f} {r['relaxations']:>9.0f} "
            f"{r['first_tm']:>9.4f} {r['best_tm']:>8.4f} {r['best_lddt']:>10.4f}"
        )
    print(
        "Hydrogen seed 101   platform  attempts   cleanup s  first TM  best TM  best lDDT"
    )
    stats = platforms(HERE / "platforms.csv", HERE / "cleanup_times.csv")
    for (runner, device), r in stats.items():
        print(
            f"{runner:>17} {device:>10} {r['attempts']:>9.0f} {r['seconds']:>11.1f}"
            f" {r['first_tm']:>9.4f} {r['best_tm']:>8.4f} {r['best_lddt']:>10.4f}"
        )
    for runner in ("native", "release"):
        cuda = stats[runner, "cuda"]
        print(
            f"{runner} CPU and CUDA retained {cuda['shared']:.0f}/75 common inputs"
            f" and the same first choice on {cuda['same_first']:.0f}/15 RNAs."
        )
    for device in ("cpu", "cuda"):
        a = native + stats["native", device]["seconds"]
        b = release + stats["release", device]["seconds"]
        print(
            f"Inference plus {device} cleanup (separate runs)"
            f"   native {a:.1f} s   release {b:.1f} s   {b / a:.2f}x"
        )

    runs = platforms(HERE / "retries.csv", HERE / "retry_times.csv", retries=True)
    print(
        "Retry method         runner    cleanup s  total s   first TM  best TM  best lDDT  reused  same first  shared"
    )
    for method in RETRIES:
        for runner, inference in [("native", native), ("release", release)]:
            r = runs[runner, method]
            print(
                f"{method:<20} {runner:<8} {r['seconds']:>10.1f} {inference + r['seconds']:>8.1f}"
                f" {r['first_tm']:>10.4f} {r['best_tm']:>8.4f} {r['best_lddt']:>10.4f}"
                f" {r['reused']:>7.0f} {r['same_first']:>11.0f} {r['shared']:>7.0f}"
            )
    for method in RETRIES:
        a = native + runs["native", method]["seconds"]
        b = release + runs["release", method]["seconds"]
        print(f"Combined stages with {method:<14}  release/native {b / a:.2f}x")

    measured, batch = direct(HERE / "batch.csv", HERE / "batch_times.csv")
    print(
        "One batch   inference s  cleanup s  wall s   first TM  best TM  best lDDT  same raw  same first  shared"
    )
    for runner in ("native", "release"):
        t = measured[runner]
        print(
            f"{runner:<10} {t['inference_s']:>11.1f} {t['cleanup_s']:>10.1f} {t['wall_s']:>7.1f}"
            f" {t['first_tm']:>10.4f} {t['best_tm']:>8.4f} {t['best_lddt']:>10.4f}"
            f" {t['same_raw']:>9.0f} {t['same_first']:>11.0f} {t['shared']:>7.0f}"
        )
    print(
        f"One batch   release/native {measured['release']['wall_s'] / measured['native']['wall_s']:.2f}x"
    )
    print(
        "Native minus release   mean absolute gap    smallest change    largest change"
    )
    for metric in SCREEN_METRICS:
        gaps = paired_gaps(batch, metric)
        low, high = min(gaps, key=gaps.__getitem__), max(gaps, key=gaps.__getitem__)
        print(
            f"{metric:<22} {fmean(map(abs, gaps.values())):>17.4f}"
            f"  {low:>8} {gaps[low]:+8.4f}  {high:>7} {gaps[high]:+8.4f}"
        )


if __name__ == "__main__":
    main()
