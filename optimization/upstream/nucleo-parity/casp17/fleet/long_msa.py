"""Compare C++ input rows and host draw order with four observed release passes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from check import KIT  # noqa: E402
from cases import campaign_case  # noqa: E402
from features import Array, build_model, read_features  # noqa: E402
from features import compare as compare_features  # noqa: E402
from long_cases import POOLS, ROWS, LongCampaign, long_case, select_pools  # noqa: E402
from panel import TARGETS, Row, require, sha, write  # noqa: E402
from receipts import original, read, validate_predictions  # noqa: E402

ROW_DIGESTS = "1190b25643d8e25351e43e4cf651a400b4261db5f90075a1ec8dd4a51711d14d"


def row_fixture(case: LongCampaign) -> Row:
    path = HERE / "long-rows.json"
    require(sha(path) == ROW_DIGESTS, "Changed reference row hashes")
    fixtures = read(path)
    require(set(fixtures) == set(POOLS), "Incomplete release row panel")
    info: Row = fixtures[case.key]
    require(
        info["seed"] == case.seed
        and info["msa_sha256"] == case.msa_sha
        and info["checkpoint_sha256"] == case.checkpoint_sha,
        "Wrong row reference",
    )
    trace: Row = info["trace"]
    return trace


def packed_rows(folder: Path, case: LongCampaign) -> Array:
    entries = {}
    for line in (folder / "model.idx").read_text().splitlines():
        kind, key, *values = line.split()
        if key in ("batch.sequences", "batch.numMsa", "batch.msaPacked"):
            require(key not in entries, "Duplicate MSA feature")
            entries[key] = (kind, values)
    depth = case.msa_rows if case.msa_sha else 2
    limit = 1024 if case.msa_sha else 1
    for key, expected in (("batch.sequences", depth), ("batch.numMsa", limit)):
        kind, (value,) = entries[key]
        require(kind == "m" and float(value) == expected, "Changed MSA depth or cap")
    kind, (offset, size) = entries["batch.msaPacked"]
    count = depth * TARGETS[case.target]
    require(kind == "i" and int(offset) >= 0 and int(size) == count, "Invalid MSA")
    array = np.fromfile(folder / "model.bin", "<u4", count, offset=4 * int(offset))
    return array.reshape(depth, -1)


def canonical(packed: Array, case: LongCampaign) -> Array:
    # Invert cpp/featurise/protenix_pool.h pxToAf3 for canonical RNA and gap.
    # These particular A3Ms have no insertions. Check the mask and deletion
    # bytes as well as the encoded base of every cell.
    require(np.all((packed >> 8) == 256), "Nonzero deletions or masked MSA cells")
    codes = packed & 255
    require(np.all((21 <= codes) & (codes <= 25)), "Unexpected MSA token")
    rows: Array = np.asarray([31, 21, 22, 23, 24], dtype="u1")[codes - 21]
    if not case.msa_sha:
        require(len(rows) == 2 and np.array_equal(*rows), "Distinct MSA-off rows")
        rows = rows[:1]
    require(rows.shape == (case.msa_rows, TARGETS[case.target]), "Wrong MSA shape")
    return rows


def observe(case: LongCampaign, packed: Array, probe: Path) -> Row:
    rows = canonical(packed, case)
    output = subprocess.check_output(
        [str(probe), str(case.seed), str(len(packed)), str(len(rows))],
        text=True,
        timeout=30,
    )
    draws = []
    for line in output.splitlines():
        ids = np.array([int(i) for i in line.split()], dtype="<i4")
        require(
            1 <= len(ids) <= len(rows)
            and len(set(ids)) == len(ids)
            and ids.min() >= 0
            and ids.max() < len(packed),
            "Invalid sampled row indices",
        )
        if not case.msa_sha:
            # Either stored copy denotes the same single release query.
            ids.fill(0)
        draws.append(
            dict(count=len(ids), sha256=hashlib.sha256(ids.tobytes()).hexdigest())
        )
    require(len(draws) == 4, "Incomplete draw trace")
    return dict(
        shape=list(rows.shape),
        msa_sha256=hashlib.sha256(rows.tobytes()).hexdigest(),
        nonzero_deletions={"has_deletion": 0, "deletion_value": 0},
        draws=draws,
    )


def csv_features(case: LongCampaign, records: Path) -> dict[str, Array]:
    """The public CSV is the portable reference for C1' distances and gaps."""
    path = case.template_path(records)
    if not case.template or path is None:
        return {}
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    coords = np.array(
        [
            [[float(row[f"{axis}_{slot}"] or "nan") for axis in "xyz"] for row in rows]
            for slot in range(1, case.template.slots + 1)
        ],
        dtype=np.float32,
    )
    mask = np.isfinite(coords[:, :, 0])
    require(np.all(np.isfinite(coords) == mask[:, :, None]), "Partial template point")
    return dict(template_coords=coords, template_coords_mask=mask.astype(np.float32))


def compare(
    case: LongCampaign, folder: Path | None, records: Path, exe: Path, probe: Path
) -> Row:
    case.verify_record(records)
    recipe = campaign_case(case, records)
    if folder is None:
        reference = row_fixture(case)
        receipt_sha = None
    else:
        validate_predictions(case, original(case, folder))
        receipt = folder / str(case.seed) / "result.json"
        reference = read(receipt)["cases"][case.target]["msa_trace"]
        receipt_sha = sha(receipt)
    require(len(reference["draws"]) == 4, "Missing reference passes")
    with tempfile.TemporaryDirectory() as scratch:
        model = build_model(exe, recipe, Path(scratch))
        native = observe(case, packed_rows(model, case), probe)
        features = compare_features(
            recipe, csv_features(case, records), read_features(model, recipe)
        )
    checks = {k: reference[k] == v for k, v in native.items()}
    passed = all(checks.values()) and features["passed"]
    print(
        case.key,
        "PASS" if passed else "FAILED",
        [d["count"] for d in native["draws"]],
        features["covered_tokens"],
    )
    if not passed:
        print("Failed row checks", [k for k, v in checks.items() if not v])
        print(
            "Failed feature checks", [k for k, v in features["checks"].items() if not v]
        )
    return dict(
        reference_receipt=receipt_sha,
        reference=reference,
        native=native,
        checks=checks,
        features=features,
        passed=passed,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=KIT.parents[2])
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument(
        "--captures",
        type=Path,
        help="Use repeat-POOL/ captures instead of the pinned row digests",
    )
    parser.add_argument("--target", choices=("long", *ROWS, *POOLS), default="long")
    parser.add_argument("--out", type=Path, required=True, help="Fresh JSON file")
    a = parser.parse_args()
    src = a.checkout.resolve() / "af3/src"
    exe = a.checkout.resolve() / "cpp/featurise/featurise"
    targets = select_pools(a.target)
    with tempfile.TemporaryDirectory() as tmp:
        probe = Path(tmp) / "rows"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O2",
                "-I",
                str(src),
                str(HERE / "msa_rows.cpp"),
                "-o",
                str(probe),
            ],
            check=True,
            timeout=60,
        )
        results = {
            key: compare(
                long_case(key, a.repo / "casp17"),
                a.captures / f"repeat-{key}" if a.captures else None,
                a.repo / "casp17",
                exe,
                probe,
            )
            for key in targets
        }
    require("torch" not in sys.modules, "Unexpected torch import")
    write(
        a.out,
        dict(
            featurise_sha256=sha(exe),
            rng_sha256=sha(src / "nucleo_rng.h"),
            probe_sha256=sha(HERE / "msa_rows.cpp"),
            pools=results,
        ),
    )
    passed = sum(r["passed"] for r in results.values())
    print(f"Passed {passed}/{len(results)} input checks. Report in {a.out}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as exc:
        print(f"Invalid or incomplete input check: {exc}", file=sys.stderr)
        sys.exit(2)
