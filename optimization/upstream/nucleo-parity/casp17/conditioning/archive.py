"""Compare the six CASP inputs to archived predictions using the standard five-model scorer."""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_conditioning as check  # noqa: E402
from candidate import Prediction  # noqa: E402
from decimal_control import audit_pair  # noqa: E402
from evaluate import compare_submissions  # noqa: E402
from cases import SEED, panel  # noqa: E402
from verify import reference  # noqa: E402
from panel import QUICK, RELEASE, Row, load_panel, match_bundle, require, sha, write  # noqa: E402
from receipts import check_scorer  # noqa: E402


def server_control(
    ranked: list[Prediction], refs: list[Path], official: Row, length: int
) -> Row:
    """Rerun all 25 pairs on decimal-only copies before solving the assignment again."""

    def corrected(i: int) -> list[Row]:
        result = []
        for j, ref in enumerate(refs):
            row = official["matrix"][i][j]
            control = audit_pair(ranked[i].path, ref, row["tm"], length)
            result.append(dict(tm=control["decimal_tm"], c1p=row["c1p"]))
        return result

    with ThreadPoolExecutor(3) as pool:
        matrix = list(pool.map(corrected, range(len(ranked))))
    other = match_bundle(matrix)
    return dict(
        changed_pairs=sum(
            p["tm"] != official["matrix"][i][j]["tm"]
            for i, row in enumerate(matrix)
            for j, p in enumerate(row)
        ),
        one_to_one_tm=other["one_to_one_tm"],
        candidate_rank_for_submission=other["candidate_rank_for_submission"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=check.KIT.parents[2])
    parser.add_argument("--records", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--featurise", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    if bool(a.featurise) != bool(a.replay):
        parser.error("Use --replay with --featurise")
    require(not a.out.exists(), "Choose a fresh output file")
    repo = a.repo.resolve()
    scorer = check_scorer(repo)
    sys.path.insert(0, str(repo / "benchmark"))
    from scoring import tools

    cases = panel((a.records or repo / "casp17").resolve())
    _, submissions = load_panel(repo)
    _, predictions = reference(a.reference, cases)
    build = None
    if a.replay:
        a.repeat = None
        predictions, receipt = check.candidate(a, cases, a.out.parent)
        build = receipt["process"]["binary_sha256"]
    targets: Row = {}
    for name, case in cases.items():
        if name[:5] not in QUICK:
            continue
        t = name[:5]
        ranked = sorted(predictions[name], key=lambda p: p.rank)
        groups = compare_submissions(t, ranked, submissions[t], 3)
        targets[name] = dict(
            target=t,
            input_sha256=case.identity(),
            server_control=server_control(
                ranked, submissions[t]["server"], groups["server"], len(case.seq)
            ),
            groups={
                key: {k: v for k, v in value.items() if k != "matrix"}
                for key, value in groups.items()
            },
        )
        print(
            name,
            "mean one-to-one TM",
            {k: v["one_to_one_tm"] for k, v in groups.items()},
            flush=True,
        )
    require(len(targets) == 6, "Missing CASP comparisons")
    write(
        a.out,
        dict(
            release=RELEASE,
            reference_sha256=sha(a.reference / str(SEED) / "result.json"),
            binary_sha256=build,
            native_receipt_sha256=sha(a.replay / "receipt.json") if a.replay else None,
            scorer_sha256=scorer,
            usalign=tools.assert_usalign(),
            targets=targets,
        ),
    )


if __name__ == "__main__":
    main()
