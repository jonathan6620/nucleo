"""Reproduce Nucleo's paired protein row order for the one two-protein case.

This is an optional diagnostic for the released, two-line A3M files.
It uses only raw alignment records. No structure or confidence scores.
"""

from __future__ import annotations

import hashlib
import json
import re
import string
from typing import Any

PAIR_SHA = "eb177679be3b82afcad91f6d8d216cfda703ca0e1fa7e55c5a33790d882a174e"

SPECIES = re.compile(
    r"(?:tr|sp)\|[A-Z0-9]{6,10}(?:_\d+)?\|[A-Z0-9]{1,10}_([A-Z0-9]{1,5})|UniRef100_[^_]+_([^_/]+)"
)
INSERTIONS = str.maketrans("", "", string.ascii_lowercase)


def records(msa: str) -> tuple[list[str], dict[str, list[int]]]:
    import numpy as np

    rows = msa.splitlines()
    seen: set[str] = set()
    sequences = []
    species = []
    for header, seq in zip(rows[::2], rows[1::2], strict=True):
        if not header.startswith(">") or not seq or seq.startswith(">"):
            raise ValueError("expected two-line A3M records")
        key = seq.translate(INSERTIONS)
        if key in seen:
            continue
        sequences.append(seq)
        seen.add(key)
        match = SPECIES.match(header[1:].strip())
        species.append((match[1] or match[2]) if match else "")
    # The upstream release calls ndarray.argsort() on an object array.
    # Equal species can change order compared with a stable sort.
    groups: dict[str, list[int]] = {}
    for i in np.asarray(species, dtype=object).argsort():
        code = species[i]
        if code:
            groups.setdefault(code, []).append(int(i))
    return sequences, groups


def prepair(job: dict[str, Any]) -> None:
    proteins = [s["protein"] for s in job["sequences"] if "protein" in s]
    if job["name"].upper() != "9NLN" or len(proteins) != 2:
        raise ValueError("expected the released 9NLN two-protein input")
    (first, left), (second, right) = (records(c["pairedMsa"]) for c in proteins)
    matches: list[tuple[int, int]] = []
    for code, a in left.items():
        if code in right:
            b = right[code]
            hits = min(600, len(a), len(b))
            matches.extend(zip(a[:hits], b[:hits], strict=True))
    if not matches:
        raise ValueError("no protein pairs")
    # For 9NLN the released float32 rank is log(i) + log(j) plus a
    # constant. All integer products are unique. In Linux NumPy six
    # neighbouring products occur in reverse order after rounding and
    # sorting. Replay these positions from the release's input rows so
    # a different vector log implementation cannot change the control.
    if len(matches) != 6668 or len({i * j for i, j in matches}) != len(matches):
        raise ValueError("unexpected 9NLN pair set")
    order = [(0, 0), *sorted(matches, key=lambda p: p[0] * p[1])]
    for k in (4173, 4392, 5055, 5532, 6203, 6242):
        order[k], order[k + 1] = order[k + 1], order[k]
    for k, (chain, seqs) in enumerate(zip(proteins, (first, second), strict=True)):
        if seqs[0] != chain["sequence"]:
            raise ValueError("protein query changed")
        # Neutral row labels tell the native reader these rows are already paired.
        chain["pairedMsa"] = "".join(
            f">row_{j}\n{seqs[p[k]]}\n" for j, p in enumerate(order)
        )
    data = json.dumps(
        {c["id"]: c["pairedMsa"] for c in proteins}, sort_keys=True, allow_nan=False
    ).encode()
    if hashlib.sha256(data).hexdigest() != PAIR_SHA:
        raise ValueError("pairing order differs from the released 9NLN control")
