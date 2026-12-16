"""Resume the two authorized CCD assets with checked, bounded HTTP byte ranges."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any

SPECS = {
    "components.v20240608.cif": (427767290, '"f25c2e99f8e9dc4561966c564fed4a63-26"'),
    "components.v20240608.cif.rdkit_mol.pkl": (
        125903802,
        '"1031d7e297ac415997ea1e28c26754d5-8"',
    ),
}
BASE = "https://af3-dev.tos-cn-beijing.volces.com/release_data/"
BLOCK = 8 * 1024 * 1024


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def headers(path: Path) -> dict[str, str]:
    text = path.read_text().replace("\r\n", "\n").strip()
    block = text.split("\n\n")[-1]
    result = {
        key.lower(): value.strip()
        for key, value in re.findall(r"^([^:\n]+):\s*(.*)$", block, re.M)
    }
    result["status"] = block.splitlines()[0]
    return result


def retrieve(
    name: str, target: Path, work: Path, prior_headers: Path | None
) -> dict[str, Any]:
    total, etag = SPECS[name]
    work.mkdir(parents=True, exist_ok=False)
    url = BASE + name
    head = work / "head.txt"
    subprocess.run(
        [
            "curl",
            "-fsSLI",
            "--connect-timeout",
            "20",
            "--max-time",
            "40",
            "--dump-header",
            str(head),
            "--output",
            "/dev/null",
            url,
        ],
        check=True,
        timeout=45,
    )
    values = headers(head)
    if (
        int(values["content-length"]) != total
        or values["etag"] != etag
        or values.get("accept-ranges") != "bytes"
    ):
        raise RuntimeError("Official CCD object metadata changed")
    prefix = target.stat().st_size if target.exists() else 0
    if prefix:
        if prior_headers is None or headers(prior_headers).get("etag") != etag:
            raise ValueError("A partial needs the matching original HTTP receipt")
        if prefix >= total:
            raise ValueError("Reconcile a complete/oversized prior asset separately")
    ranges = [
        (begin, min(begin + BLOCK, total) - 1) for begin in range(prefix, total, BLOCK)
    ]
    start = time.perf_counter()

    def segment(bounds: tuple[int, int]) -> dict[str, Any]:
        begin, end = bounds
        output = work / f"{begin:012d}-{end:012d}.part"
        receipt = output.with_suffix(".headers")
        command = [
            "curl",
            "--fail",
            "--location",
            "--silent",
            "--show-error",
            "--retry",
            "1",
            "--retry-max-time",
            "90",
            "--connect-timeout",
            "20",
            "--max-time",
            "75",
            "--range",
            f"{begin}-{end}",
            "--header",
            "If-Match: " + etag,
            "--max-filesize",
            str(end - begin + 1),
            "--dump-header",
            str(receipt),
            "--output",
            str(output),
            url,
        ]
        subprocess.run(command, check=True, timeout=100)
        response = headers(receipt)
        if (
            " 206 " not in response["status"]
            or response.get("content-range") != f"bytes {begin}-{end}/{total}"
            or response.get("etag") != etag
            or output.stat().st_size != end - begin + 1
        ):
            raise RuntimeError("HTTP range/identity/length mismatch")
        return {
            "first": begin,
            "last": end,
            "bytes": output.stat().st_size,
            "sha256": sha(output),
            "path": str(output),
            "headers": str(receipt),
            "argv": command,
        }

    with ThreadPoolExecutor(max_workers=8) as pool:
        parts = list(pool.map(segment, ranges))
    merged = work / "complete"
    prefix_sha = sha(target) if prefix else None
    with merged.open("xb") as out:
        if prefix:
            with target.open("rb") as old:
                shutil.copyfileobj(old, out, 8 * 1024 * 1024)
        for part in parts:
            path = Path(part["path"])
            if sha(path) != part["sha256"]:
                raise ValueError("Segment changed before merge")
            with path.open("rb") as source:
                shutil.copyfileobj(source, out, 8 * 1024 * 1024)
    if merged.stat().st_size != total:
        raise RuntimeError("Merged length differs")
    result = {
        "url": url,
        "bytes": total,
        "sha256": sha(merged),
        "etag": etag,
        "prefix_bytes": prefix,
        "prefix_sha256": prefix_sha,
        "prefix_header_receipt": str(prior_headers),
        "downloaded_bytes": total - prefix,
        "elapsed_seconds": time.perf_counter() - start,
        "parallel_connections": 8,
        "parts": parts,
    }
    (work / "receipt.json").write_text(json.dumps(result, indent=2) + "\n")
    if prefix:
        target.rename(work / "original_partial")
    merged.rename(target)
    if sha(target) != result["sha256"]:
        raise RuntimeError("Final payload hash differs")
    result["path"] = str(target)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--prior-attempt", type=Path, required=True)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=False)
    files = {}
    for name in SPECS:
        prior = args.prior_attempt / (name + ".get.txt")
        files[name] = retrieve(
            name, args.cache / name, args.work / name, prior if prior.exists() else None
        )
    result = {
        "schema": "nucleo_ccd_retrieval_v1",
        "provenance": "New public downloads; no retained parent content hashes",
        "files": files,
    }
    (args.work / "ccd_assets.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "status": "verified",
                "files": {
                    key: {k: v for k, v in value.items() if k != "parts"}
                    for key, value in files.items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
