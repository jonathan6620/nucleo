"""Prepare matched public RNA jobs and select five predictions without reading the reference."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import struct
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
PANEL = json.loads((HERE / "panel.json").read_bytes())
SEEDS = range(101, 106)
BASE = "https://huggingface.co/datasets/RNA-Structure-AI-HHMI/nucleo-eval/resolve/v1.0.1/data/"
COLUMNS = [
    "group_PDB",
    "id",
    "type_symbol",
    "label_atom_id",
    "label_alt_id",
    "label_comp_id",
    "label_asym_id",
    "label_entity_id",
    "label_seq_id",
    "pdbx_PDB_ins_code",
    "Cartn_x",
    "Cartn_y",
    "Cartn_z",
    "occupancy",
    "B_iso_or_equiv",
    "auth_seq_id",
    "auth_asym_id",
    "pdbx_PDB_model_num",
]
Row = dict[str, Any]


def checked(root: Path, entry: dict[str, str]) -> bytes:
    path = root / entry["path"]
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError(f"unexpected SHA-256 for {path}")
    return data


def fetch(root: Path, item: dict[str, str]) -> None:
    path = root / item["path"]
    if path.exists():
        checked(root, item)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(BASE + item["path"], timeout=90) as stream:
        data = stream.read(32 << 20)
    if hashlib.sha256(data).hexdigest() != item["sha256"]:
        raise ValueError(f"download checksum mismatch for {path}")
    with path.open("xb") as out:
        out.write(data)


def coord(value: str) -> str:
    # Reproduce the released reader's float32 values, including mmCIF formatting.
    x = struct.unpack("<f", struct.pack("<f", float(value)))[0]
    if not math.isfinite(x) or x <= -99999999:
        raise ValueError("missing coordinate in a mapped residue")
    return str(x)


def frame(records: list[dict[str, str]], k: int, count: int) -> str:
    atoms = []
    for i, row in enumerate(records, 1):
        x = row[f"x_{k}"]
        if x in ("", "NA", "NaN", "nan") or float(x) <= -99999999:
            continue
        xyz = " ".join(coord(row[f"{axis}_{k}"]) for axis in "xyz")
        atoms.append(
            f"""ATOM  {i} C "C1'" . {row["resname"]} A 1 {i} ? {xyz} 1.00 0.00 {i} A 1"""
        )
    if not atoms or len(atoms) != count:
        raise ValueError(f"unexpected coverage in template slot {k}")
    return "\n".join(
        [
            "data_template",
            "loop_",
            *("_atom_site." + key for key in COLUMNS),
            *atoms,
            "#",
            "",
        ]
    )


def input_job(features: Path, name: str, use_templates: bool) -> Row:
    spec = PANEL[name]
    msa = checked(features, spec["msa"]).decode()
    seq = msa.splitlines()[1]
    if not msa.startswith(">") or len(seq) != spec["length"] or set(seq) - set("ACGU"):
        raise ValueError(f"unexpected RNA query for {name}")
    job: Row = {
        "name": name,
        "dialect": "alphafold3",
        "version": 2,
        "sequences": [{"rna": {"id": "A", "sequence": seq, "unpairedMsa": msa}}],
    }
    if use_templates and spec["slots"]:
        raw = checked(features, spec["template"])
        with gzip.open(io.BytesIO(raw), "rt", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != len(seq) or any(
            row["resname"] != seq[i - 1] or int(row["ID"].rsplit("_", 1)[1]) != i
            for i, row in enumerate(rows, 1)
        ):
            raise ValueError(f"template residue mismatch for {name}")
        # Frozen decisions from read_template_csv(EVAL_TEMPLATE_GATE) on the pinned files.
        slots = [
            {"chain": "A", "text": frame(rows, k, count)}
            for k, count in zip(spec["slots"], spec["positions"], strict=True)
        ]
        block = {"templates": slots}
        if (
            hashlib.sha256(json.dumps(block).encode()).hexdigest()
            != spec["block_sha256"]
        ):
            raise ValueError(
                f"template data differs from the public benchmark for {name}"
            )
        job["nucleo"] = block
    return job


def check_request(names: list[str], mode: str) -> None:
    if (
        mode not in ("matched", "msa")
        or not names
        or len(set(names)) != len(names)
        or not set(names) <= PANEL.keys()
    ):
        raise ValueError("expected unique panel IDs")


def release_input(features: Path, names: list[str], mode: str) -> list[Row]:
    """Build predict_rna.py inputs from the same checked features as the native jobs."""
    check_request(names, mode)
    root = features.resolve(strict=True)
    jobs = []
    for name in names:
        job = input_job(root, name, mode == "matched")
        spec = PANEL[name]
        chain = {
            "sequence": job["sequences"][0]["rna"]["sequence"],
            "count": 1,
            "unpairedMsaPath": str(root / spec["msa"]["path"]),
        }
        entry: Row = {"name": name, "sequences": [{"rnaSequence": chain}]}
        if "nucleo" in job:
            entry["conditioning"] = {
                "template_csv_files": {"A": str(root / spec["template"]["path"])},
                "template_gate": "eval",
                "template_max_slots": 4,
            }
        jobs.append(entry)
    return jobs


def prepare(
    features: Path, output: Path, names: list[str], mode: str, *, quick: bool = False
) -> None:
    check_request(names, mode)
    jobs = [input_job(features, n, mode == "matched") for n in names]
    output.mkdir(parents=True)
    lines = []
    checks = {}
    for seed in SEEDS[:1] if quick else SEEDS:
        for name, job in zip(names, jobs, strict=True):
            stem = f"{name}_{seed}"
            folder = output / stem
            folder.mkdir()
            body = (
                json.dumps({**job, "modelSeeds": [seed]}, sort_keys=True) + "\n"
            ).encode()
            (folder / "input.json").write_bytes(body)
            checks[stem] = hashlib.sha256(body).hexdigest()
            lines.append(f"{stem}/fold.cif --job={stem}/input.json --seed={seed}")
    (output / "batch.txt").write_text("\n".join(lines) + "\n")
    run: Row = {"targets": names, "mode": mode, "inputs": checks}
    if quick:
        run["quick"] = True
    (output / "panel-run.json").write_text(json.dumps(run, indent=2) + "\n")


def candidates(work: Path, name: str, seed: int, expected: str, mode: str) -> list[Row]:
    folder = work / f"{name}_{seed}"
    body = (folder / "input.json").read_bytes()
    if hashlib.sha256(body).hexdigest() != expected:
        raise ValueError(f"input changed in {folder}")
    job = json.loads(body)
    spec = PANEL[name]
    chain = job["sequences"][0]["rna"]
    msa = chain["unpairedMsa"]
    if (
        job["name"] != name
        or job["modelSeeds"] != [seed]
        or len(job["sequences"]) != 1
        or chain["sequence"] != msa.splitlines()[1]
        or hashlib.sha256(msa.encode()).hexdigest() != spec["msa"]["sha256"]
    ):
        raise ValueError(f"wrong query or seed in {folder}")
    if mode == "matched" and spec["slots"]:
        block = job.get("nucleo")
        if (
            not block
            or hashlib.sha256(json.dumps(block).encode()).hexdigest()
            != spec["block_sha256"]
        ):
            raise ValueError(f"wrong template slots in {folder}")
    elif "nucleo" in job:
        raise ValueError(f"unexpected template slots in {folder}")
    return native_draws(work, folder, seed)


def native_draws(work: Path, folder: Path, seed: int) -> list[Row]:
    """Check five native structures and their default pick for one seed."""
    with (folder / "fold_ranking_scores.csv").open(newline="") as f:
        ranks = list(csv.DictReader(f))
    if (
        len(ranks) != 5
        or {int(r["seed"]) for r in ranks} != {seed}
        or {int(r["sample"]) for r in ranks} != set(range(5))
    ):
        raise ValueError(f"expected five samples for seed {seed}")
    best = (folder / "fold.cif").read_bytes().splitlines()[3:]
    rows: list[Row] = []
    for r in ranks:
        i = int(r["sample"])
        stem = folder / f"fold_sample{i}"
        path = stem.with_suffix(".cif")
        raw = path.read_bytes()
        summary = json.loads(
            (folder / f"{stem.name}_summary_confidences.json").read_bytes()
        )
        confidence = float(summary["mean_plddt"])
        rank = float(r["ranking_score"])
        if not 0 < confidence <= 100 or not math.isfinite(rank) or not best:
            raise ValueError(f"invalid output in {folder}")
        rows.append(
            {
                "seed": seed,
                "index": i,
                "plddt": confidence,
                "ranking": rank,
                "pick": raw.splitlines()[3:] == best,
                "model": str(path.relative_to(work)),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
    picks = [r for r in rows if r["pick"]]
    if len(picks) != 1 or not math.isclose(
        picks[0]["ranking"], max(r["ranking"] for r in rows), abs_tol=1e-6
    ):
        raise ValueError(f"default prediction disagrees with ranking in {folder}")
    return rows


def release_draws(folder: Path, name: str, seed: int) -> tuple[list[Row], str]:
    """Read five unrelaxed predict_rna.py files without importing the release."""
    prefix = f"{name}_seed_{seed}_"
    expected = {f"{prefix}sample_{i}.cif" for i in range(5)}
    if {p.name for p in folder.glob("*.cif")} != expected:
        raise ValueError(f"expected five release structures in {folder}")
    rows = []
    checksum = hashlib.sha256()
    for i in range(5):
        model = folder / f"{prefix}sample_{i}.cif"
        raw = model.read_bytes()
        body = (folder / f"{prefix}summary_confidence_sample_{i}.json").read_bytes()
        summary = json.loads(body)
        confidence, rank = float(summary["plddt"]), float(summary["ranking_score"])
        if not raw or not 0 < confidence <= 100 or not math.isfinite(rank):
            raise ValueError(f"invalid release output for {model.name}")
        digest = hashlib.sha256(raw)
        checksum.update(digest.digest())
        checksum.update(hashlib.sha256(body).digest())
        rows.append(
            {
                "seed": seed,
                "index": i,
                "plddt": confidence,
                "ranking": rank,
                "pick": i == 0,
                "model": f"{name}_{seed}/{model.name}",
                "sha256": digest.hexdigest(),
            }
        )
    return rows, checksum.hexdigest()


def prepare_release(
    roots: list[Path], output: Path, names: list[str], mode: str, *, quick: bool = False
) -> None:
    """Index existing release outputs. The caller declares which inputs were used."""
    check_request(names, mode)
    folders = {}
    checks = {}
    for name in names:
        sources = [p / name for p in roots if (p / name).is_dir()]
        if len(sources) != 1:
            raise ValueError(f"expected one release output directory for {name}")
        for seed in SEEDS[:1] if quick else SEEDS:
            key = f"{name}_{seed}"
            folders[key] = (sources[0] / f"seed_{seed}/predictions").resolve(
                strict=True
            )
            _, checks[key] = release_draws(folders[key], name, seed)
    run = {
        "targets": names,
        "mode": mode,
        "inputs": checks,
        "runner": "release",
        "quick": quick,
    }
    output.mkdir(parents=True)
    for key, folder in folders.items():
        (output / key).symlink_to(folder, target_is_directory=True)
    (output / "panel-run.json").write_text(json.dumps(run, indent=2) + "\n")


def ranked(work: Path) -> tuple[Row, dict[str, list[Row]]]:
    """Verify the raw predictions and keep the remaining ranks for optional relaxation."""
    run = json.loads((work / "panel-run.json").read_bytes())
    if run["mode"] not in ("msa", "matched") or not run["targets"]:
        raise ValueError("invalid run mode or missing targets")
    quick = run.get("quick", False)
    seeds = SEEDS[:1] if quick else SEEDS
    expected = {f"{n}_{seed}" for n in run["targets"] for seed in seeds}
    if not isinstance(quick, bool) or set(run["inputs"]) != expected:
        raise ValueError("input set disagrees with the requested number of seeds")
    runner = run.get("runner", "native")
    if runner not in ("native", "release"):
        raise ValueError("invalid runner")
    selected = {}
    pools = {}
    for name in run["targets"]:
        if name not in PANEL or name in selected:
            raise ValueError("unknown or repeated target")
        pool = []
        for seed in seeds:
            key = f"{name}_{seed}"
            if runner == "release":
                rows, digest = release_draws(work / key, name, seed)
                if digest != run["inputs"][key]:
                    raise ValueError(f"release files changed in {key}")
            else:
                rows = candidates(work, name, seed, run["inputs"][key], run["mode"])
            pool.extend(rows)
        pool.sort(key=lambda r: (-r["plddt"], r["seed"], r["index"]))
        pools[name] = pool
        selected[name] = {"top": pool[:5], "defaults": [r for r in pool if r["pick"]]}
    result: Row = {"mode": run["mode"], "choices": selected}
    if runner == "release":
        result["runner"] = runner
    if quick:
        result["quick"] = True
    return result, pools


def select(work: Path) -> Row:
    return ranked(work)[0]


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    for action in ("sources", "fetch", "prepare", "release-input", "prepare-release"):
        p = sub.add_parser(action)
        p.add_argument(
            "targets", nargs="*", metavar="TARGET", help="public IDs, default all 15"
        )
        if action in ("prepare", "fetch", "release-input"):
            p.add_argument("--features", type=Path, required=True)
        if action == "prepare-release":
            p.add_argument(
                "--results",
                action="append",
                type=Path,
                required=True,
                help="release dump directory, repeat for separate groups",
            )
        if action in ("prepare", "prepare-release", "release-input"):
            p.add_argument("--out", type=Path, required=True)
            p.add_argument("--mode", choices=("msa", "matched"), required=True)
        if action in ("prepare", "prepare-release"):
            p.add_argument(
                "--quick", action="store_true", help="smoke test with seed 101 only"
            )
    s = sub.add_parser("select")
    s.add_argument("run", type=Path)
    args = cli.parse_args()
    if args.action == "select":
        result = select(args.run)
        with (args.run / "selected.json").open("x") as out:
            json.dump(result, out, indent=2, allow_nan=False)
            out.write("\n")
        return
    names = args.targets or sorted(PANEL)
    if set(names) - PANEL.keys():
        cli.error(f"choose from {', '.join(sorted(PANEL))}")
    if args.action == "release-input":
        jobs = release_input(args.features, names, args.mode)
        with args.out.open("x") as stream:
            json.dump(jobs, stream, sort_keys=True)
            stream.write("\n")
    elif args.action == "prepare-release":
        prepare_release(args.results, args.out, names, args.mode, quick=args.quick)
    elif args.action in ("fetch", "sources"):
        for n in names:
            for key in ("msa", "template") if PANEL[n]["slots"] else ("msa",):
                x = PANEL[n][key]
                if args.action == "sources":
                    print(x["sha256"], BASE + x["path"])
                else:
                    fetch(args.features, x)
    else:
        prepare(args.features, args.out, names, args.mode, quick=args.quick)


if __name__ == "__main__":
    main()
