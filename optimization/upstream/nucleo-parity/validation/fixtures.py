import argparse
import hashlib
import json
import shutil
from pathlib import Path

p = argparse.ArgumentParser(
    description="Stage public benchmark fixtures for comparison"
)
p.add_argument("repo", type=Path)
p.add_argument("--dimers", action="store_true")
opt = p.parse_args()
repo = opt.repo
dest = Path("dimers" if opt.dimers else "study")
dest.mkdir()
incoming = dest / "inputs"
incoming.mkdir()
ref = dest / "refs"
ref.mkdir()
monomers = (
    "9CFN",
    "9NAM",
    "9E75",
    "9E9Q",
    "MOL9",
    "MOL13",
    "MOL14",
    "TC19Z",
    "9K9J",
    "9E74",
    "9KGG",
)
for name in ("9NA1", "MOL11BAMHIDIMER") if opt.dimers else monomers:
    src = repo / "agentic/benchmark/inputs_public" / name / "input.json"
    (job,) = json.loads(src.read_bytes())
    if (
        set(job) != {"name", "sequences"}
        or job["name"] != name
        or len(job["sequences"]) != (2 if opt.dimers else 1)
    ):
        raise ValueError(f"Unexpected job {name}")
    converted = []
    for label, chain in zip("AB", job["sequences"]):
        rna = chain["rnaSequence"]
        seq = rna["sequence"]
        if (
            set(chain) != {"rnaSequence"}
            or rna["count"] != 1
            or set(rna) != {"sequence", "count"}
            or not seq
            or set(seq) - set("ACGU")
        ):
            raise ValueError(f"Unexpected RNA {name}")
        converted.append({"rna": {"id": label, "sequence": seq, "unpairedMsa": ""}})
    if opt.dimers:
        public = dest / "public" / name
        public.mkdir(parents=True)
        shutil.copyfile(src, public / "input.json")
    obj = {
        "name": name,
        "dialect": "alphafold3",
        "version": 2,
        "modelSeeds": [404],
        "sequences": converted,
    }
    (incoming / (name + ".json")).write_text(json.dumps(obj) + "\n")
    gt = repo / "benchmark/data/gt"
    refsrc = gt / "external" / (name + ".pdb")
    if not refsrc.is_file():
        refsrc = (
            gt / "internal" / (name.lower() + (".cif" if name == "TC19Z" else ".pdb"))
        )
    assert refsrc.is_file()
    shutil.copyfile(refsrc, ref / (name + refsrc.suffix))
with (dest / "fixtures.sha256").open("x") as f:
    for src in sorted(
        path
        for path in dest.glob("**/*")
        if path.is_file() and path.name != "fixtures.sha256"
    ):
        print(
            hashlib.sha256(src.read_bytes()).hexdigest(),
            src.relative_to(dest),
            sep="  ",
            file=f,
        )
