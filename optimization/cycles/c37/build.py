"""Add matched FP32 activation checkpoints to the pinned C19 CUDA library."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

PARENT = "667f304969d23b2211e62584543ea5188984056b5b9401f38dcb3549972fc635"
ROOT = Path(__file__).resolve().parent
SRC = Path("native_source/af3/src")


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def after(source: str, site: str, extra: str) -> str:
    if source.count(site) != 1:
        raise ValueError(f"Unexpected site {site}")
    return source.replace(site, site + "\n  " + extra)


def before(source: str, site: str, extra: str) -> str:
    if source.count(site) != 1:
        raise ValueError(site)
    return source.replace(site, extra + "\n" + site)


def instrument(rel: Path, source: str) -> str:
    if rel == SRC / "atom.cuh":
        source = after(
            source, '#include "denoiser_bridge.cuh"', '#include "probe37.cuh"'
        )
        source = before(
            source,
            "  convert(q2k, o.qCond, o.kCond, C);",
            'probe37::mark("atom.cond", o.qCond, qRows*C);',
        )
        source = after(
            source, "  o.skip = act;", 'probe37::mark("atom.skip", act, qRows*C);'
        )
        source = after(
            source,
            '  T* qgBase = scratch<T>("ab.qgkv", 2 * qRows * 2 * Wd);',
            'if constexpr (std::is_same_v<T,float>) probe37::mark(B+".input", act, R*C);',
        )
        return before(
            source,
            "  std::vector<float*> logits = atomPairLogits(E, o.pair, pairRows, Cp, nblocks, o.heads, sh);",
            'probe37::mark("atom.pair", o.pair, pairRows*Cp);',
        )
    if rel != SRC / "diffusion.cuh":
        return source
    for site, key, tensor, size in (
        ('rel, Cz, P + ".relpeProjection");', "pair.relative", "relProj", "r*Cz"),
        (
            'Wopt(P + ".pairCondInitialNormOffset"));',
            "pair.normalized",
            "f2n",
            "r*width",
        ),
        (
            'r, width, Cz, P + ".pairCondInitialProjection");',
            "pair.projected",
            "DCACHE.pair",
            "r*Cz",
        ),
        (
            'Wopt(P + ".singleCondInitialNormOffset"));',
            "single.normalized",
            "f1n",
            "n*sw",
        ),
        (
            'n, sw, Cs, P + ".singleCondInitialProjection");',
            "single.projected",
            "DCACHE.singleBase",
            "n*Cs",
        ),
        ('W(P + ".fourierBias"), e, (int)nc);', "noise.fourier", "e", "nc"),
        (
            '1, (int)nc, Cs, P + ".noiseEmbeddingInitialProjection");',
            "noise.projected",
            "proj",
            "Cs",
        ),
        ("  singleFinalNorm(single, n);", "single", "single", "n*Cs"),
        (
            "  Conditioning cond = diffusionConditioning(trunkSingle, trunkPair, targetFeat, SIGMA_DATA, n);  // builds the pair",
            "pair",
            "cond.pair",
            "pairs*Cz",
        ),
        ('  dtap("transformer.act", act, rp);', "tokens.input", "act", "rp"),
        (
            '  dtap("transformer.out", act, rows * perToken);',
            "tokens.output",
            "act",
            "rp",
        ),
        ('Wopt("diffusion.outputNormOffset"));', "tokens.norm", "actn", "rp"),
        ("  float* upd = atomDecoder(actn, f.enc, f.dec);", "update", "upd", "total*3"),
    ):
        source = after(source, site, f'probe37::mark("{key}", {tensor}, {size});')
    source = after(
        source,
        '  dtap("transformer.act", act, rp);',
        'probe37::mark("single.embedding", snProj, np);',
    )
    source = after(
        source,
        '  stage("d.conditioning");',
        'probe37::mark("single.final", cond.single, (size_t)n*384);',
    )
    source = after(
        source,
        '  const bool needTap = M.has("oracle.stages.stages.encoder.tokenAct") || M.has("oracle.stages.stages.transformer.out");',
        'probe37::mark("scaled", scaled, total*3);',
    )
    source = after(
        source,
        '    linear<float, float>(gated, x + r0 * C, r, I, C, P + ".ffwTransition2", false, 1.f);',
        "probe37::mark(P, x, rows*C);",
    )
    site = "    { std::string wq = qkvgWeight(B, C, Wd, false);"
    assert source.count(site) == 1
    return source.replace(
        site,
        '    if constexpr (std::is_same_v<T,float>) probe37::mark("tokens.in"+std::to_string(b), act, rows*C);\n'
        + site,
    )


def stage(base: Path, out: Path) -> dict[str, Any]:
    if digest(base / "build.json") != PARENT:
        raise ValueError("Unknown build")
    old: dict[str, Any] = json.loads((base / "build.json").read_text())
    out.mkdir(parents=True, exist_ok=False)
    for name, pin in old["staged_files"].items():
        src = base / name
        if digest(src) != pin:
            raise ValueError(name)
        if name in ("denoiser.so", "compile.log"):
            continue
        dst = out / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if Path(name) in (SRC / "diffusion.cuh", SRC / "atom.cuh"):
            dst.write_text(instrument(Path(name), src.read_text()))
        else:
            shutil.copyfile(src, dst)
    shutil.copyfile(ROOT / "probe.cuh", out / SRC / "probe37.cuh")
    shutil.copyfile(Path(__file__), out / "build_probes.py")
    return old


def build() -> None:
    base = ROOT.parents[1] / "native_port/denoiser_builds/attempt01"
    out = ROOT / "build_receipts/attempt01"
    old = stage(base, out)
    cmd = [s.replace(str(base), str(out)) for s in old["command"]]
    assert str(out / "denoiser.so") == cmd[-1] and str(base) not in " ".join(cmd)
    with (out / "compile.log").open("x") as log:
        proc = subprocess.run(
            cmd, stdout=log, stderr=subprocess.STDOUT, cwd=out, timeout=600, check=False
        )
    receipt = dict(
        schema=old["schema"],
        parent=PARENT,
        command=cmd,
        cwd=str(out),
        exit_code=proc.returncode,
        status="failed" if proc.returncode else "compiled",
        diagnostic_only=True,
        staged_files={
            str(p.relative_to(out)): digest(p)
            for p in sorted(out.rglob("*"))
            if p.is_file()
        },
    )
    if not proc.returncode:
        receipt["library_sha256"] = digest(out / "denoiser.so")
    (out / "build.json").write_text(json.dumps(receipt, indent=2) + "\n")
    if proc.returncode:
        raise SystemExit(proc.returncode)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        stage(Path(sys.argv[1]), Path(sys.argv[2]))
    else:
        build()
