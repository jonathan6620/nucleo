"""Prepare the pinned FP32 native denoiser once per feature generation."""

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


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def instrument(source: str) -> str:
    def replace(site: str, new: str) -> None:
        nonlocal source
        if source.count(site) != 1:
            raise ValueError(site)
        source = source.replace(site, new)

    site = "bool bound = false, warmed = false;"
    replace(
        site,
        site
        + """
  std::unique_ptr<DiffusionFold> shared;
  uint64_t prepared_generation = 0;""",
    )
    site = "NUCLEO_API int nucleo_denoiser_bind("
    replace(
        site,
        """NUCLEO_API int nucleo_denoiser_enable_cache(NucleoDenoiser* context, void* stream) {
  std::lock_guard<std::mutex> guard(apiMutex); apiError.clear();
  try {
    requireContext(context, stream);
    require(!context->bound && !context->generation && !context->config.tf32 &&
            !context->config.shared_cache, "Enable once before binding FP32 features");
    context->config.shared_cache = 1;
    return 0;
  } catch (const std::exception& error) { return fail(-1, error.what()); }
  catch (...) { return fail(-1, "Unknown cache setup failure"); }
}
"""
        + site,
    )
    site = "clearAliases(*context);"
    if source.count(site) != 2:
        raise ValueError(site)
    source = source.replace(
        site,
        """
    context->shared.reset(); context->prepared_generation = 0;
    clearAliases(*context);""",
    )
    replace(
        source[
            source.index("  // Uncached original mode:") : source.index(
                "  require(!fold.usePre"
            )
        ],
        """  if (!context.config.shared_cache || !context.shared) {
    require(!context.config.shared_cache || !context.warmed, "Cache lost after warmup");
    context.shared = std::make_unique<DiffusionFold>(prepareDiffusion(
        f.s_trunk.data, f.z_trunk.data, f.s_inputs.data,
        Fdev("nucleo.sequenceMask"), f.tokens, false));
    context.prepared_generation = context.generation;
    ++context.preparations;
  }
  require(context.prepared_generation == context.generation && DCACHE.ready,
          "Missing or stale diffusion preparation");
  DiffusionFold& fold = *context.shared;
""",
    )
    return source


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
        if name == "denoiser_api.cu":
            dst.write_text(instrument(src.read_text()))
        else:
            shutil.copyfile(src, dst)
    shutil.copyfile(Path(__file__), out / "build_cache.py")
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
        shared_cache=True,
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
