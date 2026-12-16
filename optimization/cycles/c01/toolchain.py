#!/usr/bin/env python3
"""Prepare the pinned Dell compiler locally; compile CUDA without GPU execution."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any

VERSION = "14.3.0-14ubuntu1.1"
PACKAGES = {
    "gcc-14-base": (36476, "e7e3ea10b9aee2c70184a082b1c7b3225323666141d279f875302aee4fda4a88"),
    "cpp-14-x86-64-linux-gnu": (
        11869606,
        "3ea32511f7b99122c3fdd942314f02db388575e3e6c48b8e27fdaa1908d0e3e3",
    ),
    "gcc-14-x86-64-linux-gnu": (
        23347250,
        "a6e6d3ee47dd45240524d60db6dba864d8c5caec0c59cd007c8904f0fb525d7e",
    ),
    "g++-14-x86-64-linux-gnu": (
        13367360,
        "9cf3dbb6e78f11cddf0cfe0678d9c28a9ad965bbc7d324c7f76ff6389a8a226a",
    ),
    "libgcc-14-dev": (2813282, "602702021d812b2c07ec1851764b569803d9c5c648aa4ad685c8451b53a0754a"),
    "libstdc++-14-dev": (
        2848352,
        "00a39a6f1272c06af1496156ea01cea813196a4eaed50b6d8824049232a53ab9",
    ),
}
CUDA_HOME = Path("/usr/local/cuda-12.9")
DEFAULT_ROOT = Path(
    "/home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/"
    "nucleo_native_path_20261216/cycles/c01/toolchain"
)
GLIBC_VERSION = "2.39-0ubuntu8.13"
GLIBC_SIZE = 2123998
GLIBC_SHA256 = "130349d4f3ac508d349fcd822aa7b27516c27d21996e6fd1c448bc36741c2a49"


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--max-seconds", type=int, default=600)
    parser.add_argument("--max-download-bytes", type=int, default=1_000_000_000)
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    attempt = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    receipt_dir = root / "receipts" / attempt
    receipt_dir.mkdir(parents=True, exist_ok=False)
    (receipt_dir / "toolchain.py").write_text(Path(__file__).read_text())
    prefix = root / "prefix"
    downloads = root / "downloads"
    downloads.mkdir(exist_ok=True)
    prefix.mkdir(exist_ok=True)
    build = receipt_dir / "build"
    build.mkdir()
    receipt: dict[str, Any] = {
        "schema_version": 1,
        "started_utc": attempt,
        "status": "preparing",
        "root": str(root),
        "receipt_dir": str(receipt_dir),
        "script_sha256": sha256(Path(__file__)),
        "constraints": {
            "seconds": args.max_seconds,
            "download_bytes": args.max_download_bytes,
            "gpu_execution": False,
            "system_installation": False,
        },
        "packages": [],
        "runtime_links": [],
        "commands": [],
        "cuda_arch": "sm_89",
        "host_compiler_version": VERSION,
        "previous_attempts": [
            str(path) for path in sorted((root / "receipts").glob("*/toolchain.json"))
        ],
    }

    def save() -> None:
        data = json.dumps(receipt, indent=2) + "\n"
        (receipt_dir / "toolchain.json").write_text(data)
        (root / "toolchain.json").write_text(data)

    def run(
        argv: list[str], cwd: Path = root, env: dict[str, str] | None = None, limit: int = 180
    ) -> str:
        remaining = args.max_seconds - (time.monotonic() - started)
        if remaining <= 0:
            raise TimeoutError("Compiler setup deadline reached")
        number = len(receipt["commands"]) + 1
        log = receipt_dir / f"{number:02d}.log"
        entry: dict[str, Any] = {
            "argv": argv,
            "shell_command": shlex.join(argv),
            "cwd": str(cwd),
            "environment_overrides": env or {},
            "log": str(log),
        }
        receipt["commands"].append(entry)
        save()
        print(f"[{number:02d}] {shlex.join(argv)}", flush=True)
        with log.open("w") as handle:
            result = subprocess.run(
                argv,
                cwd=cwd,
                env={**os.environ, **(env or {})},
                stdout=handle,
                stderr=subprocess.STDOUT,
                timeout=min(limit, remaining),
                check=False,
            )
        entry["returncode"] = result.returncode
        save()
        output = log.read_text()
        if result.returncode:
            raise RuntimeError(f"Command {number} failed ({result.returncode}): {output[-5000:]}")
        return output

    try:
        expected_bytes = sum(item[0] for item in PACKAGES.values()) + GLIBC_SIZE
        if expected_bytes > args.max_download_bytes:
            raise ValueError("Pinned package bytes exceed download limit")
        receipt["expected_download_bytes"] = expected_bytes
        run(
            [
                "dpkg-query",
                "-W",
                "-f=${binary:Package}\t${Version}\n",
                "libc6-dev",
                "binutils-x86-64-linux-gnu",
                "libgmp10",
                "libisl23",
                "libmpc3",
                "libmpfr6",
                "libzstd1",
                "zlib1g",
                "libgcc-s1",
                "libstdc++6",
                "libcc1-0",
            ]
        )
        run([str(CUDA_HOME / "bin/nvcc"), "--version"])
        for package, (size, expected_sha) in PACKAGES.items():
            archive = downloads / f"{package}_{VERSION}_amd64.deb"
            reused = archive.exists()
            if not reused:
                run(
                    [
                        "apt-get",
                        "-o",
                        "Acquire::Retries=0",
                        "-o",
                        "Acquire::http::Timeout=30",
                        "download",
                        f"{package}={VERSION}",
                    ],
                    cwd=downloads,
                    limit=120,
                )
            if archive.stat().st_size != size or sha256(archive) != expected_sha:
                raise RuntimeError(f"Package size/hash mismatch: {archive}")
            receipt["packages"].append(
                {
                    "name": package,
                    "version": VERSION,
                    "architecture": "amd64",
                    "bytes": size,
                    "sha256": expected_sha,
                    "archive": str(archive),
                    "reused": reused,
                    "url": f"http://security.ubuntu.com/ubuntu/pool/universe/g/gcc-14/{archive.name}",
                }
            )
            run(["dpkg-deb", "--extract", str(archive), str(prefix)])

        glibc_archive = downloads / f"libc6-dev_{GLIBC_VERSION}_amd64.deb"
        glibc_url = f"https://security.ubuntu.com/ubuntu/pool/main/g/glibc/{glibc_archive.name}"
        reused_glibc = glibc_archive.exists()
        if not reused_glibc:
            run(
                [
                    "curl",
                    "-fsSL",
                    "--connect-timeout",
                    "10",
                    "--max-time",
                    "60",
                    "--max-filesize",
                    str(GLIBC_SIZE),
                    glibc_url,
                    "-o",
                    str(glibc_archive),
                ]
            )
        if glibc_archive.stat().st_size != GLIBC_SIZE or sha256(glibc_archive) != GLIBC_SHA256:
            raise RuntimeError("Compatibility header package size/hash mismatch")
        headers = root / "glibc-headers"
        headers.mkdir(exist_ok=True)
        run(["dpkg-deb", "--extract", str(glibc_archive), str(headers)])
        receipt["packages"].append(
            {
                "name": "libc6-dev",
                "version": GLIBC_VERSION,
                "architecture": "amd64",
                "bytes": GLIBC_SIZE,
                "sha256": GLIBC_SHA256,
                "archive": str(glibc_archive),
                "reused": reused_glibc,
                "url": glibc_url,
                "use": "headers_only",
            }
        )
        metadata = downloads / "noble-security-main-Packages.xz"
        if metadata.exists():
            receipt["header_package_metadata"] = {
                "path": str(metadata),
                "sha256": sha256(metadata),
                "bytes": metadata.stat().st_size,
                "url": "https://security.ubuntu.com/ubuntu/dists/noble-security/main/binary-amd64/Packages.xz",
            }

        # GCC's development packages contain relative links into the distro runtime
        # directory. Reuse those already installed libraries through local links.
        for link in sorted((prefix / "usr/lib/gcc/x86_64-linux-gnu/14").glob("*.so")):
            if not link.is_symlink():
                continue
            destination = link.resolve()
            if destination.exists():
                receipt["runtime_links"].append(
                    {
                        "local": str(link),
                        "resolved_system": str(destination),
                        "sha256": sha256(destination),
                    }
                )
                continue
            relative = destination.relative_to(prefix)
            system_library = Path("/") / relative
            if not system_library.is_file():
                raise RuntimeError(f"Missing pre-existing runtime dependency: {system_library}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.symlink_to(system_library)
            receipt["runtime_links"].append(
                {
                    "local": str(destination),
                    "system": str(system_library),
                    "resolved_system": str(system_library.resolve()),
                    "sha256": sha256(system_library),
                }
            )

        # Use older glibc declarations with the existing host libraries, linker, and
        # kernel headers. No old glibc runtime or loader is used.
        sysroot = root / "sysroot"
        sysroot_links = [
            (sysroot / "usr/include", headers / "usr/include"),
            (sysroot / "usr/lib", Path("/usr/lib")),
            (sysroot / "usr/lib64", Path("/usr/lib64")),
            (sysroot / "lib", Path("/lib")),
            (sysroot / "lib64", Path("/lib64")),
            (headers / "usr/include/linux", Path("/usr/include/linux")),
            (headers / "usr/include/asm-generic", Path("/usr/include/asm-generic")),
            (
                headers / "usr/include/x86_64-linux-gnu/asm",
                Path("/usr/include/x86_64-linux-gnu/asm"),
            ),
        ]
        for local, target in sysroot_links:
            local.parent.mkdir(parents=True, exist_ok=True)
            if not local.is_symlink():
                local.symlink_to(target)
            if os.readlink(local) != str(target):
                raise RuntimeError(f"Unexpected sysroot link: {local}")
        receipt["header_sysroot"] = str(sysroot)
        receipt["sysroot_links"] = [
            {"local": str(local), "target": str(target)} for local, target in sysroot_links
        ]
        binary_dir = root / "bin"
        binary_dir.mkdir(exist_ok=True)
        cc = binary_dir / "gcc"
        cxx = binary_dir / "g++"
        for wrapper, compiler in (
            (cc, "x86_64-linux-gnu-gcc-14"),
            (cxx, "x86_64-linux-gnu-g++-14"),
        ):
            wrapper.write_text(
                "#!/bin/sh\nexec "
                + shlex.join(
                    [
                        str(prefix / "usr/bin" / compiler),
                        f"--sysroot={sysroot}",
                    ]
                )
                + ' "$@"\n'
            )
            wrapper.chmod(0o755)
        environment = {
            "CC": str(cc),
            "CXX": str(cxx),
            "CUDAHOSTCXX": str(cxx),
            "CUDA_HOME": str(CUDA_HOME),
            "TORCH_CUDA_ARCH_LIST": "8.9",
            "MAX_JOBS": "2",
        }
        receipt["environment"] = environment
        (root / "env.sh").write_text(
            "# Source only for the authorized cycle01 builds. No global environment changes.\n"
            + "".join(f"export {key}={shlex.quote(value)}\n" for key, value in environment.items())
            + f"export PATH={shlex.quote(str(binary_dir))}:"
            + f"{shlex.quote(str(prefix / 'usr/bin'))}:"
            + f"{shlex.quote(str(CUDA_HOME / 'bin'))}:\"$PATH\"\n"
        )
        build_env = {**environment, "CUDA_VISIBLE_DEVICES": ""}
        run([str(cxx), "--version"], env=build_env)
        run([str(cxx), "-print-search-dirs"], env=build_env)
        cc1plus = run([str(cxx), "-print-prog-name=cc1plus"], env=build_env).strip()
        run(["ldd", cc1plus], env=build_env)
        host_source = build / "toolchain_host.cc"
        host_source.write_text(
            "#include <vector>\n#include <string>\n#include <numeric>\n"
            'extern "C" int toolchain_host_probe() {\n'
            "  const std::vector<int> values{1, 2, 3};\n"
            '  const std::string label = "gcc14";\n'
            "  return std::accumulate(values.begin(), values.end(), 0) + label.size();\n}\n"
        )
        host_output = build / "libtoolchain_host.so"
        run(
            [str(cxx), "-std=c++17", "-fPIC", "--shared", str(host_source), "-o", str(host_output)],
            env=build_env,
        )
        run(
            [str(cxx), "-std=c++17", "-E", "-v", str(host_source), "-o", "/dev/null"], env=build_env
        )
        source = build / "toolchain_probe.cu"
        source.write_text(
            "#include <vector>\n#include <string>\n#include <numeric>\n"
            'extern "C" __global__ void toolchain_probe(float* x) { x[threadIdx.x] += 1.0f; }\n'
            'extern "C" int toolchain_host_probe() {\n'
            "  const std::vector<int> values{1, 2, 3};\n"
            '  const std::string label = "gcc14";\n'
            "  return std::accumulate(values.begin(), values.end(), 0) + label.size();\n}\n"
        )
        output = build / "libtoolchain_probe.so"
        run(
            [
                str(CUDA_HOME / "bin/nvcc"),
                "-ccbin",
                str(cxx),
                "-std=c++17",
                "-gencode=arch=compute_89,code=sm_89",
                "-Xcompiler=-fPIC",
                "--shared",
                str(source),
                "-o",
                str(output),
            ],
            env=build_env,
        )
        run(["ldd", str(output)], env=build_env)
        run([str(CUDA_HOME / "bin/cuobjdump"), "--list-elf", str(output)], env=build_env)
        receipt["artifacts"] = [
            {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}
            for path in (source, output, host_source, host_output, cc, cxx, root / "env.sh")
        ]
        receipt["total_cached_download_bytes"] = sum(
            path.stat().st_size for path in downloads.iterdir() if path.is_file()
        )
        receipt["status"] = "compile_link_verified_no_gpu_execution"
    except (OSError, RuntimeError, ValueError, TimeoutError, subprocess.TimeoutExpired) as exc:
        receipt["status"] = "blocked"
        receipt["error"] = str(exc)
        print(str(exc), flush=True)
    finally:
        receipt["elapsed_seconds"] = round(time.monotonic() - started, 3)
        receipt["completed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        save()
        print(
            json.dumps(
                {
                    key: receipt.get(key)
                    for key in ("status", "elapsed_seconds", "receipt_dir", "error")
                }
            ),
            flush=True,
        )
    return 0 if receipt["status"] == "compile_link_verified_no_gpu_execution" else 1


if __name__ == "__main__":
    raise SystemExit(main())
