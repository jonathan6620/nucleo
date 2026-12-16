# Cycle 01 isolated Dell compiler

Verified on `dell-xps` on 2026-12-16: native C++, CUDA `sm_89`, and a
`torch.utils.cpp_extension.CUDAExtension` all compile and link. The extension
library was not imported and no GPU kernel or benchmark was run. Setup used
57,718,992 downloaded bytes including package metadata, within the 1 GB limit.

## Use the verified environment

On `dell-xps`, from any working directory:

```sh
source /home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216/cycles/c01/toolchain/env.sh
```

The environment exports:

| Variable | Value |
| --- | --- |
| `CC` | `<toolchain>/bin/gcc` |
| `CXX` | `<toolchain>/bin/g++` |
| `CUDAHOSTCXX` | `<toolchain>/bin/g++` |
| `CUDA_HOME` | `/usr/local/cuda-12.9` |
| `TORCH_CUDA_ARCH_LIST` | `8.9` |
| `MAX_JOBS` | `2` |

Here `<toolchain>` is the directory containing `env.sh`. Its `bin`,
`prefix/usr/bin`, and the CUDA `bin` directory are prepended to `PATH`.
No `GCC_EXEC_PREFIX`, include-path variable, linker variable, or additional
compiler flag is needed. Use these wrappers with both nvcc and Torch builds.
The environment does not choose a Torch extension cache location; callers
should keep their build outputs in the authorized study directory.

Each wrapper executes the extracted GCC 14 compiler with
`--sysroot=<toolchain>/sysroot`. That sysroot selects the pinned glibc 2.39
headers and reuses the installed system libraries, loader, linker, and kernel
headers through local symlinks. The C++ standard library headers come from
GCC 14. The old glibc runtime is not used. This arrangement is specific to the
recorded Dell host, rather than a portable standalone operating-system sysroot.

## Pins and scope

- GCC, G++, their development headers, and supporting compiler packages:
  `14.3.0-14ubuntu1.1`, six Ubuntu Resolute packages, 54,282,326 bytes.
- Compatibility headers: Ubuntu Noble `libc6-dev=2.39-0ubuntu8.13`,
  2,123,998 bytes. The version and SHA256 were read from the
  [official Noble security package index](https://security.ubuntu.com/ubuntu/dists/noble-security/main/binary-amd64/Packages.xz)
  on 2026-12-16. The downloaded index is retained and hashed.
- Existing CUDA compiler: `/usr/local/cuda-12.9/bin/nvcc`, version `12.9.86`.
- Existing Python environment: study `dell_xps/.venv`, Python 3.12,
  PyTorch `2.8.0+cu128`. The Torch builder reports the CUDA 12.9 versus 12.8
  minor build-version mismatch. Build success does not establish runtime or
  numerical equivalence; those checks belong to the subsequent cycle work.

[toolchain.json](toolchain.json) records every package version, URL, byte
count, SHA256, runtime-library hash, environment setting, build command,
compiler output, and artifact hash. All downloads, extracted files, wrappers,
and receipts are beneath the isolated remote `toolchain` directory. No system
packages, existing virtual environment, NVIDIA headers, or Nucleo sources were
modified. Neither an unsupported-compiler override nor a math-header
suppression was used.

## Verification and retained failure

The initial attempt at `20261216T141945Z` installed the local compiler but
failed its CUDA compilation because host glibc 2.43 declarations of
`cospi`, `sinpi`, `rsqrt`, and their float variants conflicted with CUDA 12.9
exception specifications. The isolated glibc 2.39 headers resolved that
specific mismatch. The failed receipt and its script are retained.

Remote evidence, relative to `<toolchain>`:

| Evidence | Path |
| --- | --- |
| Original failure | `receipts/20261216T141945Z/19.log` |
| Successful setup and exact commands | `receipts/20261216T142334Z/toolchain.json` |
| C++ shared-library compilation | `receipts/20261216T142334Z/15.log` |
| Compiler include search order | `receipts/20261216T142334Z/16.log` |
| CUDA shared-library compilation | `receipts/20261216T142334Z/17.log` |
| Host runtime link resolution | `receipts/20261216T142334Z/18.log` |
| Embedded `sm_89` cubins | `receipts/20261216T142334Z/19.log` |
| Torch extension compile/link receipt | `receipts/20261216T142334Z/torch_probe/receipt.json` |
| Torch compiler and linker commands | `receipts/20261216T142334Z/torch_probe/build.log` |

The native/CUDA verification completed at 14:23:38 UTC; the Torch build
completed around 14:25:08 UTC in 4.68 seconds. Setup inspection began at
14:16:55 UTC, within the 15-minute setup bound. Both validations set
`CUDA_VISIBLE_DEVICES` to an empty value for the build process. The Torch log's
"No CUDA runtime is found" message accompanies that hidden-device build;
compilation and linking against the installed CUDA and Torch libraries passed.

## Command log

The recorded setup command, working directory `/home/jward` on `dell-xps`:

```sh
python3 /home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216/cycles/c01/toolchain/toolchain.py --max-seconds 360
```

Inputs are the pinned packages in [toolchain.py](toolchain.py), existing CUDA
12.9, and the host runtime libraries captured in the receipt. Outputs are the
local compiler prefix, compatibility headers/sysroot, wrappers, `env.sh`, and
timestamped build receipts. Downloaded packages are reused only after size and
SHA256 verification. Do not rerun setup while another process is building
with this prefix: extraction can replace compiler files. The current verified
environment can be used directly without rerunning setup.

Exact CUDA probe command after sourcing `env.sh`; working directory
`<toolchain>/receipts/20261216T142334Z/build`:

```sh
CUDA_VISIBLE_DEVICES='' /usr/local/cuda-12.9/bin/nvcc \
  -ccbin "$CXX" -std=c++17 -gencode=arch=compute_89,code=sm_89 \
  -Xcompiler=-fPIC --shared toolchain_probe.cu -o libtoolchain_probe.so
```

Exact Torch verification invocation, working directory `/home/jward`:

```sh
source /home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216/cycles/c01/toolchain/env.sh
/home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216/dell_xps/.venv/bin/python \
  /home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216/cycles/c01/toolchain/receipts/20261216T142334Z/torch_check.py
```

This compiles the receipt's two small sources through `CUDAExtension` and
`BuildExtension`, with a 180-second timeout, and records output hashes without
loading the resulting shared library.

Local code validation, working directory `/Users/jward/code/geneweaver-protein-dna`:

```sh
.venv/bin/ruff check --no-cache plans/full-intron-folding/nucleo_native_path_20261216/cycles/c01/toolchain.py
.venv/bin/mypy --cache-dir /private/tmp/c01-mypy-cache plans/full-intron-folding/nucleo_native_path_20261216/cycles/c01/toolchain.py
```

Both checks passed. No new dependencies or Make targets were added.

## Native stack library

A subsequent CPU compile with the final read-only memory counters completed
on 2026-12-16 at 14:36:24 UTC in 84.881 seconds.
[stack_stage.so](stack_stage.so) is 6,651,376 bytes, SHA256
`ee0c176bfa90e175581b108f3fb452983c1dc53d53705fb6681600fed8d75b4c`.
Its eleven exported host symbols are the `native_stack_*` API; all other host
symbols are hidden by compiler flags and a linker version script. Linked
libraries resolve, and the binary contains `sm_89` cubins. It was not imported
or executed during this build task.

Pinned upstream sources were archived with `git archive`, transferred with
checksum-aware resumable rsync, verified by byte count and SHA256, and extracted
inside Dell C01:

| Source | Commit | Extracted directory |
| --- | --- | --- |
| Nucleo | `030a0045a32b4961a38cdaddc690b4726255287a` | `nucleo_source/` |
| colabfold-cuda | `65305ff4581d8ce48e159741ff84da24a31ff04d` | `native_source/` |
| cpp submodule | `91cd02173fc13bca227ce3a5d749396fd86a508b` | `native_source/cpp/` |

The three original archives and their manifest remain in Dell C01
`source_archives/`; their total size is 92,687,528 bytes.
[build.json](build.json) embeds the source manifest with archive hashes and
exact archive commands. The compiled cycle source `stack_stage.cu` has SHA256
`4c317571e9b8d2fd702c70b38ddc10096f69e8a7f07225eaac3b1d665c6e33a0`.
It is compiled together with the pinned `native_source/af3/src/fp8pair.cu`.

Exact build invocation, working directory `/home/jward` on `dell-xps`:

```sh
bash /home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216/cycles/c01/compile.sh
```

[compile.sh](compile.sh) sources the verified compiler environment and writes
a timestamped receipt. The nvcc command uses `-O1`, C++17, `sm_89`, a per-thread
default stream, position-independent code, hidden non-API symbols,
`--no-undefined`, and cuBLAS/cuBLASLt/dl. It uses the upstream `LF_SM_SMEM`
definition without overriding it. The exact compiler argv and environment
are recorded in [build.json](build.json).

The complete receipt directory
[build_receipts/20261216T143459Z](build_receipts/20261216T143459Z) is recovered
locally with the shared library. It contains the compile log, exported-symbol,
runtime-link, and cubin checks, source pins, output hash, and the executed
compile script. Local recovery verified the shared library's size and SHA256
and confirmed that the local stack source still matches the compiled source.
The original build is retained under
[build_receipts/20261216T143043Z](build_receipts/20261216T143043Z), with binary
SHA256 `e12599b5fa7a4723c3de98c22c6dd1444a51053f20e55a3c1b1ac267212950a8`.
Both receipts include the exact wrapper source matching their recorded input
hash. The final build adds the three read-only diagnostics
`native_stack_memory_generation`, `native_stack_scratch_releases`, and
`native_stack_vmm_inactive` using unchanged compiler and kernel options.
Runtime correctness and performance remain the responsibility of the cycle's
subsequent GPU tests.


## Matching Python headers and original fused LayerNorm

The first audited reference build failed before measurements because the host
interpreter had no Python development headers. A separate repair completed on
2026-12-16 at 14:45:19 UTC. It adds the exact installed package revision
`libpython3.12-dev=3.12.3-1ubuntu0.17` under `headers/prefix/`, including
`Python.h` and the multiarch `pyconfig.h`. The package is 5,683,746 bytes,
SHA256 `c123ddab7763e45199e21b4ac8545e705f20a0315b9ada4c236b52fb088c4e16`,
from the [official 2026-11-01 Ubuntu snapshot](https://snapshot.ubuntu.com/ubuntu/20261101T000000Z/pool/main/p/python3.12/libpython3.12-dev_3.12.3-1ubuntu0.17_amd64.deb).
No package was installed system-wide. The existing compiler environment,
compiler manifest, Python environment, and original Nucleo kernels were unchanged.

On Dell, source the additional environment after `toolchain/env.sh`:

```sh
source /home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216/cycles/c01/headers/env.sh
export NUCLEO_KERNEL_CACHE=/home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216/cycles/c01/headers/kernel_cache
```

[headers/env.sh](headers/env.sh) adds only the isolated Python header directories
to `CPATH`; it does not change GPU visibility. The cache command reuses the
verified original extension in `2.8.0_cu128_12.8_sm89/`.

The original, unmodified `torch_ext_compile.py` compiled and imported
`fast_layer_norm_cuda_v2` with explicit `capabilities=[(8, 9)]`, using its
original source files and flags. No extension function or GPU kernel was run.
The verified shared library is 914,064 bytes, SHA256
`f1268e721520fced5c7353ba7c8f23649fa5ecf8eba6e97ece1ccfe5a8e6ca75`.
The repair script took 77.663 seconds; discovery plus repair finished within
the ten-minute bound. Downloads, including retained discovery metadata, total
9,119,902 bytes, below the 200 MB bound.

[headers.json](headers.json) records package and source hashes, interpreter
version, unchanged compiler pins, exact commands, output hash, and remote
receipt paths. [toolchain_headers.py](toolchain_headers.py) is the frozen
reproduction script; Ruff and mypy passed. The full compile log and executed
script remain under Dell `headers/receipts/20261216T144402Z/`.

Exact repair invocation, working directory `/home/jward` on Dell:

```sh
source /home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216/cycles/c01/toolchain/env.sh
/home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216/cycles/c01/.venv/bin/python \
  /home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216/cycles/c01/toolchain_headers.py \
  --cycle /home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216/cycles/c01 \
  --max-seconds 240
```
