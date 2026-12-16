# Cycle 01 native stack candidate

Prepared 2026-12-16. `stack_stage.cu` wraps the existing six-stage native block
sequence in an ordered C++ loop. All named block parameters load and upload once;
each `native_stack_run` dispatches a contiguous range in one C call. The original
`../../native_stage.cu` and upstream kernels remain unchanged.

This is an execution candidate. Cycle 01 may use one or two copies of the saved
trained first block, at 128 and 256 tokens. Those repetitions test parameter
mapping, range composition, host dispatch and graph execution. **They do not
validate a distinct 48-layer trained stack, a complete model, structure accuracy,
or full-model performance.** The interface also accepts actual distinct block
state dictionaries in their checkpoint order for a later controlled test.

## Parameter export

`export_stack.py` accepts a sequence of actual `state_dict` mappings:

```python
receipt = export_stack(
    [capture["state_dict"], capture["state_dict"]],
    output_directory,                         # must not already exist
    prefixes=["blocks.000", "blocks.001"],  # optional; these are the defaults
    source_labels=["saved first block, copy 0", "saved first block, copy 1"],
    execution_test=True,
)
```

Supply `[block.state_dict() for block in actual_blocks]` and matching checkpoint
labels to export distinct blocks. The exporter does not discover checkpoints,
initialize missing parameters, duplicate a supplied block implicitly, or infer
checkpoint identity from a study pin. Only the explicit input list determines
which blocks exist and their order. Equal parameter hashes require
`execution_test=True`. One-block replay must also use that flag in this cycle.

The exporter verifies all 57 source keys and exact shapes for `c_z=128`,
`c_s=384`, pair attention `(heads=4, dimension=32)` and single attention
`(heads=16, dimension=24)`. It rejects missing/extra keys, unsupported dtypes,
wrong shapes and non-finite parameters. FP32, FP16 and BF16 are accepted;
FP16/BF16 widen exactly to FP32. FP64 is rejected because conversion could lose
parameter values. The original dictionary and tensors are checked again after
mapping for changes.

Each block uses the unchanged `export_block.py` implementation, pinned by SHA256
`106d83521db5d1d4f2f4c44f9e9b1c52ed89d85f6cd56f1e85cc063004a177e0`.
The exporter first looks for a sibling `export_block.py`, allowing a verified copy
to be staged remotely, then falls back to `../../export_block.py`. It preserves
the established incoming-triangle interchange, interleaved projection/gate
layout, attention transposes and transition concatenations. Composition changes
only index prefixes and offsets; each block's `model.bin` bytes remain unchanged.

The reserved output directory contains:

| File | Meaning |
| --- | --- |
| `model.bin` | Concatenated native FP32 block bytes; 3,070,848 elements per block |
| `model.idx` | 51 tensors and six metadata entries per block, under unique prefixes |
| `stack.json` | Final completion marker, ordered `prefixes`, source/export hashes, shapes, dtypes, labels, duplicate groups and execution scope |

The source-state digest hashes sorted key names, shapes and their exact
little-endian FP32 values, detecting equal values across allowed storage dtypes.
The manifest separately records source dtypes. Its source pins describe the
study's reference implementation/checkpoint; the supplied dictionaries' actual
provenance is in their labels and hashes. Verify recovered file hashes from
`stack.json` before loading a copied export. The C++ loader independently verifies
the entire native tensor/metadata schema, contiguous offsets and binary size; it
does not implement SHA256 or parse JSON.

No output is overwritten. A failure may leave an incomplete reserved directory;
choose a new output path for a retry. A valid `stack.json` with `complete=true`
is written only after export checks succeed.

CLI example, working directory this `c01/` directory, input the saved capture
`../../export/capture.pt`, output a fresh `weights-replay2/` directory:

```bash
python export_stack.py \
  --state ../../export/capture.pt \
  --state ../../export/capture.pt \
  --execution-test \
  --output weights-replay2
```

Use the existing study Python environment containing PyTorch and NumPy. This
candidate introduces no dependency installation or GPU work during export when
the supplied dictionaries are already on CPU. CLI loading uses `weights_only=True`.

## C ABI version 1

```c
int native_stack_abi_version(void);                         /* 1 */
int native_stack_configure(int mask_all_ones, double short_pair_times);
int native_stack_init(const char *directory,
                      const char *const *prefixes,
                      int block_count, void *stream);
int native_stack_run(void *z, void *s,
                     const void *pair_mask, const void *seq_mask,
                     int n, int first, int count,
                     int fast, int tf32, void *stream);
const char *native_stack_last_error(void);
int native_stack_block_count(void);
size_t native_stack_scratch_bytes(void);
uint64_t native_stack_memory_generation(void);
uint64_t native_stack_scratch_releases(void);
int native_stack_vmm_inactive(void);
int native_stack_short_pair(int n);
```

`native_stack_init` copies the prefix strings and loads the complete combined
export once. Pass the `stack.json` `prefixes` array in exactly its recorded order.
It binds the stack to the current CUDA device. Initialization, uploads, cold
weight conversions and allocation belong outside capture and measured timing.
The instance and its cached weights/scratch live until process exit; a second
initialization is rejected. Use a new process to load a different export.

`native_stack_run` updates `z` and `s` in place for `[first, first + count)`;
`count` must be positive. Shapes and pointer storage are:

| Pointer | Shape | FP32 control (`fast=0, tf32=0`) | Existing mixed mode (`fast=1, tf32=1`) |
| --- | --- | --- | --- |
| `z` | `[n,n,128]` | FP32 | BF16 |
| `s` | `[n,384]` | FP32 | FP32 |
| `pair_mask` | `[n,n]` | FP32 | FP32 |
| `seq_mask` | `[n]` | FP32 | FP32 |

All four buffers must be contiguous CUDA allocations on the initialized device.
The API cannot discover pointer shapes, lengths or dtypes. It checks non-null
pointers, flags, range bounds and current device; `1 <= n <= 46340` keeps the
native integer pair indexing in range, without promising memory capacity.
The established mixed path uses FP16 internal intermediates and BF16 pair
storage. FP8 remains disabled in all modes. Other Boolean `fast/tf32`
combinations are accepted for explicit diagnostics and are separate precision
panels, not substitutes for the FP32 control.

Optional `native_stack_configure` must precede initialization. Defaults are
`mask_all_ones=0`, `short_pair_times=18`. Setting `mask_all_ones=1` promises that
the passed masks contain only real, unmasked tokens; it enables the established
fast attention policy without reading device masks on the host. The cycle's
all-ones masks permit `(1,18)` to match the baseline.

The stream argument is the actual CUDA stream handle. For the build below,
`nullptr` denotes the per-thread default. When passing PyTorch's legacy default
stream (whose reported integer handle is zero), pass CUDA's explicit legacy
handle `1`, as the original harness does; otherwise pass the reported handle.
Do not silently assume both default-stream conventions are the same.

The wrapper serializes host dispatch using a mutex. GPU scratch is shared:
callers must serialize native execution and graph replays, and supply stream
dependencies or completion before switching streams. There is no hidden event,
host synchronization or device allocation in the wrapper's run path. Upstream
stages retain their lazy allocations, so warm every prefix, shape and precision
on the intended stream before capture/timing. Capture and replay must keep
buffers alive and preserve this exclusive scratch-use contract.

Two calls `(first=0,count=1)` then `(first=1,count=1)` must be compared against
one call `(first=0,count=2)` using identical reset inputs, weights, flags and
stream. This isolates the change in C/Python dispatch count. Graph capture is a
separate comparison using the same loaded parameters and warmed operations.

Initialization/configuration/run return `0` on success; negative results are
`-1` invalid arguments, `-2` malformed export, `-3` lifecycle/device mismatch,
`-4` wrapper CUDA/cuBLAS failure, or `-5` a caught C++ exception. Read
`native_stack_last_error()` on the same host thread immediately after failure.
The short-pair query returns `0` or `1`, with a negative value on invalid use.
Successful dispatch is asynchronous; caller synchronization detects later GPU
failures. Upstream error macros retain their process-exit behavior, so an
isolated worker process remains appropriate for native validation.

The three residency diagnostics take the same host mutex as the scratch-byte
query and perform no allocation, device query or synchronization. They expose:

- `native_stack_memory_generation`: upstream `MEM_GEN`, an unsigned 64-bit
  generation counter advanced by its tracked allocation/release changes.
- `native_stack_scratch_releases`: upstream `SCRATCH_RELEASES`, an unsigned
  64-bit scratch give-back counter, including reuse at an unchanged address.
- `native_stack_vmm_inactive`: `1` exactly when `SCRATCH_DIRECT` is false and
  `pages::BUFS`, `pages::IDLE` and `pages::KEPT` are all empty; otherwise `0`.

Record these around warmed execution alongside scratch bytes and the residency
trace. They describe this native allocator's tracked state, not every allocation
in the process. They are valid before initialization as well as after it and do
not report asynchronous GPU completion.

For `ctypes`, initialize `native_stack_init.argtypes` as
`[c_char_p, POINTER(c_char_p), c_int, c_void_p]`; the run signature is
`[c_void_p] * 4 + [c_int] * 5 + [c_void_p]`. Their return type is `c_int`.
Use `c_size_t` for scratch bytes, `c_uint64` for both allocator counters,
`c_int` for VMM inactivity, and `c_char_p` for the error string. All three new
diagnostic queries take no arguments (`argtypes=[]`).

## Pinned build recipe

Upstream revisions, matching the study manifest:

- colabfold-cuda: `65305ff4581d8ce48e159741ff84da24a31ff04d`
- cpp submodule: `91cd02173fc13bca227ce3a5d749396fd86a508b`
- Nucleo: `030a0045a32b4961a38cdaddc690b4726255287a`

Build from this directory on the controlled CUDA compiler host. The local
read-only review checkout below has those revisions. Set `STACK_NATIVE_SOURCE`
to the corresponding verified checkout on the compiler host. A fresh build
directory keeps every produced shared object immutable.

```bash
STACK_NATIVE_SOURCE=/private/tmp/nucleo-cuda-review-20261216/colabfold-cuda
STACK_BUILD_DIR="$(mktemp -d /tmp/c01-native-stack.XXXXXX)"
nvcc -O1 -std=c++17 --shared \
  -Xcompiler=-fPIC,-fvisibility=hidden,-fvisibility-inlines-hidden \
  --default-stream per-thread -arch=sm_89 \
  -I"$STACK_NATIVE_SOURCE/af3/src" \
  stack_stage.cu "$STACK_NATIVE_SOURCE/af3/src/fp8pair.cu" \
  -Xlinker=--no-undefined -lcublas -lcublasLt -ldl \
  -o "$STACK_BUILD_DIR/stack_stage.so"
```

Use the same compiler and flags for matched baseline/candidate comparisons.
The cycle's Dell target is Ada (`sm_89`). Do not define `LF_SM_SMEM` manually:
the pinned `flash.cuh` defines it from `__CUDA_ARCH__`, using 102400 bytes per
SM for Ada and reserving 1024 bytes per block when computing occupancy. A
different approved target needs its matching architecture flag for both builds.
`fp8pair.cu` is needed to resolve native launcher references even though execution
disables FP8. Keep the shared object separate from `native_stage.so` and hide
non-API symbols: upstream inline globals and derived-weight caches must not bind
to the baseline's symbols when both libraries are loaded in one process.
`LN_VEC_MIN_K=2` retains the existing wrapper's layer-normalization setting.

No GPU correctness, performance or graph result is asserted by this file. The
main cycle runner owns controlled CUDA compilation, execution and result records.
