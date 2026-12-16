# Original runner feature and RNG bundle

Prepared and CPU serialization-tested 16 December 2026. All six synthetic tests
passed on Dell; CUDA remained uninitialized. No real feature capture,
prediction or GPU allocation was performed. [feature_bundle.py](feature_bundle.py) is a prerequisite for the
original-runner comparisons in [EXECUTION.md](EXECUTION.md), not evidence that a
complete forward fits or that a native denoiser is equivalent.

## Boundary and API

Capture immediately before the original `runner.predict(data)` call, after the
original target reseeding, data-loader/conditioning work and
`runner.update_model_configs(new_configs)`. Do not reseed, regenerate features,
enter a surrounding autocast/inference-mode context, or run a forward between
this boundary and capture. The runner must already be initialized on CUDA, in
eval mode without dropout, compilation, forward hooks or instance adapters.
The helper neither installs a wrapper nor calls `predict`, `forward`, `.to()` or
`.cuda()`.

```python
from pathlib import Path
from feature_bundle import capture_runner_inputs, load_for_original_replay

# Original runner, original CPU data, after per-target configuration update:
capture_runner_inputs(runner, data, Path("new_immutable_bundle"))

# A later audited replay; pin manifest.json in the independent run manifest.
# Use a fresh load for every arm because original transfer/forward mutate data.
replay_data = load_for_original_replay(
    runner,
    Path("new_immutable_bundle"),
    expected_manifest_sha256=FROZEN_MANIFEST_SHA256,
)
prediction = runner.predict(replay_data)
```

The example's final line is the caller's prediction, not part of the helper.
There is no standalone capture CLI: constructing the original runner and
performing its original featurization belong to the next audited wrapper.
Output directories must not exist. A successful capture publishes `features.pt`
and `manifest.json`; a failed capture may leave an incomplete directory, which
must not be reused. Schema `nucleo_original_feature_bundle_v2` deliberately
rejects the earlier, unexecuted feature-only format.

The complete plain `data` dictionary is serialized, including count tensors,
`entity_poly_type`, sample metadata and `input_feature_dict`. The pinned dataset
adds these fields in `infer_data_pipeline_rna.py:229–277`; original
`predict_rna.py:501–521` passes the whole dictionary through the mutating
`to_device` helper before selecting `input_feature_dict`. Omitting the other
fields would change those transfers. AtomArray/dumper inputs outside `data` are
not captured: this is the `predict` boundary, not a complete dataset/dumper
archive.

## Preserved identity and failure conditions

The inventory records dictionary order, list/tuple distinction, exact scalar
types/values (including signed zero), repeated object references, and every
CPU tensor's dtype, shape, strides, offset, logical bytes and complete storage
bytes. Storage groups use StorageImpl identity, so separate empty storages are
not merged by their common zero pointer. Torch serialization preserves tensor
storage sharing and offsets; the loader checks the complete structural
inventory before returning. It does not reconstruct tensors, cast features or
improve the original transfer's treatment of aliases/lists. Autograd view
history is outside this no-grad input contract. Sparse/quantized/nested,
requires-grad, pinned, lazy conjugate/negative, subclassed tensors, custom
containers, cycles and non-finite scalar values are rejected. Tensor NaN bit
patterns are retained without a new numerical filter. Unsupported serialization
cases fail without a success manifest.

The source guard pins the runner and model and all 107 `.py/.cpp/.cu/.h` source
files comprising `nucleo/` plus `runner/predict_rna.py` at the original revision
in [EXECUTION.md](EXECUTION.md). It hashes the exact checkpoint file. Both fully
resolved configurations are stored separately, with hashes and their object
alias relationship: `update_model_configs()` changes only `model.configs`
(`predict_rna.py:673–674`). Cached model recycle, seed, cache/fusion, dimensions
and batch settings, scheduler constants, diffusion scale and parameter
shape/dtype/device metadata are also bound. No parameter values are copied to
CPU or modified. These checks do not prove that a caller has kept in-memory
weight values identical to the checkpoint; use an untouched original runner
and retain the independent checkpoint-loading evidence.

Replay compares Python, Torch, NumPy, SciPy, Triton and four CuEq distribution
versions, CUDA/cuDNN/device identity, TF32/reduction/determinism/autocast-cache
settings and relevant Nucleo/CuEq/Triton/CUDA allocator environment variables.
This does not replace independent wheel/native-extension binary pins in the
run manifest. Paths in resolved configs and relevant environment variables are
part of the identity; relocate inputs before capture and retain that derived
input's provenance, rather than editing a bundle afterward.

RNG is captured at helper entry after runner initialization: Python global,
NumPy global MT19937, Torch CPU and all visible CUDA generators. Capture checks
that serialization did not advance them. Loading checks manifest SHA, helper,
source, configurations, environment, checkpoint, payload and data before RNG
restoration. It validates RNG states with private CPU generators, assigns all
global states last, verifies the result and rolls back the previous states if
an assignment fails. It never reseeds. A rollback failure is fatal for that
process. Concurrent mutations/RNG draws are unsupported. The next operation
must be the declared original prediction; later native adapters need their own
audited boundary rather than bypassing these original-runner checks.

## CPU serialization test

[test_feature_bundle.py](test_feature_bundle.py) is a synthetic serialization
test. It mocks runner/source/checkpoint/environment identity only in the test,
uses actual CPU Torch tensors plus a CPU-backed fake CUDA RNG, and verifies
noncontiguous storage views, repeated tensor/container objects, independent
empty storages, scalar/container discrimination, manifest/config/environment
rejection, payload-inventory rejection and rollback after an injected partial
RNG assignment. It also verifies that capture itself leaves RNG unchanged.
It does not establish real CUDA RNG restoration, original-runner identity,
actual target feature compatibility or forward equivalence.

The authorized Dell CPU slot ran this test through a bounded controller under
`dell_xps/gpu_cycle.lock`; all six tests passed in 0.027 s (3.350 s for the
controller including idle checks). The GPU had no compute processes before or
after, CUDA initialization remained false, and checked C03 environment files
were unchanged. The immutable [receipt](feature_bundle_checks/20261216T182723Z/attempt01/run.json),
[test log](feature_bundle_checks/20261216T182723Z/attempt01/tests.stderr.log) and
[runtime environment](feature_bundle_checks/20261216T182723Z/attempt01/runtime_environment.json)
retain the exact source snapshots and command. Eight receipt-listed artifacts
were recovered and verified by byte count and SHA256. The shared lock was
released at 18:27:26.861 UTC. This is serialization evidence only.

Equivalent test command (use a new authorized CPU slot for another run):

```sh
# cwd: /home/jward/code/geneweaver-protein-dna
CUDA_VISIBLE_DEVICES='' \
  plans/full-intron-folding/nucleo_native_path_20261216/cycles/c03/.venv/bin/python \
  plans/full-intron-folding/nucleo_native_path_20261216/native_port/test_feature_bundle.py -v
```

Local preparation used Ruff lint/format, strict mypy and source/AST checks,
without importing Torch. An audited real-feature round trip and real CUDA RNG
replay control remain required before denoiser/full-forward
comparisons. No benchmark, memory, or numerical gate is weakened by this helper.

## Bounded logical hashing revision

After the first passing CPU test, logical tensor hashes were changed to stream8MiB byte-view chunks, matching the already bounded storage hashing. This avoids making an additional4.13GB byte string for the actual contiguous CP11 bond matrix. Dtype, layout, inventory schema and digest definition are unchanged. Noncontiguous logical views still use the existing contiguous-copy path. The first attempt retains its original helper; the revised helper needs a separate CPU regression receipt before real capture.


The revised chunked-hash helper (SHA3489a0c9b787ab1049b1e783bf51b51571987e4c15394a7546fd31b87cd303c5) subsequently passed all six CPU regression tests during capture_env/attempts/preflight03, before the full52-field CPU feature reconstruction. This supersedes the earlier pending-regression note; it does not establish real CUDA RNG replay.
