# Snapshot commands and resumption prerequisites

Snapshot date: 16 December 2026. Upstream Nucleo revision:
`030a0045a32b4961a38cdaddc690b4726255287a`.

Inspect the source without running an experiment:

```sh
git clone --branch native-optimization --recurse-submodules https://github.com/jonathan6620/nucleo.git
cd nucleo
python3 optimization/verify_snapshot.py
```

Working directory: repository root. Input: `optimization/SOURCE_MANIFEST.json`.
Output: a count of verified source files on stdout; no generated files or GPU
work. This checks archived bytes and Python syntax only, not CUDA correctness.

The current scripts are a preserved study snapshot. There is intentionally no
single launch command claiming to install an accelerated backend. To resume:

1. Obtain an explicit resume instruction, then read `PROGRESS.md` and the specific
   cycle's `COMPARE.md` / implementation note. Do not auto-run historical commands.
2. Restore and verify required artifacts from `ARTIFACTS.md`. Inspect the selected
   script's paths, CLI, source pins and study-local imports. Use its frozen uv
   lock and historical receipt; do not silently update dependencies or pins.
3. Review/register a new attempt in the original audit workflow, preserving
   existing failures and the original gates. Record exact cwd, command, manifest,
   source/config/input hashes and unique output directory in that attempt.
4. Under the single GPU-cycle lock, check available memory and run the smallest
   admitted equivalence/control panel. Stop at failed controls. Time only after
   acceptance, with resident memory and matched production caching.

See the ordered plan for C19 original observation controls, C20 original-only
replay and the compiled-but-untested C21 sigmoid repair. The PAUSED markers are
intentional and should remain until a future authorized resumption.
