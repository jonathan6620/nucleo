# Independent atom-layout oracle

`flat_layout.py` supplies a CPU NumPy oracle for the diffusion bridge. It preserves the original flat atom order and all declared token axes. Dense index is `24*token+slot`; mapping must be injective. Queries are contiguous32-atom windows and keys span128 flat atoms beginning48 atoms before each query block. Invalid gathers use index0 and separate FP32 physical-presence arrays. Reference-coordinate availability is never used to drop an atom.

The returned arrays are independent, contiguous, read-only copies. Each has a shape/dtype/SHA inventory. Dense/flat value conversion preserves the original dtype and bit patterns, including NaNs and signed zero. Empty tokens are representable by this general oracle, although the first native denoiser wrapper admits only unpadded crops where every token has a physical atom.

Five CPU tests passed on16December2026: scalar definitions across nine window-tail sizes, nonmonotonic/sparse slots, missing reference availability, exact value bytes/noncontiguous inputs, immutable copies and invalid-map rejection. Native_graph independently checked correspondence to every C++ gather and mask. These are layout tests, not native-kernel or model-equivalence results.

```sh
# cwd: /Users/jward/code/geneweaver-protein-dna
.venv/bin/python -B plans/full-intron-folding/nucleo_native_path_20261216/native_port/test_flat_layout.py -v
.venv/bin/ruff check --no-cache plans/full-intron-folding/nucleo_native_path_20261216/native_port/flat_layout.py plans/full-intron-folding/nucleo_native_path_20261216/native_port/test_flat_layout.py
.venv/bin/mypy --strict --cache-dir /private/tmp/flat-layout-mypy plans/full-intron-folding/nucleo_native_path_20261216/native_port/flat_layout.py plans/full-intron-folding/nucleo_native_path_20261216/native_port/test_flat_layout.py
```

The future GPU comparison must independently copy and verify the bridge's retained gathers against this oracle outside timing. No such GPU comparison has run yet.
