# Nucleo changes for ColabFold C++ PR 24

These patches reproduce the review of [ramithuh’s C++ PR #24](https://github.com/sokrypton/colabfold-cpp/pull/24)
at `228bd85`. [CUDA PR #47](https://github.com/sokrypton/colabfold-cuda/pull/47)
now pins the rebased C++ commit `4f98b39`. It includes its own template
refusal and dialect changes. Use that pin directly for the
[rebased CUDA build](../colabfold-cuda-47/RUNBOOK.md#reproduce-the-native-branch).
The [project’s contribution instructions](https://github.com/sokrypton/colabfold-cpp/blob/0cd0bc49f5ee054e1e1a264f2147a5c546c0c096/README.md#working-on-it-from-a-port)
put the C++ merge first. The only unresolved path in my CUDA trial merge was the
`cpp` submodule. Its author can refresh that pin once the shared code lands.
[REVIEW.md](REVIEW.md) matches the [review posted on PR 24](https://github.com/sokrypton/colabfold-cpp/pull/24#issuecomment-7984134248).

## Refresh for the native CUDA tests on 2026-12-23

The [CUDA test package](../colabfold-cuda-47/) uses C++ main
`372897ae936cc2afc84e55b816b739db752e8dc5`. Use the integrated recipe
below with that `tip`, intermediate tree `ed979ecf6a11540f91eee215539658533a8d1df1`,
patch 01 and [the refreshed patch 02](02-reconcile-with-372897a.patch).
The expected final tree is `cb1d5850eaf5ad1e13398606572c81b8dfc9827f`.
Use one version of patch 02 per checkout.

Append `372897a` as the fifth argument to `verify.sh` below to check this
revision. The default still reproduces the earlier review. The refresh
passed 87 Python tests with six optional skips and all 11 C++ programs.
Of the 168 feature checks, 165 exports matched byte for byte and three
refusals matched, including RoseTTAFold3's new refusal. The 361 synthetic
records and the comparison of 4,350 mapping lines also passed.

## Changes

1. [Reject unsupported templates before remote search](01-reject-templates-before-search.patch)
   applies directly to the PR head. It moves the check ahead of MMseqs2 submission,
   tests three refusal paths with a local curl stub, and lets the test suite use
   `LOCALFOLD_TEST_CCD`. The original head fails the stubbed test with HTTP 400.
2. [Reconcile the PR with current C++ main](02-reconcile-with-main.patch) separates
   Nucleo’s per-chain key from Helico’s grouping, keeps the new terminal-atom logic,
   and preserves the PR’s 447-column conversion and MSA conventions. The 449-column
   setting inherited from Protenix‑2 would otherwise reject the converter’s bundle.
   The updated tests check this and the current Protenix‑2, Mol‑1 and OpenDDE row counts.

## Apply in a fresh checkout

Start in this directory. These commands leave the changes staged in an isolated
checkout. They do not commit, push or change the source checkout.

```bash
set -eu
patches=$PWD
scratch=$(mktemp -d)
git clone --no-checkout https://github.com/sokrypton/colabfold-cpp.git "$scratch/cpp"
cd "$scratch/cpp"
pr=228bd85fe01a8f751d4ce1b9e4410210f4f0d898
tip=0cd0bc49f5ee054e1e1a264f2147a5c546c0c096
git fetch origin "$pr"
test "$(git rev-parse FETCH_HEAD)" = "$pr"
git switch --detach "$pr"
git apply --index "$patches/01-reject-templates-before-search.patch"
git diff --cached --check
```

For the integrated version, run the next block from the same shell. It creates
another worktree at the unchanged PR head. The `-Xours` merge supplies a known
intermediate tree for patch 02. The intermediate result alone loses upstream changes.
The tree checks prevent applying this recipe to an unreviewed merge.

```bash
git worktree add --detach "$scratch/integrated" "$pr"
cd "$scratch/integrated"
git merge --no-commit --no-ff -Xours "$tip"
test "$(git write-tree)" = bd5c9a39f8ecdcd7142a82e69931beacce37dfdf
git apply --index "$patches/01-reject-templates-before-search.patch"
git apply --index "$patches/02-reconcile-with-main.patch"
git diff --cached --check
test "$(git write-tree)" = 6e37a9c6faeb3b0a0ff9ebb31502792654abe17a
```

## CPU validation on 2026-12-22

| Check | Result |
| --- | --- |
| Patch 01 against the original PR | All 17 Nucleo tests passed |
| Both patches against the integrated tree | 80 Python tests passed, including the same 17. Six optional tests skipped without the [annotated matrix](https://github.com/sokrypton/colabfold-jax/pull/41) |
| Native tests | All 11 C++ programs listed in `verify.sh` passed. The standalone host translation unit compiled |
| [14 CUDA example jobs](https://github.com/sokrypton/colabfold-cuda/tree/84f860274bba51ec2e4bd62cd8fbed246cddbf25/fixtures/af3-jobs) across 12 families | 166 feature exports matched byte for byte. Helico and Nucleo gave the same two expected refusals on `alphafold_input.json` |
| [Synthetic converter fixture](https://github.com/ramithuh/colabfold-js/blob/3592e6a3b31991e9430c6649957161e797c5312d/tools/convert_nucleo_blob_test.py) | 361 records. All 4,350 original map lines matched in order after accounting for one added flag, `targetDnClass 0` |

The comparisons use the original PR for Nucleo and upstream main for the other
11 families. The check uses synthetic tensors in a NumPy-only environment.
It covers neither real checkpoint conversion nor GPU predictions, accuracy or speed.
The [existing checkpoint converter](https://github.com/ramithuh/colabfold-js/blob/3592e6a3b31991e9430c6649957161e797c5312d/tools/convert_nucleo_blob.py#L743)
still uses PyTorch to read the original checkpoint. The native executable consumes
already converted weights. This contribution leaves the Nucleo training and prediction runners unchanged.

## Replay

Run from this directory with Git supporting `merge-tree -Xours`, C++17, zlib,
Python 3 and a separate Python interpreter with NumPy. Tested with Git 2.54,
Apple Clang 21, Python 3.14 and NumPy 2.5.5 on Python 3.12. The script takes local
repositories containing the pinned objects, a component dictionary and the two
converter source files. It creates a fresh temporary directory and prints its path.
It leaves both source checkouts untouched. The only Git fetch in the script uses a
local path. A curl stub guards against test-time downloads.

```bash
# Continue from the preparation commands above.
cd "$patches"
git clone --no-checkout https://github.com/sokrypton/colabfold-cuda.git "$scratch/cuda"
mkdir "$scratch/tools" "$scratch/ccd"
for name in convert_nucleo_blob.py convert_nucleo_blob_test.py; do
  curl -fsSL "https://raw.githubusercontent.com/ramithuh/colabfold-js/3592e6a3b31991e9430c6649957161e797c5312d/tools/$name" -o "$scratch/tools/$name"
done
for code in 2MG 5CM 5HC 5MC 6MA 6OG A3P ACE ALA ATP BMA CA CSD DIY FUC GDP GLC GLY HEM HY3 MAN MG MOV MSE NA NAG NME OMG P1L PCA PSU PTR SCY SEP TAC TPO ZN; do
  curl -fsSL "https://files.rcsb.org/ligands/download/$code.cif" -o "$scratch/ccd/$code.cif"
done
cat "$scratch"/ccd/*.cif > "$scratch/components.cif"
uv venv --no-project --python 3.12 "$scratch/np"
uv pip install --python "$scratch/np/bin/python" numpy==2.5.5
NUMPY_PYTHON="$scratch/np/bin/python" bash verify.sh \
  "$scratch/cpp" "$scratch/cuda" "$scratch/components.cif" "$scratch/tools"
```

The 37 public CCD entries used here concatenated to SHA-256
`598f5b031f2ff7c38fc6467d9606545eb2f78573ff2570f8738e2b43e7609912`.
Live dictionary entries may change. The temporary directory includes the staged
source snapshots, `standalone.o`, `shapes.tsv`, `pr.map` and `candidate.map`.
No model weights or prediction files are included.

The patch context comes from [colabfold-cpp](https://github.com/sokrypton/colabfold-cpp/blob/0cd0bc49f5ee054e1e1a264f2147a5c546c0c096/LICENSE)
and ramithuh’s PR. The [Beer-Ware notice](../../LICENSE-COLABFOLD) applies.
