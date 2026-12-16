# Third-party terms

This file lists the files in this repository and its release assets that come from others, and the terms of the
software the environments install. [NOTICE](NOTICE) holds the attribution notices for third-party code;
Nucleo itself is licensed under the Apache License 2.0 ([LICENSE](LICENSE)).

## 1. Code in this repository

| Path | Source | Terms |
|---|---|---|
| most of `nucleo/`, `configs/`, `runner/` | Protenix (ByteDance) | Apache License 2.0 (`LICENSE-PROTENIX`); headers per file |
| parts of `nucleo/model/triangular/` | OpenFold | Apache License 2.0 |
| `nucleo/model/layer_norm/` and the prebuilt `fast_layer_norm_cuda_v2.so` (release asset) | OneFlow, FastFold | Apache License 2.0; the binary links the CUDA runtime (section 4) |
| `nucleo/model/tri_attention/__init__.py`, `tests/test_installation.py`, `tests/test_triton_compatibility.py` | contributed to Protenix (NOTICE) | Apache License 2.0 |
| `tools/rnet-inference/`, with the bundled `RibonanzaNet/` code | RibonanzaNet inference | MIT (`tools/rnet-inference/LICENSE`, `tools/rnet-inference/RibonanzaNet/LICENSE`) |

## 2. Data and structures in this repository and the release assets

| Files | Source | Terms |
|---|---|---|
| `benchmark/data/` references, tutorial examples, the evaluation inputs' bioassembly pkls and template CSVs, `configs/resources/` tables built from PDB entries | wwPDB archive | PDB data are released under CC0 1.0 (wwPDB data policy) |
| RNA MSAs in the tutorial, `casp17/*/inputs/` and the evaluation inputs | rMSA searches of Rfam, RNAcentral and NCBI nt | Rfam and RNAcentral: CC0 1.0; nt: NCBI's data policy |
| protein MSAs in the same places | the public ColabFold MMseqs2 server (UniRef and the ColabFold environmental databases) | the terms of those databases (UniProt: CC BY 4.0) |
| the chemical component dictionary and the RCSB PDB sequence cluster file (`scripts/gen_ccd_cache.py` builds the cache) | wwPDB, RCSB PDB | CC0 1.0 (wwPDB and RCSB PDB data policies) |
| the Protenix base checkpoint (downloaded, not shipped) | Protenix | Apache License 2.0 |
| Nucleo checkpoints | Nucleo authors | Apache License 2.0 ([LICENSE](LICENSE)) |

## 3. Runtime dependencies (Python packages)

`environment.yml` installs the packages below (licences from each package's metadata, read with pip-licenses 5.0.0 in a
fresh `nucleo` env; `nucleo_bw` installs the same packages with the CUDA 13 builds). None is bundled in this
repository.

| Terms | Packages |
|---|---|
| NVIDIA proprietary licences | `cuequivariance-ops-cu12`, `cuequivariance-ops-torch-cu12` (NVIDIA Software License Agreement); the CUDA wheels `nvidia-cublas-cu12`, `nvidia-cuda-cupti-cu12`, `nvidia-cuda-nvrtc-cu12`, `nvidia-cuda-runtime-cu12`, `nvidia-cudnn-cu12`, `nvidia-cufft-cu12`, `nvidia-cufile-cu12`, `nvidia-curand-cu12`, `nvidia-cusolver-cu12`, `nvidia-cusparse-cu12`, `nvidia-cusparselt-cu12`, `nvidia-nccl-cu12`, `nvidia-nvjitlink-cu12`, `nvidia-nvtx-cu12` |
| LGPL | `biotraj` (LGPL-2.1-or-later) |
| MPL 2.0 | `certifi`, `gemmi`, `tqdm` (MIT and MPL 2.0) |
| Apache License 2.0 | `absl-py`, `cuequivariance`, `cuequivariance-torch`, `Cython`, `deepspeed`, `ml_collections`, `msgpack`, `ninja`, `optree`, `packaging` (or BSD-2-Clause), `pdbeccdutils` (its metadata also lists Other/Proprietary), `pyarrow`, `requests`, `tzdata` |
| BSD | `biotite`, `click`, `cloudpickle`, `contourpy`, `cycler`, `fsspec`, `gitdb`, `GitPython`, `h5py`, `idna`, `Jinja2`, `joblib`, `kiwisolver`, `MarkupSafe`, `mpmath`, `networkx`, `numpy`, `nvidia-ml-py`, `pandas`, `protobuf`, `psutil`, `python-dateutil`, `python-dotenv`, `rdkit`, `scikit-learn`, `scipy`, `smmap`, `sympy`, `threadpoolctl`, `torch`, `torchaudio`, `torchvision` |
| MIT and similar | `annotated-types`, `arnie`, `charset-normalizer`, `cpdb-protein`, `einops`, `filelock`, `fonttools`, `hjson` (AFL or MIT), `iniconfig`, `opt_einsum`, `pillow` (MIT-CMU), `platformdirs`, `pluggy`, `py-cpuinfo`, `pydantic`, `pydantic_core`, `pyparsing`, `pytest`, `pytz`, `PyYAML`, `sentry-sdk`, `triton`, `typing-inspection`, `urllib3`, `wandb` |
| PSF and similar | `matplotlib`, `OpenMM` (its metadata; the OpenMM project lists MIT and LGPL parts), `typing_extensions`, `biopython` (Biopython License Agreement or BSD-3-Clause) |

## 4. Runtime dependencies (conda packages and tools)

| Tool | Terms |
|---|---|
| CUDA runtime, cuDNN, NCCL and the other NVIDIA wheels (section 3) | NVIDIA's licence agreements; the `nucleo` env pulls them from PyPI and the `nvidia` conda channel |
| MMseqs2 (`mmseqs2` 18.8cc5c) | MIT |
| USalign (`usalign` 20241201) | its authors' terms (the conda package records no licence) |
| OpenStructure 2.11.1 (`nucleo_ost`), with parasail and voronota | LGPL-3.0-or-later; parasail and voronota MIT |
| Python, the GNU toolchain libraries and the other conda base packages | their own licences (Python-2.0, GPL-3.0 with the GCC runtime exception, LGPL, MIT, BSD, Zlib) |
| x3dna-dssr, Phenix, rMSA (optional, never bundled; [docs/install.md](docs/install.md), section 6) | their providers' licences; x3dna-dssr needs a licence from x3dna.org |


## 5. Experimental native optimization snapshot

`optimization/` contains study-authored adapters and candidates derived in part
from Sergey Ovchinnikov's colabfold-cuda/colabfold-cpp implementations, pinned in
`optimization/SOURCE_MANIFEST.json`. Their Beer-Ware Revision 42 notice is
preserved at [optimization/LICENSE-COLABFOLD](optimization/LICENSE-COLABFOLD).
The `optimization/cycles/c01/native_source` submodule preserves upstream source,
license and nested dependency notices. Existing Nucleo/Protenix notices apply to
code derived from those projects. Weights, prediction payloads and CuEq compiler
binaries from the optimization study are not redistributed in the snapshot.
