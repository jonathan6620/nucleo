# Nucleo native optimization

Experimental fork of [RNA-Structure-AI-HHMI/Nucleo](https://github.com/RNA-Structure-AI-HHMI/nucleo)
to accelerate its Protenix-derived inference path.

**Accuracy on 32 public RNA structures.** The [paired comparison](optimization/upstream/nucleo-parity/experimental/README.md#what-happens-across-all-32-public-nucleo-targets)
covers every experimental reference released with the paper. Native
averaged 0.5406 best-of-five TM-score and PyTorch 0.5490. Native’s
first choice scored lower on 24 of 32 RNAs. Best-of-five lDDT averaged
0.7135 and 0.7251 respectively. Across 16 newly measured targets,
native inference was 11.4× faster on the same RTX 5090. The
[offline replay](optimization/upstream/nucleo-parity/experimental/PAPER_COMMANDS.md)
checks the metrics without PyTorch or a GPU.

**CASP17 accuracy.** On [five RNAs with public experimental structures](optimization/upstream/nucleo-parity/experimental/README.md#how-accurate-is-the-released-fleet-on-casp17-rnas),
the released fleet averaged 0.3698 best-of-five TM-score with native
inference and 0.3551 with PyTorch over three runs. Native inference
was 24.5× faster on the RTX 5090. The small sample leaves the
accuracy difference uncertain. The [replay](optimization/upstream/nucleo-parity/experimental/CASP17_COMMANDS.md)
uses the released weights and evaluation inputs.

**Post-CASP checkpoint.** On the [same five RNAs](optimization/upstream/nucleo-parity/experimental/README.md#how-does-the-post-casp-production-model-compare),
the newer model averaged 0.3711 best-of-five TM-score with native
and 0.3793 with PyTorch. First-choice scores were 0.3518 and 0.3450.
Native inference was 20.2× faster in this [single matched run](optimization/upstream/nucleo-parity/experimental/CHECKPOINT_COMMANDS.md).
This model changes the weights, template search and selection rule.

**Five-model validation.** Across [15 public RNAs](optimization/upstream/nucleo-parity/experimental/README.md#how-well-does-the-native-casp-fleet-match-the-original),
the native CASP fleet reached a mean best-of-five TM-score of 0.5757.
The original runner scored 0.5856 on the same RTX 5090. The
[replay](optimization/upstream/nucleo-parity/experimental/FLEET_COMMANDS.md)
uses all five checkpoints, 75 predictions per RNA and the original
confidence ranking. The native path runs without PyTorch.
Adding the [separately timed batch inference and GPU cleanup](optimization/upstream/nucleo-parity/experimental/README.md#how-fast-is-the-full-fleet-in-a-batch)
gives 8 min 58 s for native and 68 min 41 s for the original with its
usual cache policy. Native had a lower first-choice TM-score on the
same 12 RNAs in all three comparisons.

**ColabFold CUDA contributors.** For [PR 47](https://github.com/sokrypton/colabfold-cuda/pull/47),
the [native inference patch and optional kernel changes](optimization/upstream/nucleo-parity/contribution/README.md)
apply independently to the rebased port. The [CASP17 check](optimization/upstream/nucleo-parity/casp17/README.md)
compares five draws on each of two short targets in about 20 seconds on
the prepared Dell. The unmodified PR matched one of ten original FP32
ranks and the parity patch matched all ten. On [seven public cases](optimization/upstream/nucleo-parity/casp17/README.md#one-build-across-seven-rna-targets)
the small-memory build matched all 35 ranks. One draw failed the
official TM check. The guide includes a CPU-only reproduction of the
formatting issue. Agreement with the historical submissions remains open.

**Dell XPS, 20 December 2026.** The [opt-in sampler cache](optimization/RUNBOOK.md#dell-sampler-cache)
reduced median warm `runner.predict` time from **14.21 s to 12.27 s** on
the RTX 4050 Laptop. All eight pairs ran faster. Complete predictions and
random states matched byte for byte with deterministic atom aggregation
in both arms. This test used two seeds and two versions of one 128-token
crop, one sample, ten recycles and 200 denoising steps. It excludes model
loading, feature preparation and file I/O. The default remains unchanged.

Objectives:

- Progressively fuse the trunk and diffusion execution path while preserving
  Nucleo's checkpoint, RNA conditioning and output behavior.
- Establish numerical equivalence before timing each replacement and its
  composition; retain the optimized production original as the baseline.
- Measure GPU-resident speed independently of paging, setup and compilation.
- Deliver a reproducible opt-in backend with a tested original fallback.

Results so far: the trained 48-block FP32 cropped trunk is **1.44–1.62× faster**
than its matched FP32 reference. A separate full-size 1,434-token trunk change
saves **0.981 GiB peak allocated GPU memory** with effectively unchanged speed.
The [December 20 experiments](optimization/DELL_20261220.md) matched all 108
isolated BF16 triangle checks. Fusing both gates gave **1.75–1.78×** CuEq
speed for paired triangle multiplication at 128 tokens on the Dell. Packed
normalization gave 1.06–1.09× at 256 and 257 tokens.
Across all 48 BF16 blocks, the [direct attention output experiment](optimization/DELL_20261220.md#direct-attention-output)
matched both output tensors bitwise. Median paired speed was **1.070×**
at 128 tokens and 1.030× at 256, where timings were less consistent.
With deterministic atom aggregation, keeping the bond mask
on CPU saved **56.97–58.00 MiB** of peak allocated GPU memory with exact
128-token prediction outputs.

The [denoiser precision tests](optimization/DELL_20261220.md#denoiser-precision)
found that permitting TF32 caused the native and reference implementations
to diverge. Disabling TF32 for both matrix products and cuDNN brought all
four 128-token comparisons within tolerance. The native call achieved
**1.54×** median paired speed against the deterministic GPU reference
with both paths uncached and **2.21×** with both caches warm. The native
step remains experimental. The full-prediction gain above comes from
reusing PyTorch results under the original precision settings.

Start with **[progress, blockers and completion plan](optimization/PROGRESS.md)**,
[similar projects](optimization/RELATED_WORK.md), and the
[source/artifact handoff](optimization/ARTIFACTS.md).

| Directory | Purpose |
|---|---|
| `optimization/cycles/` | Preserved CUDA candidates and equivalence/performance harnesses |
| `optimization/native_port/` | Checkpoint mapping, denoiser export/ABI, capture and comparison |
| `optimization/dell_xps/` | Development environment and frozen dependency files |
| `nucleo/`, `runner/`, `configs/` | Upstream model, inference runners and configuration |
| `docs/`, `tests/`, `tutorial/` | Upstream documentation, tests and examples |

The source snapshot is on `native-optimization`; upstream `main` is retained.
The optimized candidates are not selected by ordinary Nucleo installation.
See [snapshot verification](optimization/RUNBOOK.md) and
[source provenance](optimization/SOURCE_MANIFEST.json). Historical scripts still
require their study fixtures and paths. The upstream README follows unchanged.

---

<h1 align="center">Nucleo</h1>

<p align="center">
  <b>Improved global accuracy in RNA structure prediction with Nucleo + Agentic Folding</b>
</p>

<p align="center">
  <a href="LICENSE"><img alt="Licence: Apache 2.0" src="https://img.shields.io/badge/licence-Apache%202.0-blue.svg"></a>
  <a href="https://huggingface.co/RNA-Structure-AI-HHMI/nucleo"><img alt="Weights on Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97%20weights-Hugging%20Face-yellow.svg"></a>
  <a href="https://daslab.stanford.edu/assets/pdfs/Nucleo.pdf"><img alt="Paper (PDF)" src="https://img.shields.io/badge/paper-PDF-teal.svg"></a>
</p>

<p align="center">
  <a href="#models">Models</a> ·
  <a href="#install">Install</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#agentic-folding">Agentic Folding</a> ·
  <a href="#where-things-are">Where things are</a> ·
  <a href="#contributors">Contributors</a> ·
  <a href="#citation">Citation</a> ·
  <a href="#licence">Licence</a>
</p>

Nucleo is a co-folding model for RNA and its complexes. It builds on AlphaFold 3 and its open-weights reproduction
Protenix, with design decisions tailored to RNA: RNA-specific sequence alignments and templates, new modules for
conditioning on 3D templates, contact constraints and chemical reactivity, and self-distillation from over 800,000
predicted RNA structures. Nucleo drives Agentic Folding, a workflow in which an AI agent researches the literature on a
target, curates Nucleo's inputs and selects among its predictions.

<p align="center">
  <img src="docs/assets/nucleo_overview.png" alt="Nucleo takes sequences and ligands with optional RNA alignments, 3D templates, contact maps and chemical reactivity, and predicts the 3D structure, its confidence and chemical reactivity; an AI agent curates the inputs and selects among the predictions" width="100%">
</p>

<p align="center">
  <img src="docs/assets/accuracy_60_targets.png" alt="Mean best-of-5 TM-score, GDT-TS and lDDT on 35 natural and 25 synthetic RNA targets for the oracle template, AlphaFold 3, Protenix, the Nucleo CASP fleet, the fleet with Agentic Folding and Nucleo post-CASP" width="100%">
</p>

Mean best-of-5 TM-score, GDT-TS and lDDT on the paper's evaluation set of 60 RNA-containing structures released after the training cutoff, for natural (n = 35) and synthetic (n = 25) targets. 


## Models

| Model | Use | Card |
|---|---|---|
| **Nucleo post-CASP** | the default checkpoint; the tutorials and the quickstart use it | [nucleo_post_casp.MODEL_CARD.md](release_data/checkpoints/nucleo_post_casp.MODEL_CARD.md) |
| **Nucleo CASP fleet** | five checkpoints (PDB-1, PDB-2, Distilled-1, Distilled-2, Distilled-3), run together as an ensemble | [casp_fleet/MODEL_CARD.md](release_data/checkpoints/casp_fleet/MODEL_CARD.md) |
| contact specialist | predictions that follow input contacts | [contact.MODEL_CARD.md](release_data/checkpoints/specialists/contact.MODEL_CARD.md) |
| atom template and contacts specialist | predictions that follow atom templates and contacts | [atom_template_contacts.MODEL_CARD.md](release_data/checkpoints/specialists/atom_template_contacts.MODEL_CARD.md) |

The tutorial's advanced chapters run the CASP fleet and the specialists ([tutorial/README.md](tutorial/README.md)).
How a checkpoint carries its settings and how to load it: [docs/checkpoints.md](docs/checkpoints.md).

## Install

Nucleo runs on Linux with an NVIDIA GPU; [docs/install.md](docs/install.md) has the full guide. From a clone of this
repository:

```bash
mamba env create -f environment.yml    # env nucleo, CUDA 12.8; on Blackwell GPUs use environment-bw.yml (nucleo_bw)
mamba activate nucleo
pip install -e .                       # editable install: the code reads configs and data from the checkout
bash scripts/fetch_weights.sh          # from the Nucleo model repository on Hugging Face, checked against SHA256SUMS
```

The chemical component dictionary (CCD), as Protenix distributes it:

```bash
mkdir -p release_data/ccd_cache
wget -P release_data/ccd_cache https://af3-dev.tos-cn-beijing.volces.com/release_data/components.v20240608.cif
wget -P release_data/ccd_cache https://af3-dev.tos-cn-beijing.volces.com/release_data/components.v20240608.cif.rdkit_mol.pkl
```

## Quickstart

Predict the tutorial monomer (9OBM, pre-miR-20a, 73 nt, with its MSA) with Nucleo post-CASP on one GPU, from the
repository root:

```bash
python runner/predict_rna.py --use_wandb False \
  --input_json_path tutorial/examples/01_monomer_9OBM/input_msa_on_tpl_off.json \
  --dump_dir output/quickstart \
  --load_checkpoint_dir release_data/checkpoints --model_name nucleo_post_casp \
  --seeds 101 --sample_diffusion.N_sample 5 \
  --ranking.top_n 5 --ranking.rank_by plddt
```

Five structures, their confidence JSONs and `top_5_by_plddt/manifest.tsv` land in `output/quickstart/9OBM/`. The log
shows `Checkpoint load: missing=0, unexpected=0`. One seed checks the install; the model card gives the recipe the
paper evaluated (15 seeds of 5 samples, top 5 by pLDDT, OpenMM relaxation). The tutorial covers the input JSON,
MSAs, templates, contacts, ligands, complexes and the outputs: [tutorial/README.md](tutorial/README.md).

## Agentic Folding

<p align="center">
  <img src="docs/assets/agentic_folding.png" alt="Agentic Folding: deep research on the target, MSA and template curation and contact conditioning feed the Nucleo CASP fleet and the atom template and contacts specialist; the pooled structures go to structure selection. Atomic motifs and motif enforcement were used in CASP17 only" width="100%">
</p>

A coding agent runs the workflow from its playbook: it researches the target, builds the inputs, runs the Nucleo CASP
fleet and the specialists, then scores, filters and selects five models. Start with
[agentic/PLAYBOOK.md](agentic/PLAYBOOK.md); the tools and their options are in [agentic/REFERENCE.md](agentic/REFERENCE.md)
and the agent skills in [agentic/skills/](agentic/skills/). The benchmark that runs the workflow unattended on the
evaluation set, and scores it per target, is in [agentic/benchmark/README.md](agentic/benchmark/README.md).

## Where things are

| What | Where |
|---|---|
| Tutorial: five public examples (RNA monomer, RNA-protein, RNA-ligand, RNA homodimer, template conditioning), chapters, LSF launchers | [tutorial/README.md](tutorial/README.md) |
| Docs: install, inference, input JSON, conditioning, checkpoints, training, data, evaluation, troubleshooting | [docs/](docs/) |
| Fleet specs: one YAML per checkpoint set, for `fleet_predict.py` | [fleet_specs/README.md](fleet_specs/README.md) |
| Evaluation: the harness and the paper's structure and calibration numbers for Nucleo post-CASP and the Nucleo CASP fleet; the inputs of the 32 public targets on Hugging Face | [evals/README.md](evals/README.md), [evals/paper_results/](evals/paper_results/), [nucleo-eval](https://huggingface.co/datasets/RNA-Structure-AI-HHMI/nucleo-eval) |
| Scorer (TM-score, stereochecked lDDT) | [benchmark/scoring/README.md](benchmark/scoring/README.md) |
| Evaluation on your own targets with reference structures | [blind_eval/README.md](blind_eval/README.md) |
| Training data: the training cells, the distillation sets and the chemical-mapping annotations | [docs/data.md](docs/data.md) |
| CASP17 records ('Nucleo frozen', 'Nucleo dynamic', 'Nucleo + expert') | [casp17/README.md](casp17/README.md) |
| Known issues: tool behaviour to know before you train or compare numbers | [docs/known_issues.md](docs/known_issues.md) |
| Notes for coding agents | [AGENTS.md](AGENTS.md) |

## Contributors

Nucleo's code was developed by Chaitanya K. Joshi, Przemyslaw J. Porebski, Youhan Lee, Marwan Zouinkhi, Rishabh Anand, Shihong Max Gao, Carla Rodriguez, Michael Innerberger, Gary Huang, and Rhiju Das. 
Nucleo builds on AlphaFold 3 and Protenix, and we thank their developers.

## Citation

If you use Nucleo, please cite the paper ([PDF](https://daslab.stanford.edu/assets/pdfs/Nucleo.pdf)):

```bibtex
@misc{joshi2026nucleo,
  title        = {Improved global accuracy in {RNA} structure prediction with {Nucleo}},
  author       = {Joshi, Chaitanya K. and Porebski, Przemyslaw J. and Lee, Youhan and Zouinkhi, Marwan and
                  Anand, Rishabh and Gao, Shihong Max and Yu, Zhiheng and Wu, Vivian and Viel, Theo and
                  Tsang, Arthur and Toor, Navtej and Spellmon, Nicholas and Saalfeld, Stephan and Rudolfs, Boris and
                  Rodriguez, Carla and Preibisch, Stephan and Munley, Christian and Meissner, Geoffrey and
                  Mancino, Adamo and Kucukbenli, Emine and Kladwang, Wipapat and Innerberger, Michael and
                  Huang, Gary and Hingey, Jason and He, Shujun and Haack, Daniel and Fauber, Ben and Didi, Kieran and
                  Dallago, Christian and Das, Rhiju},
  year         = {2026},
  howpublished = {\url{https://daslab.stanford.edu/assets/pdfs/Nucleo.pdf}},
  url          = {https://daslab.stanford.edu/assets/pdfs/Nucleo.pdf}
}
```

## Licence

Nucleo, including its checkpoints and documentation, is licensed under the Apache License 2.0 ([LICENSE](LICENSE)).
Copyright 2026 Stanford University, Howard Hughes Medical Institute and NVIDIA. Each file's header names the holders
of that file; the parts derived from Protenix and the other upstream projects keep their notices. [NOTICE](NOTICE)
lists them all.
