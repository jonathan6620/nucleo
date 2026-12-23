# AGENTS.md

Nucleo: RNA (and RNA-complex) structure prediction built on Protenix, with the released checkpoints, the evaluation
suite, Agentic Folding and the CASP17 records. For any coding agent; `CLAUDE.md` points here.

## Environment

- Conda envs: `nucleo` (A100 / H100 / H200 / L4) and `nucleo_bw` (Blackwell GPUs). Never run `nucleo_bw` on A100,
  H100 or H200. Setup, the layer-norm kernel, optional tools (OpenStructure, DSSR, Phenix, USalign) and the smoke test:
  `docs/install.md`.
- Site paths and tools are `NUCLEO_*` environment variables: copy `.env.example` to `.env`, fill it, and load it in
  every shell from the repo root: `set -a; . ./.env; set +a; export PYTHONPATH=$PWD`. The full list:
  `agentic/REFERENCE.md` section 1.
- Weights are not tracked: `scripts/fetch_weights.sh` puts them under `release_data/checkpoints/` and checks
  `SHA256SUMS` (`docs/install.md`).
- On a cluster, launchers and job templates are for LSF (`docs/lsf.md`); other schedulers need their submit lines
  changed.

## Layout

| Path | Holds |
|---|---|
| `runner/` | entry points (table below), checkpoint-config loader `ckpt_config.py`, OpenMM `postprocess.py`, ranking |
| `fleet_predict.py` | multi-checkpoint prediction from a fleet spec, pooled top-N |
| `nucleo/` | model (`model/`), data pipeline (`data/`), in-training metrics (`metrics/`) |
| `configs/` | `configs_base.py` (model, training), `configs_data.py` (dataset cells), `configs_inference_rna.py`, `ckpt_profiles/` |
| `release_data/checkpoints/` | `nucleo_post_casp.pt`, `casp_fleet/` (PDB-1, PDB-2, Distilled-1..3), `specialists/` (contact, atom template and contacts), each with its config copy and model card; weights fetched, not tracked |
| `fleet_specs/` | prediction specs: `nucleo_casp_fleet.yaml`, `nucleo_post_casp*.yaml`, the specialist specs |
| `benchmark/` | `scoring/`, the scoring authority; `data/` (shipped reference structures) |
| `evals/` | evaluation suite (`python -m evals card / plan / run / compare`), cards, protocol, `paper_results/` (the published numbers) |
| `scripts/` | selection and scoring (`rna_predict_select/`), templates, MSA, conditioning, relax QC, review, CASP |
| `agentic/` | Agentic Folding: `PLAYBOOK.md` (rules with ids), `REFERENCE.md` (formats, flags, sharp edges), `skills/`, `templates/`, `benchmark/` (harness, per-target results, effort study) |
| `casp17/` | one record folder per CASP17 target: submitted models, recipe, scripts (`README.md`, `FORMAT.md`) |
| [`optimization/upstream/nucleo-parity/`](optimization/upstream/nucleo-parity/README.md) | ColabFold CUDA review patches and the [CASP17 regression checks](optimization/upstream/nucleo-parity/casp17/README.md) |
| `blind_eval/` | evaluate arms (fleet specs, Agentic Folding) on your own targets with reference structures: stage, predict, score, report |
| `tutorial/` | public PDB examples, chapters, LSF launchers (`launchers/`) |
| `tests/` | `python -m pytest tests/<file>.py` |
| `tools/` | RibonanzaNet-SS inference (`rnet-inference/`) |
| `docs/` | operational docs (index below) |
| `.claude/skills`, `.agents/skills` | links to `agentic/skills` (Claude Code and Codex discover the skills there) |

## Which runner for what

| Runner | Input | Ground truth | Use |
|---|---|---|---|
| `runner/inference_rna.py` | configured test sets | yes | evaluation: scores against references, per-sample metric JSONs |
| `runner/predict_rna.py` | input JSON (`docs/input_json.md`) | no | production, one checkpoint |
| `fleet_predict.py` | input JSON + fleet spec | no | many checkpoints pooled to a top-N, one per checkpoint by default |
| `runner/train_rna.py` | configs | yes | training, fine-tuning, inference-time training |

The evaluation and production runners have different kernel and precision defaults: do not compare their
coordinates.

## Rules that change behaviour

- **Exact metric.** Every number in a claim or decision comes from `benchmark/scoring` (`cd benchmark && python -m
  scoring.score pair --model M --reference GT`): TM = `tm`, lDDT = OST stereochecked `lddt_ost`. A proxy is for triage
  only, labelled as one, and re-measured before any conclusion.
- **Never run a checkpoint on repo defaults alone.** Each released checkpoint carries its config (embedded, with a
  copy `<stem>.nucleo_config.yaml` beside it) and the runners apply it; a checkpoint without one takes
  `--ckpt_config configs/ckpt_profiles/<family>.yaml`. The runners refuse an architecture conflict unless
  `--override_ckpt_config true`. After any `configs/` change run `python -m pytest tests/test_ckpt_config_records.py`.
  See `docs/checkpoints.md`.
- **Never pass `--inference_dropout True`.** It applies real dropout at inference; `predict_rna.py` and
  `inference_rna.py` refuse it unless `NUCLEO_ALLOW_INFERENCE_DROPOUT=1` (a deliberate experiment only).
- **On a cluster, compute on the scheduler, never on a login node** (env builds, tests, scoring, relax included);
  shard large jobs.
- **RNA-only vs complex.** RNA-only training or evaluation: `--data.global_allowed_mol_types rna` (strips non-RNA
  chains from every train and test set). Complex: leave it `[]`.
- **CASP format.** Check every file before upload: `python scripts/casp_format_check.py <file> --template
  <official_template.pdb> [--accepted <known_good.pdb>]`. Chain labels: R targets numeric; M / A targets proteins
  alphabetic, RNA numeric. Keep the 5'-phosphate (P / OP1 / OP2); OP3 is optional. Skill: casp-format.
- **Clash checks: OST and Phenix, plus the ligand site.** `scripts/relax_qc/bundle_qc.py` runs both; for a ligand
  target also `scripts/relax_qc/ligand_site_clash.py` (OST skips non-CCD ligands, and a global clashscore hides a
  crowded pocket).
- **Relax is part of the prediction.** OpenMM, then `scripts/restore_pdb_atoms_and_bfactors.py` to put pLDDT back in
  the B-factors; per-rank raw-vs-relaxed arbitration (`docs/postprocessing.md`).
- **Multimers: per-chain templates cannot set the arrangement.** Each template slot is its own frame. When a real
  structure of the complex exists, co-slot its chains in one `template_cif` (`template_slot_groups`) as its own arm
  (`docs/conditioning.md`; predict-and-select step 5.6).
- **Commits only when asked.** No commit, push or tag unprompted.
- **Public benchmarks.** A requested benchmark push covers code, run instructions, source revisions, checksums
  and compact per-target or aggregate metrics on the requested branch when the inputs, model and references are
  already public. Public code and released weights may be shared under their licenses. Prefer the publisher's
  pinned download link and SHA-256 for large weights. Check the staged diff for credentials, private paths and
  unreleased data. Keep raw predictions, coordinates and logs out of the handoff.
- **Other publications.** Ask each time before uploading or publishing predictions, other reports or web pages,
  or sharing anything whose public status is unclear. A benchmark push grants no permission to open a pull
  request, post a comment or publish elsewhere.

## Skills

Each is `agentic/skills/<name>/SKILL.md` (YAML frontmatter `name`, `description`). Rules: `agentic/PLAYBOOK.md` (cite
rule ids in run logs). Formats, flags, scripts, sharp edges and tool status: `agentic/REFERENCE.md`.

| Skill | Use when |
|---|---|
| `predict-and-select` | a sequence + one-line description must become the best five models with reasons (Agentic Folding on the Nucleo CASP fleet, the evaluated workflow) |
| `motif-screen-and-steer` | a target must show a specific local motif or pose: screen the pool, then steer with contacts, atom templates or inference-time training |
| `review-package` | a finished bundle goes to a human reviewer: ChimeraX scenes + expert brief, then the reply into criteria |
| `casp-format` | a checked five-model bundle must become CASP TS files that pass the checker |

The skills run in two input modes: reproduction mode reads the staged inputs of a target the benchmark ran on,
new-target mode builds them (`agentic/PLAYBOOK.md` section 0; `agentic/benchmark/README.md`).

## Docs

| File | Covers |
|---|---|
| `docs/install.md` | envs, `.env`, weights, layer-norm kernel, optional tools, smoke test |
| `docs/inference.md` | input JSON, MSAs, templates, `predict_rna.py`, `fleet_predict.py`, outputs, ranking, checks |
| `docs/input_json.md` | the input JSON format and its `conditioning` block |
| `docs/conditioning.md` | templates, contacts and SS, atom templates, chemmap input: which checkpoint follows what, limits |
| `docs/checkpoints.md` | every released checkpoint: which to use, training data, how to load, configs and profiles |
| `docs/postprocessing.md` | OpenMM relax, ribose guard, pLDDT and 5'-phosphate restore, clash checks, holo relax |
| `docs/training.md` | launchers, the default training recipe, fine-tune, multi-node, resume, step choice, confidence stage, ITT |
| `docs/datasets.md`, `docs/data.md` | dataset cells, versions and sizes, feature stores, where the data comes from |
| `docs/evaluation.md` | evaluation sets, in-training metrics, `eval_checkpoint.sh`, scoring, the evals suite, the published results |
| `docs/baselines.md` | the baselines the paper compares with |
| `docs/lsf.md` | running on LSF |
| `docs/troubleshooting.md` | messages, out of memory, kernels, GPU types, load and config errors, logs |
| `docs/known_issues.md` | tool behaviour to know before you train or compare numbers |

## Evaluation conventions

- The evaluation set is the paper's 60 targets, in two cells: `eval_internal` (33) and `eval_external` (27). Single-atom
  ions and crystallisation aids are dropped; 9G4Q, 9HRD, 9M6C and 9M6D are predicted and scored as monomers.
  Reference structures ship for the 27 external targets and five internal ones; the other 28 are not released.
- TM-score = `tmscore_casp` (the benchmark `tm`: US-align, C1', reference-normalised, all chains); the headline per
  target is the best of the 5 shipped structures, averaged over targets; top-1 and oracle are diagnostics.
- lDDT in any claim = OST stereochecked lDDT through `benchmark/scoring`; the in-house `lddt/rna/*` (about 0.10 high) is
  for training curves only.
- Published numbers live in `evals/paper_results/`; a fresh run verifies them and never replaces them.

## Glossary

- **Nucleo post-CASP**: the single released checkpoint, `release_data/checkpoints/nucleo_post_casp.pt`.
- **Nucleo CASP fleet / member**: the five-checkpoint ensemble `fleet_specs/nucleo_casp_fleet.yaml` (PDB-1, PDB-2,
  Distilled-1, Distilled-2, Distilled-3) / one checkpoint in it.
- **contact specialist / atom template and contacts specialist**: `release_data/checkpoints/specialists/contact.pt` /
  `atom_template_contacts.pt`.
- **Agentic Folding**: an agent running the skills in `agentic/` to research, predict, gate and select five models.
- **card**: `evals/cards/<name>.yaml`, a candidate's weights, flags and provenance.
- **obedience**: TM of a predicted chain to the template it was fed (slot 1, template-normalised); not evidence the
  template is right.
- **gPDE**: global predicted distance error (PDE weighted by contact probability); lower is better.
- **config copy**: `<stem>.nucleo_config.yaml` beside a `.pt`, the flags that checkpoint runs with (also embedded in
  the file).
- **cell**: one dataset entry in `configs_data.py` (`train_pdb`, `distill_*`, `eval_internal`, `eval_external`); in a
  prediction pool: one member under one conditioning mode.
- **JohnTBM templates**: templates from an automated sequence-similarity search over the PDB; per-chain C1' CSVs without
  identity columns, the fleet's template source. The search tool is not part of this release; its CSVs for the
  evaluation targets are.
- **ITT**: inference-time training, a short overfit of one checkpoint on one example to move a local geometry.
- **default training recipe**: the repo defaults and what `train_from_protenix.sh` runs: from the Protenix v1.0.0
  weights, ContactMapModule on, `empty_returns_zero` true, mixture 70 / 8 / 9 / 8 / 5 / 20 over `train_pdb`,
  `distill_zwd`, `distill_rfam`, `distill_openknot_r9`, `distill_openknotbench`, `distill_ribonanza2`.
