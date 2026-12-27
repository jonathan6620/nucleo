# SPDX-FileCopyrightText: Copyright (c) 2026 Stanford University and Howard Hughes Medical Institute. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Post-processing pipeline for Nucleo predictions.

Wraps the OpenMM cleanup recipe into one function for inline use during
inference (`predict_rna.py`, `fleet_predict.py`).

Recipes
-------
- `none`   : pass-through, no post-processing.
- `openmm` : OpenMM relaxation (amber14-all, gbn2 implicit, k=0,
             100 iterations) on the input with its non-RNA chains
             removed. The evaluated recipe.

Each call returns a dict of refinement statistics (clashscore before,
after-OpenMM, RMSD vs original, wall time, status). The refined structure
is written next to the input as `<stem>.refined.cif` (and the stats as
`<stem>.refinement_stats.json`).

External dependencies
---------------------
- openmm, gemmi, numpy and scipy (in the Nucleo env); the OpenMM worker
  runs in the same interpreter via `sys.executable`.

phenix.clashscore is the reference clash metric but is slow; if it is not
on PATH at call time, this module falls back to an in-house heavy-atom
VDW count. The `stats` dict records which clash metric was used.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal


# --------------------------- defaults ---------------------------

RECIPES = ("none", "openmm")

# Default OpenMM iterations per model family ("auto" is "v1").
OPENMM_ITER_BY_FAMILY = {"v1": 100, "auto": 100}


def _check_family(model_family: str) -> None:
    if model_family not in OPENMM_ITER_BY_FAMILY:
        raise ValueError(f"postprocess model_family {model_family!r} is not available: {tuple(OPENMM_ITER_BY_FAMILY)}")


# --------------------------- stats dataclass ---------------------------


@dataclass
class RefinementStats:
    """Per-prediction summary returned by `postprocess(...)` and written
    alongside the refined CIF as `<stem>.refinement_stats.json`."""

    recipe: str
    model_family: str
    input_path: str
    output_path: str | None = None
    status: str = "ok"  # 'ok' | 'openmm_failed' | 'skipped' | 'error:<reason>'
    clash_metric: str = "vdw_severe_per_1000"  # 'phenix' | 'vdw_severe_per_1000'
    clash_before: float | None = None
    clash_after_openmm: float | None = None
    rmsd_vs_original_A: float | None = None
    n_heavy_atoms: int | None = None
    n_clash_atoms_input: int | None = None
    wall_openmm_s: float = 0.0
    wall_total_s: float = 0.0
    notes: list[str] = field(default_factory=list)

    def to_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2))


# --------------------------- IO helpers ---------------------------


def _read_heavy_atoms(p: Path):
    """(coords[N,3], elements[N], residkeys[N]) of the heavy atoms only."""
    import gemmi
    import numpy as np

    s = gemmi.read_structure(str(p))
    if len(s) == 0:
        return np.zeros((0, 3)), [], []
    coords, elems, residkeys = [], [], []
    for chain in s[0]:
        for res in chain:
            for atom in res:
                if atom.element.name == "H":
                    continue
                coords.append([atom.pos.x, atom.pos.y, atom.pos.z])
                elems.append(atom.element.name or "C")
                residkeys.append((chain.name, res.seqid.num, atom.name))
    return np.asarray(coords, dtype=float), elems, residkeys


def _convert_to_pdb(in_path: Path, out_path: Path) -> Path:
    """Convert any structure file to PDB via gemmi."""
    import gemmi

    s = gemmi.read_structure(str(in_path))
    s.write_pdb(str(out_path))
    return out_path


def _strip_to_rna(in_path: Path, out_path: Path) -> Path:
    """Drop non-RNA chains (the relax runs on the RNA alone)."""
    import gemmi

    RNA_RES = {
        "A",
        "U",
        "G",
        "C",
        "I",
        "rA",
        "rU",
        "rG",
        "rC",
        "DA",
        "DT",
        "DG",
        "DC",
        "DU",
        "DI",
    }  # tolerate DNA names
    s = gemmi.read_structure(str(in_path))
    for model in s:
        rm_chains = []
        for chain in model:
            keep = []
            for res in chain:
                if res.name in RNA_RES or res.name in {"A", "U", "G", "C"}:
                    keep.append(res)
            if not keep:
                rm_chains.append(chain.name)
        for cn in rm_chains:
            model.remove_chain(cn)
    s.write_pdb(str(out_path))
    return out_path


# --------------------------- clash metrics ---------------------------

VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "P": 1.80, "H": 1.20, "S": 1.80, "F": 1.47}
SEVERE = 0.60


def _vdw_severe_per_1000(p: Path) -> tuple[float, int, int]:
    """Heavy-atom severe-clash count per 1000 atoms.

    Returns (per_1000_severe, n_severe_total, n_heavy).
    Mirrors `nucleo/metrics/clash.py::compute_clash_stats`'s severity
    threshold (d / (r_i + r_j) < 0.60). Skips intra-residue and
    sequence-adjacent inter-residue pairs (P-O3' bonded).
    """
    import numpy as np
    from scipy.spatial import cKDTree

    coords, elems, residkeys = _read_heavy_atoms(p)
    n_heavy = len(coords)
    if n_heavy < 2:
        return 0.0, 0, n_heavy
    rmax = max(VDW.get(e, 1.7) for e in elems)
    cutoff = (2 * rmax) / SEVERE + 0.1
    tree = cKDTree(coords)
    pairs = tree.query_pairs(r=cutoff, output_type="ndarray")
    if len(pairs) == 0:
        return 0.0, 0, n_heavy
    radii = np.asarray([VDW.get(e, 1.7) for e in elems])
    d = np.linalg.norm(coords[pairs[:, 0]] - coords[pairs[:, 1]], axis=1)
    rsum = radii[pairs[:, 0]] + radii[pairs[:, 1]]
    is_severe = d / rsum < SEVERE
    severe_pairs = pairs[is_severe]
    # exclude intra-residue + 1,2-bonded sequence neighbors
    keep = []
    for i, j in severe_pairs:
        rki, rkj = residkeys[int(i)], residkeys[int(j)]
        if rki[0] == rkj[0] and rki[1] == rkj[1]:
            continue
        if rki[0] == rkj[0] and abs(rki[1] - rkj[1]) <= 1:
            continue
        keep.append((i, j))
    n_severe = len(keep)
    return 1000.0 * n_severe / max(n_heavy, 1), n_severe, n_heavy


def _phenix_clashscore(p: Path) -> tuple[float, int] | None:
    """Run phenix.clashscore if available; return (clashscore, n_clashes) or None."""
    if not shutil.which("phenix.clashscore"):
        return None
    with tempfile.TemporaryDirectory() as td:
        # phenix prefers PDB; convert if needed
        in_pdb = Path(td) / "in.pdb"
        if p.suffix.lower() == ".cif":
            _convert_to_pdb(p, in_pdb)
        else:
            shutil.copy(p, in_pdb)
        try:
            r = subprocess.run(
                ["phenix.clashscore", str(in_pdb), "json=True", "verbose=False"],
                capture_output=True,
                text=True,
                timeout=120,
                cwd=td,
            )
        except Exception:
            return None
        if r.returncode != 0:
            return None
        # phenix.clashscore (json=True) prints a multi-line JSON object
        # followed by a "=== Job complete / wall clock time:" trailer.
        # Locate the JSON object by finding the last '{' that opens a
        # parseable block extending to the next matching '}'.
        out = r.stdout
        try:
            # Strip the timing trailer if present.
            cut = out.find("\n===")
            payload = out[:cut] if cut != -1 else out
            # Find the first opening brace and walk through balanced braces
            start = payload.find("{")
            if start == -1:
                return None
            depth = 0
            in_str = False
            esc = False
            end = -1
            for i in range(start, len(payload)):
                c = payload[i]
                if esc:
                    esc = False
                    continue
                if c == "\\":
                    esc = True
                    continue
                if c == '"':
                    in_str = not in_str
                    continue
                if in_str:
                    continue
                if c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                    if depth == 0:
                        end = i + 1
                        break
            if end == -1:
                return None
            data = json.loads(payload[start:end])
            # Phenix nests under summary_results[""]
            sr = data.get("summary_results") or {}
            inner = sr.get("") if isinstance(sr, dict) else None
            if inner is None and isinstance(sr, dict):
                # Sometimes the model name is non-empty; take the first value.
                vals = list(sr.values())
                inner = vals[0] if vals else {}
            inner = inner or data  # fallback to top level
            cs = inner.get("clashscore", data.get("clashscore", 0.0))
            nc = inner.get("num_clashes", data.get("num_clashes", 0))
            return float(cs), int(nc)
        except Exception:
            return None


def _measure_clash(p: Path, prefer_phenix: bool = True) -> tuple[str, float, int, int]:
    """Returns (metric_name, clash_value, n_clashes_or_atoms, n_heavy)."""
    if prefer_phenix:
        out = _phenix_clashscore(p)
        if out is not None:
            cs, nc = out
            n_heavy = sum(1 for _ in _read_heavy_atoms(p)[1])
            return "phenix", cs, nc, n_heavy
    per_1000, n_severe, n_heavy = _vdw_severe_per_1000(p)
    return "vdw_severe_per_1000", per_1000, n_severe, n_heavy


# --------------------------- RMSD vs original ---------------------------


def _rmsd_vs_original(orig: Path, refined: Path) -> float | None:
    """All-atom Kabsch RMSD between matching heavy atoms (chain, resid, atom_name)."""
    import numpy as np

    co, eo, ro = _read_heavy_atoms(orig)
    cr, er, rr = _read_heavy_atoms(refined)
    if len(co) == 0 or len(cr) == 0:
        return None
    do = {k: c for k, c in zip(ro, co)}
    dr = {k: c for k, c in zip(rr, cr)}
    common = sorted(set(do) & set(dr))
    if len(common) < 3:
        return None
    P = np.array([do[k] for k in common])
    Q = np.array([dr[k] for k in common])
    P -= P.mean(0)
    Q -= Q.mean(0)
    H = P.T @ Q
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    Pr = P @ R.T
    return float(np.sqrt(((Pr - Q) ** 2).sum(1).mean()))


# --------------------------- pipeline stages ---------------------------


def _run_openmm(
    in_pdb: Path,
    out_pdb: Path,
    model_family: str = "v1",
    k_rest: float = 0.0,
    max_iter: int | None = None,
    timeout: int = 1800,
    restrain_pairs: list[str] | None = None,
    k_pair: float = 100000.0,
    restrain_atoms: list[str] | None = None,
    k_atoms: float = 83680.0,
    restrain_atoms_flat_radius_A: float = 0.0,
    chirality_guard: bool = False,
    ribose_chirality_guard: bool = False,
    hydrogen_seed: int | None = None,
    use_cuda: bool = False,
) -> tuple[bool, str | None]:
    """Run OpenMM cleanup via subprocess.

    Default iter: 100.
    Returns (ok, error_message).

    Runs the worker in the current Python interpreter (subprocess-to-self);
    the env carries openmm/numpy/scipy/gemmi already.
    """
    _check_family(model_family)
    if max_iter is None:
        max_iter = OPENMM_ITER_BY_FAMILY[model_family]

    # Inline worker script: uses only openmm, numpy, scipy and gemmi.
    worker_src = Path(__file__).parent / "_postprocess_openmm_worker.py"
    if not worker_src.exists():
        return False, f"worker script missing at {worker_src}"

    cmd = [
        sys.executable,
        str(worker_src),
        "--input",
        str(in_pdb),
        "--output",
        str(out_pdb),
        "--k",
        str(k_rest),
        "--iter",
        str(max_iter),
    ]
    for spec in restrain_pairs or []:
        cmd += ["--restrain-pair", spec]
    if restrain_pairs:
        cmd += ["--k-pair", str(k_pair)]
    for spec in restrain_atoms or []:
        cmd += ["--restrain-atoms", spec]
    if restrain_atoms and restrain_atoms_flat_radius_A > 0:
        cmd += ["--restrain-atoms-flat-radius", str(restrain_atoms_flat_radius_A)]
    if restrain_atoms:
        cmd += ["--k-atoms", str(k_atoms)]
    if chirality_guard:
        cmd += ["--chirality-guard"]
    if ribose_chirality_guard:
        cmd += ["--ribose-chirality-guard"]
    if hydrogen_seed is not None:
        cmd += ["--hydrogen-seed", str(hydrogen_seed)]
    if use_cuda:
        cmd.append("--cuda")
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, "timeout"
    if r.returncode != 0:
        msg = r.stderr.strip().split("\n")[-1][:300] if r.stderr else "(no stderr)"
        return False, f"rc={r.returncode}: {msg}"
    return out_pdb.exists() and out_pdb.stat().st_size > 0, None


# --------------------------- top-level entry ---------------------------


def postprocess(
    pred_path: str | Path,
    out_dir: str | Path | None = None,
    *,
    recipe: Literal["none", "openmm"] = "openmm",
    model_family: Literal["v1", "auto"] = "auto",
    openmm_iter: int | None = None,
    openmm_k: float = 0.0,
    use_phenix_for_clash: bool = True,
) -> RefinementStats:
    """Apply the OpenMM post-processing recipe to one prediction.

    Parameters
    ----------
    pred_path : path to prediction (CIF or PDB).
    out_dir   : where to write `<stem>.refined.cif` + stats JSON.
                Defaults to alongside the input.
    recipe    : 'none' | 'openmm'.
                'openmm' runs OpenMM on the input with its non-RNA chains removed.
    model_family : 'v1' or 'auto' (the same); sets the default iteration count.
    openmm_iter : override the default iter count (100).
    openmm_k  : restraint stiffness (kJ/mol/nm²). Default 0 (unrestrained).
    use_phenix_for_clash : prefer phenix.clashscore over the in-house VDW
                metric for the `clash_*` stats (recommended; falls back
                to VDW if phenix isn't on PATH).

    Returns
    -------
    RefinementStats, also written as JSON next to the refined CIF.
    The refined CIF is at `<out_dir>/<stem>.refined.cif`. If recipe='none',
    the original is symlinked there as a no-op.
    """
    if recipe not in RECIPES:
        raise ValueError(f"postprocess recipe {recipe!r} is not available (the Arena recipes were removed): {RECIPES}")
    _check_family(model_family)
    t0_total = time.time()
    pred_path = Path(pred_path)
    if not pred_path.exists():
        return RefinementStats(
            recipe=recipe, model_family=model_family, input_path=str(pred_path), status="error:input_not_found"
        )
    out_dir = Path(out_dir) if out_dir is not None else pred_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = pred_path.stem
    if stem.endswith(".rna"):  # double-suffix safety
        stem = stem[:-4]
    out_cif = out_dir / f"{stem}.refined.cif"
    stats_json = out_dir / f"{stem}.refinement_stats.json"

    family = "v1" if model_family == "auto" else model_family

    stats = RefinementStats(
        recipe=recipe,
        model_family=family,
        input_path=str(pred_path),
        output_path=str(out_cif),
    )

    # --- baseline clash on the input ---
    metric, cb, nc, nh = _measure_clash(pred_path, prefer_phenix=use_phenix_for_clash)
    stats.clash_metric = metric
    stats.clash_before = cb
    stats.n_clash_atoms_input = nc
    stats.n_heavy_atoms = nh

    # --- recipe = none: passthrough ---
    if recipe == "none":
        # Copy (cif if cif, else convert pdb→cif)
        try:
            if pred_path.suffix.lower() == ".cif":
                shutil.copy(pred_path, out_cif)
            else:
                import gemmi

                s = gemmi.read_structure(str(pred_path))
                s.make_mmcif_document().write_file(str(out_cif))
        except Exception as e:
            stats.status = f"error:passthrough_copy:{e}"
            stats.wall_total_s = time.time() - t0_total
            stats.to_json(stats_json)
            return stats
        stats.status = "skipped"
        stats.notes.append("recipe=none; refined output is a copy of the input")
        stats.wall_total_s = time.time() - t0_total
        stats.to_json(stats_json)
        return stats

    # --- working dir ---
    work = Path(tempfile.mkdtemp(prefix=f"nucleo_pp_{os.getpid()}_"))
    try:
        # RNA-only PDB input
        in_pdb = work / "input.pdb"
        try:
            _strip_to_rna(pred_path, in_pdb)
        except Exception as e:
            stats.status = f"error:strip_to_rna:{e}"
            stats.wall_total_s = time.time() - t0_total
            stats.to_json(stats_json)
            return stats
        if not in_pdb.exists() or in_pdb.stat().st_size == 0:
            stats.status = "error:strip_to_rna_empty"
            stats.wall_total_s = time.time() - t0_total
            stats.to_json(stats_json)
            return stats

        final_pdb = in_pdb

        # --- OpenMM stage ---
        t0_om = time.time()
        om_out = work / "openmm.pdb"
        iter_n = openmm_iter or OPENMM_ITER_BY_FAMILY.get(family, 100)
        ok, err = _run_openmm(final_pdb, om_out, model_family=family, k_rest=openmm_k, max_iter=iter_n)
        stats.wall_openmm_s = time.time() - t0_om
        if not ok:
            stats.status = "openmm_failed"
            stats.notes.append(f"openmm stage failed: {err}; falling back to raw input")
            # Soft-fall-through: final_pdb already points at the raw input with its non-RNA chains removed
        else:
            _, co, _, _ = _measure_clash(om_out, prefer_phenix=use_phenix_for_clash)
            stats.clash_after_openmm = co
            final_pdb = om_out

        # --- write final CIF ---
        try:
            import gemmi

            s = gemmi.read_structure(str(final_pdb))
            s.make_mmcif_document().write_file(str(out_cif))
        except Exception as e:
            stats.status = f"error:write_cif:{e}"
            stats.wall_total_s = time.time() - t0_total
            stats.to_json(stats_json)
            return stats

        stats.rmsd_vs_original_A = _rmsd_vs_original(in_pdb, final_pdb)
    finally:
        shutil.rmtree(work, ignore_errors=True)

    stats.wall_total_s = time.time() - t0_total
    stats.to_json(stats_json)
    return stats


# --------------------------- batch helper ---------------------------


def postprocess_dir(
    pred_dir: str | Path,
    *,
    recipe: Literal["none", "openmm"] = "openmm",
    model_family: Literal["v1", "auto"] = "auto",
    glob: str = "*.cif",
    out_subdir: str = "refined",
    **kwargs,
) -> list[RefinementStats]:
    """Post-process every CIF (matching `glob`) in `pred_dir`.

    Output goes to `<pred_dir>/<out_subdir>/`. Returns the list of stats.
    """
    pred_dir = Path(pred_dir)
    out_dir = pred_dir / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in sorted(pred_dir.glob(glob)):
        if p.name.endswith(".refined.cif"):
            continue
        stats = postprocess(p, out_dir=out_dir, recipe=recipe, model_family=model_family, **kwargs)
        rows.append(stats)
    # Aggregate manifest
    manifest_path = out_dir / "refinement_manifest.tsv"
    cols = [
        "input",
        "output",
        "status",
        "recipe",
        "clash_metric",
        "clash_before",
        "clash_after_openmm",
        "rmsd_vs_original_A",
        "wall_openmm_s",
        "wall_total_s",
    ]
    with open(manifest_path, "w") as fh:
        fh.write("\t".join(cols) + "\n")
        for s in rows:
            d = asdict(s)
            fh.write("\t".join(str(d.get(c, "")) for c in cols) + "\n")
    return rows


# --------------------------- CLI ---------------------------


def _cli() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("inputs", nargs="+", type=Path, help="prediction CIF/PDB files (or directories — use --glob)")
    ap.add_argument("--out-dir", type=Path, default=None, help="output dir (default: alongside each input)")
    # "openmm": unrestrained amber14-all minimization, the evaluated recipe.
    ap.add_argument("--recipe", choices=["none", "openmm"], default="openmm")
    ap.add_argument("--model-family", choices=["v1", "auto"], default="auto")
    ap.add_argument("--openmm-iter", type=int, default=None, help="override default OpenMM iterations (100)")
    ap.add_argument(
        "--openmm-k", type=float, default=0.0, help="OpenMM restraint stiffness (kJ/mol/nm²); default 0 (unrestrained)"
    )
    ap.add_argument("--no-phenix", action="store_true", help="skip phenix.clashscore; use in-house VDW metric")
    ap.add_argument("--glob", default="*.cif", help="glob for directory inputs")
    args = ap.parse_args()

    for inp in args.inputs:
        if inp.is_dir():
            postprocess_dir(
                inp,
                recipe=args.recipe,
                model_family=args.model_family,
                glob=args.glob,
                openmm_iter=args.openmm_iter,
                openmm_k=args.openmm_k,
                use_phenix_for_clash=not args.no_phenix,
            )
        else:
            stats = postprocess(
                inp,
                out_dir=args.out_dir,
                recipe=args.recipe,
                model_family=args.model_family,
                openmm_iter=args.openmm_iter,
                openmm_k=args.openmm_k,
                use_phenix_for_clash=not args.no_phenix,
            )
            print(json.dumps(asdict(stats), indent=2))


if __name__ == "__main__":
    _cli()
