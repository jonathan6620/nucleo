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

"""Standalone OpenMM relaxation worker: the OpenMM relaxation core as a single-file CLI with no package imports.

`runner/postprocess.py::_run_openmm` runs it as a subprocess of the current interpreter (`sys.executable`, the nucleo
env, which carries openmm, numpy, scipy and gemmi).

Physics of the `openmm` recipe:
  amber14-all + implicit/gbn2, CutoffNonPeriodic at 1.0 nm,
  LocalEnergyMinimizer (no Langevin), 5'-P stripped from each chain's
  first residue, optional positional restraints on every heavy atom NOT
  in the clash set.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "P": 1.80, "H": 1.20, "S": 1.80, "F": 1.47}
SEVERE = 0.60


def _job_slots():
    """CPU slots of this LSF job (LSB_DJOB_NUMPROC), else this process's CPU affinity: never the node's core count
    (a thread per node core oversubscribes a shared node)."""
    n = os.environ.get("LSB_DJOB_NUMPROC", "")
    return int(n) if n.isdigit() and int(n) > 0 else max(1, len(os.sched_getaffinity(0)))


def _read_atoms(pdb_path: Path):
    import gemmi

    s = gemmi.read_structure(str(pdb_path))
    coords, elems, residkeys = [], [], []
    for chain in s[0]:
        for res in chain:
            for atom in res:
                if atom.element.name == "H":
                    continue
                coords.append([atom.pos.x, atom.pos.y, atom.pos.z])
                elems.append(atom.element.name or "C")
                residkeys.append((chain.name, res.seqid.num, atom.name))
    return np.asarray(coords, float), elems, residkeys


def _find_clashes(coords, elems, residkeys, threshold=SEVERE):
    if len(coords) < 2:
        return set()
    rmax = max(VDW.get(e, 1.7) for e in elems)
    cutoff = (2 * rmax) / threshold + 0.1
    tree = cKDTree(coords)
    pairs = tree.query_pairs(r=cutoff, output_type="ndarray")
    if len(pairs) == 0:
        return set()
    radii = np.asarray([VDW.get(e, 1.7) for e in elems])
    d = np.linalg.norm(coords[pairs[:, 0]] - coords[pairs[:, 1]], axis=1)
    rsum = radii[pairs[:, 0]] + radii[pairs[:, 1]]
    is_clash = d / rsum < threshold
    pairs = pairs[is_clash]
    clash_atoms = set()
    for i, j in pairs:
        rki, rkj = residkeys[int(i)], residkeys[int(j)]
        if rki[0] == rkj[0] and rki[1] == rkj[1]:
            continue
        if rki[0] == rkj[0] and abs(rki[1] - rkj[1]) <= 1:
            continue
        clash_atoms.add(int(i))
        clash_atoms.add(int(j))
    return clash_atoms


def _strip_5prime_phosphate(pdb_in: Path, out: Path) -> None:
    import gemmi

    s = gemmi.read_structure(str(pdb_in))
    for model in s:
        for chain in model:
            residues = list(chain)
            if not residues:
                continue
            first = residues[0]
            for i in range(len(first) - 1, -1, -1):
                if first[i].name in {"P", "OP1", "OP2", "OP3"}:
                    del first[i]
    s.write_pdb(str(out))


def _strip_hydrogens_pdb(pdb_in: Path, pdb_out: Path):
    with open(pdb_in) as fin, open(pdb_out, "w") as fout:
        for line in fin:
            if line.startswith(("ATOM", "HETATM")):
                atom_name = line[12:16].strip()
                element = line[76:78].strip() if len(line) >= 78 else ""
                if element == "H" or (not element and atom_name.startswith("H")):
                    continue
            fout.write(line)


def _parse_pair(spec: str):
    """'B:12:N3-C:37:N7'            -> (atom_a, atom_b, None)   use the global window
       'B:12:O2-C:37:N7:3.1:3.7'    -> (atom_a, atom_b, (3.1, 3.7))  own window, Angstrom

    A per-pair window exists because two H-bond distances do not determine a base's
    ORIENTATION: with only those two restrained, a longer minimization satisfies both
    while tilting the base ~39 deg out of the triple's plane. A third pair on the far
    side of the H-bond axis pins the rotation, and it needs its own (longer) window.
    """
    parts = spec.split("-")
    a, rest = parts[0], parts[1]
    fields = rest.split(":")
    window = None
    if len(fields) == 5:
        window = (float(fields[3]), float(fields[4]))
        fields = fields[:3]

    def one(s):
        ch, num, at = s.split(":") if isinstance(s, str) else s
        return (ch, int(num), at)

    return one(a), one(":".join(fields)), window


def _add_pair_restraints(system, topology, positions, pairs, k_kjmol_nm2, lo_nm=0.27, hi_nm=0.32):
    """FLAT-BOTTOM distance restraints on named atom pairs: free inside [lo, hi],
    harmonic outside.

    Use case: a C+*G-C Hoogsteen triple. amber14 has no protonated cytosine, so the
    C:N3-H+...G:N7 pair has no H-bond term; the bare Lennard-Jones minimum (N-N sigma
    3.25 A, r_min 3.65 A) remains, and the minimizer moves the atoms to 3.7-3.8 A.
    U*A-U triples, whose donor (U:N3-H) exists in the force field, tighten instead.

    The bottom is flat, not a hold at the input distance, because predictions are
    sometimes over-tight (N3...N7 down to 2.00 A, against 2.71-2.75 A in crystal
    structures such as 4PLX); pinning the input value would keep that error. Inside the
    window the force field acts alone.
    """
    from openmm import CustomBondForce
    from openmm.unit import kilojoules_per_mole, nanometer

    index = {}
    for chain in topology.chains():
        for res in chain.residues():
            for atom in res.atoms():
                index[(chain.id, int(res.id), atom.name)] = atom.index

    force = CustomBondForce("k_hb*(step(lo-r)*(lo-r)^2 + step(r-hi)*(r-hi)^2)")
    force.addPerBondParameter("lo")
    force.addPerBondParameter("hi")
    force.addGlobalParameter("k_hb", k_kjmol_nm2 * kilojoules_per_mole / nanometer**2)
    missing = [(a, b) for a, b, _ in pairs if a not in index or b not in index]
    if missing:
        raise ValueError(f"--restrain-pair atom(s) not found: {missing}; refusing to relax without them")
    applied = []
    for a, b, window in pairs:
        lo, hi = (window[0] / 10.0, window[1] / 10.0) if window else (lo_nm, hi_nm)
        ia, ib = index[a], index[b]
        pa = positions[ia].value_in_unit(nanometer)
        pb = positions[ib].value_in_unit(nanometer)
        r = float(np.linalg.norm(np.array([pa.x, pa.y, pa.z]) - np.array([pb.x, pb.y, pb.z])))
        force.addBond(ia, ib, [lo, hi])
        applied.append((a, b, r * 10.0, lo * 10.0, hi * 10.0))
    if applied:
        system.addForce(force)
        print(f"  flat-bottom restraints, k={k_kjmol_nm2:g}", file=sys.stderr)
        for a, b, r, lo, hi in applied:
            print(f"  restrained {a}-{b} (input {r:.2f} A, window {lo:.2f}-{hi:.2f})", file=sys.stderr)
    return len(applied)


def _add_atom_flat_restraints(system, topology, positions, specs: list, k_kjmol_nm2: float, radius_nm: float) -> int:
    """FLAT-BOTTOM positional restraint: ZERO force within `radius` of the input position, harmonic
    beyond it.

    Compared with the hard harmonic pin (_add_atom_restraints), a flat bottom lets the pinned atoms move
    within `radius`, so the minimiser can still relieve strain at the boundary between pinned and free
    atoms, while a large excursion of the pinned atoms stays forbidden.
    """
    from openmm import CustomExternalForce
    from openmm.unit import kilojoules_per_mole, nanometer

    want_res, want_atom = set(), set()
    for sp in specs:
        parts = sp.split(":")
        if len(parts) == 2:
            want_res.add((parts[0], int(parts[1])))
        elif len(parts) == 3:
            want_atom.add((parts[0], int(parts[1]), parts[2]))
        else:
            raise ValueError(f"bad flat-restraint spec {sp!r}; use CH:RES or CH:RES:ATOM")

    force = CustomExternalForce("k_flat*max(0, sqrt((x-fx0)^2+(y-fy0)^2+(z-fz0)^2) - r_flat)^2")
    force.addGlobalParameter("k_flat", k_kjmol_nm2 * kilojoules_per_mole / nanometer**2)
    force.addGlobalParameter("r_flat", radius_nm * nanometer)
    for nm in ("fx0", "fy0", "fz0"):
        force.addPerParticleParameter(nm)
    n = 0
    for atom in topology.atoms():
        if atom.element is not None and atom.element.symbol == "H":
            continue
        ch = atom.residue.chain.id
        rid = int(atom.residue.id)
        if (ch, rid) in want_res or (ch, rid, atom.name) in want_atom:
            pos = positions[atom.index]
            force.addParticle(atom.index, [pos.x, pos.y, pos.z])
            n += 1
    if not n:
        raise ValueError(f"--restrain-atoms matched NO atoms (specs={specs}); refusing to relax silently unrestrained")
    system.addForce(force)
    print(
        f"  FLAT-BOTTOM positional restraints on {n} atoms, "
        f"free within {radius_nm*10:.1f} A, k={k_kjmol_nm2:g} kJ/mol/nm^2",
        file=sys.stderr,
    )
    return n


def _add_atom_restraints(system, topology, positions, specs: list, k_kjmol_nm2: float) -> int:
    """Pin NAMED atoms to their INPUT positions (a genuine positional restraint, not a distance one).

    A distance restraint fixes |a-b| but leaves the pair free to rotate and translate as a rigid unit,
    while a base-pair or base-triple annotation depends on the full relative geometry (coplanarity,
    glycosidic orientation, every H-bond at once). Holding the feature's heavy atoms in place keeps it
    (k ~ 200 kcal/mol/A^2 = 83,680 kJ/mol/nm^2 on the feature, backbone ~10, everything else free).

    `specs` are "CH:RES" (all heavy atoms of that residue) or "CH:RES:ATOM" (one atom).
    """
    from openmm import CustomExternalForce
    from openmm.unit import kilojoules_per_mole, nanometer

    want_res, want_atom = set(), set()
    for sp in specs:
        parts = sp.split(":")
        if len(parts) == 2:
            want_res.add((parts[0], int(parts[1])))
        elif len(parts) == 3:
            want_atom.add((parts[0], int(parts[1]), parts[2]))
        else:
            raise ValueError(f"bad --restrain-atoms spec {sp!r}; use CH:RES or CH:RES:ATOM")

    force = CustomExternalForce("k_atoms*((x-ax0)*(x-ax0)+(y-ay0)*(y-ay0)+(z-az0)*(z-az0))")
    force.addGlobalParameter("k_atoms", k_kjmol_nm2 * kilojoules_per_mole / nanometer**2)
    for nm in ("ax0", "ay0", "az0"):
        force.addPerParticleParameter(nm)

    n = 0
    for atom in topology.atoms():
        if atom.element is not None and atom.element.symbol == "H":
            continue
        ch = atom.residue.chain.id
        rid = int(atom.residue.id)
        if (ch, rid) in want_res or (ch, rid, atom.name) in want_atom:
            pos = positions[atom.index]
            force.addParticle(atom.index, [pos.x, pos.y, pos.z])
            n += 1
    if n:
        system.addForce(force)
        print(f"  positional restraints on {n} atoms, k={k_kjmol_nm2:g} kJ/mol/nm^2", file=sys.stderr)
    else:
        raise ValueError(f"--restrain-atoms matched NO atoms (specs={specs}); refusing to relax silently unrestrained")
    return n


def _add_chirality_guard(system, topology) -> int:
    """One-sided penalty on the C3' chiral volume, so minimization cannot invert a ribose.

    v = (C2'-C3') x (C4'-C3') . (O3'-C3') is about -2.6 A^3 in experimental structures and raw
    predictions; a free minimization started from a model with bad bonds can resolve them by flipping
    the stereocentre. OST and phenix.clashscore do not detect it. The penalty is zero while v stays
    below -1.5 A^3, so it changes nothing else.
    """
    from openmm import CustomCompoundBondForce

    force = CustomCompoundBondForce(
        4,
        "k_chir*step(v-v0)*(v-v0)^2;"
        "v=(ay*bz-az*by)*cx+(az*bx-ax*bz)*cy+(ax*by-ay*bx)*cz;"
        "ax=x2-x1; ay=y2-y1; az=z2-z1;"
        "bx=x3-x1; by=y3-y1; bz=z3-z1;"
        "cx=x4-x1; cy=y4-y1; cz=z4-z1",
    )
    force.addGlobalParameter("k_chir", 1.0e8)  # kJ/mol/nm^6
    force.addGlobalParameter("v0", -0.0015)  # nm^3 = -1.5 A^3
    n = 0
    for res in topology.residues():
        idx = {a.name: a.index for a in res.atoms()}
        if all(k in idx for k in ("C3'", "C2'", "C4'", "O3'")):
            force.addBond([idx["C3'"], idx["C2'"], idx["C4'"], idx["O3'"]], [])
            n += 1
    if n:
        system.addForce(force)
    return n


# centre: (a, b, c, sign, margin A^3); v = (a-X) x (b-X) . (c-X), "N*" = N9 if the residue has one, else N1. Sign =
# the hand of D-ribose. The penalty acts only when sign*v falls below the margin, so it is zero on normal geometry.
RIBOSE_CENTRES = {
    "C1'": ("O4'", "C2'", "N*", 1.0, 1.9),
    "C2'": ("C1'", "C3'", "O2'", -1.0, 2.3),
    "C3'": ("C2'", "C4'", "O3'", -1.0, 1.8),
    "C4'": ("C3'", "O4'", "C5'", 1.0, 2.1),
}


def _add_ribose_chirality_guard(system, topology) -> int:
    """One-sided penalty on all four ribose stereocentres (C1', C2', C3', C4'), so minimization cannot invert any.

    The C3'-only guard above leaves C1'/C2'/C4' free, and an unrestrained relax can invert those too. Same form as the C3' term on
    w = sign * v, zero while w >= the centre's margin. k is 10x the C3' term's: at 1e8 a blocked centre stops ~0.35 A^3
    under the margin, flat enough for MolProbity to flag it (> 4 sigma from ideal); at 1e9 it stops ~0.04 under.
    """
    from openmm import CustomCompoundBondForce

    force = CustomCompoundBondForce(
        4,
        "k_chir4*step(w0-w)*(w0-w)^2;"
        "w=sgn*((ay*bz-az*by)*cx+(az*bx-ax*bz)*cy+(ax*by-ay*bx)*cz);"
        "ax=x2-x1; ay=y2-y1; az=z2-z1;"
        "bx=x3-x1; by=y3-y1; bz=z3-z1;"
        "cx=x4-x1; cy=y4-y1; cz=z4-z1",
    )
    force.addPerBondParameter("sgn")
    force.addPerBondParameter("w0")  # nm^3
    force.addGlobalParameter("k_chir4", 1.0e9)  # kJ/mol/nm^6
    n = 0
    for res in topology.residues():
        idx = {a.name: a.index for a in res.atoms()}
        for centre, (a, b, c, sgn, margin) in RIBOSE_CENTRES.items():
            if c == "N*":
                c = "N9" if "N9" in idx else "N1"
            if all(k in idx for k in (centre, a, b, c)):
                force.addBond([idx[centre], idx[a], idx[b], idx[c]], [sgn, margin / 1000.0])
                n += 1
    if n:
        system.addForce(force)
    return n


def relax(
    input_pdb: Path,
    output_pdb: Path,
    k_kjmol_nm2: float,
    max_iter: int,
    restrain_pairs: list | None = None,
    k_pair: float = 100000.0,
    restrain_atoms: list | None = None,
    k_atoms: float = 83680.0,
    restrain_atoms_flat_radius_A: float = 0.0,
    chirality_guard: bool = False,
    ribose_chirality_guard: bool = False,
    use_cuda: bool = False,
    initial_placement: Callable[[Path, bool, Callable[[], Any]], Any] | None = None,
) -> int:
    """Minimise one structure (amber14-all, GBn2 implicit solvent) and write it to output_pdb.

    k_kjmol_nm2 restrains every heavy atom not in a severe clash (0: unrestrained); max_iter caps the minimiser.
    Optional: distance restraints on atom pairs (restrain_pairs, k_pair), pins on atoms (restrain_atoms, k_atoms,
    flat-bottomed within restrain_atoms_flat_radius_A, in A), and the C3' or four-centre ribose chirality guard.
    Returns the number of heavy atoms read.
    """
    if chirality_guard and ribose_chirality_guard:
        raise ValueError(
            "chirality_guard (C3' only) and ribose_chirality_guard (all four centres, C3' included) are exclusive"
        )
    from openmm import (
        CustomExternalForce,
        LangevinIntegrator,
        OpenMMException,
        Platform,
    )
    from openmm.app import (
        CutoffNonPeriodic,
        ForceField,
        Modeller,
        PDBFile,
        Simulation,
    )
    from openmm.unit import (
        kelvin,
        kilojoules_per_mole,
        nanometer,
        picosecond,
        picoseconds,
    )

    # A failed placement or minimisation must not leave an input in the
    # temporary directory, particularly when the worker handles many retries.
    with tempfile.TemporaryDirectory() as tmp:
        stripped = Path(tmp) / "input.pdb"
        _strip_5prime_phosphate(input_pdb, stripped)
        coords, elems, residkeys = _read_atoms(stripped)
        pdb = PDBFile(str(stripped))
    clash_atoms = _find_clashes(coords, elems, residkeys, threshold=SEVERE)
    n_heavy = len(coords)

    forcefield = ForceField("amber14-all.xml", "implicit/gbn2.xml")
    if use_cuda:
        # Both minimisations use CUDA. The defaults apply to this process.
        cuda = Platform.getPlatformByName("CUDA")
        properties = {"Precision": "mixed", "DeterministicForces": "true"}
        for key, value in properties.items():
            cuda.setPropertyDefaultValue(key, value)

    def place() -> Any:
        model = Modeller(pdb.topology, pdb.positions)
        if use_cuda:
            model.addHydrogens(forcefield, platform=cuda)
        else:
            model.addHydrogens(forcefield)
        return model

    # Only the initial topology and positions can be shared. Each attempt
    # still creates a new force system, integrator and simulation context.
    modeller = (
        place()
        if initial_placement is None
        else initial_placement(input_pdb, ribose_chirality_guard, place)
    )
    system = forcefield.createSystem(
        modeller.topology,
        nonbondedMethod=CutoffNonPeriodic,
        nonbondedCutoff=1.0 * nanometer,
        rigidWater=False,
    )

    if k_kjmol_nm2 > 0:
        expr = "k_rest*((x-x0)*(x-x0)+(y-y0)*(y-y0)+(z-z0)*(z-z0))"
        force = CustomExternalForce(expr)
        force.addGlobalParameter("k_rest", k_kjmol_nm2 * kilojoules_per_mole / nanometer**2)
        force.addPerParticleParameter("x0")
        force.addPerParticleParameter("y0")
        force.addPerParticleParameter("z0")
        heavy_idx = -1
        positions = modeller.positions
        for atom in modeller.topology.atoms():
            if atom.element is not None and atom.element.symbol == "H":
                continue
            heavy_idx += 1
            if heavy_idx in clash_atoms:
                continue
            pos = positions[atom.index]
            force.addParticle(atom.index, [pos.x, pos.y, pos.z])
        system.addForce(force)

    if restrain_pairs:
        _add_pair_restraints(system, modeller.topology, modeller.positions, restrain_pairs, k_pair)
    if restrain_atoms:
        # A positive flat radius selects the flat-bottom form: free within that radius of the input
        # position, harmonic beyond. radius 0 keeps the original hard harmonic pin.
        if restrain_atoms_flat_radius_A > 0:
            _add_atom_flat_restraints(
                system,
                modeller.topology,
                modeller.positions,
                restrain_atoms,
                k_atoms,
                restrain_atoms_flat_radius_A / 10.0,
            )
        else:
            _add_atom_restraints(system, modeller.topology, modeller.positions, restrain_atoms, k_atoms)
    if chirality_guard:
        n_chir = _add_chirality_guard(system, modeller.topology)
        print(f"[openmm] chirality guard on {n_chir} riboses", file=sys.stderr)
    if ribose_chirality_guard:
        n_chir = _add_ribose_chirality_guard(system, modeller.topology)
        print(f"[openmm] ribose chirality guard on {n_chir} stereocentres (C1'/C2'/C3'/C4')", file=sys.stderr)

    integrator = LangevinIntegrator(300 * kelvin, 1 / picosecond, 0.002 * picoseconds)
    if use_cuda:
        # A requested CUDA run must fail if the plugin or device cannot be used.
        sim = Simulation(modeller.topology, system, integrator, cuda, properties)
        if sim.context.getPlatform().getName() != "CUDA":
            raise RuntimeError("OpenMM did not use the requested CUDA platform")
    else:
        try:
            platform = Platform.getPlatformByName("CPU")
            sim = Simulation(
                modeller.topology,
                system,
                integrator,
                platform,
                {"Threads": os.environ.get("OPENMM_CPU_THREADS") or str(_job_slots())},
            )
        except (OpenMMException, RuntimeError):
            sim = Simulation(modeller.topology, system, integrator)
    sim.context.setPositions(modeller.positions)

    state0 = sim.context.getState(getEnergy=True)
    e_init = state0.getPotentialEnergy().value_in_unit(kilojoules_per_mole)
    if not np.isfinite(e_init):
        raise RuntimeError("nan_init: input geometry too degenerate for OpenMM")

    sim.minimizeEnergy(
        tolerance=10.0 * kilojoules_per_mole / nanometer,
        maxIterations=max_iter,
    )
    state1 = sim.context.getState(getEnergy=True, getPositions=True)
    if use_cuda and not np.isfinite(state1.getPotentialEnergy().value_in_unit(kilojoules_per_mole)):
        raise RuntimeError("nonfinite final energy on CUDA")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_pdb = Path(tmp) / "minimised.pdb"
        with tmp_pdb.open("w") as fh:
            PDBFile.writeFile(
                modeller.topology, state1.getPositions(), fh, keepIds=True
            )
        _strip_hydrogens_pdb(tmp_pdb, output_pdb)
    return n_heavy


def main() -> int:
    """The worker's command line: relax --input into --output. Exit status 0, or 2 when the relax fails."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--k", type=float, default=0.0)
    ap.add_argument("--iter", type=int, default=100)
    ap.add_argument(
        "--cuda", action="store_true",
        help="use OpenMM CUDA with mixed precision for hydrogen placement and minimisation",
    )
    ap.add_argument(
        "--hydrogen-seed", type=int, default=None,
        help="seed OpenMM Modeller's initial hydrogen placement for a repeatable CPU comparison",
    )
    ap.add_argument(
        "--restrain-atoms",
        action="append",
        default=[],
        help="CH:RES or CH:RES:ATOM -- pin these heavy atoms to their INPUT positions. "
        "Use for a feature a distance restraint cannot hold.",
    )
    ap.add_argument(
        "--restrain-atoms-flat-radius",
        type=float,
        default=0.0,
        help="if > 0, --restrain-atoms becomes FLAT-BOTTOM: free within this radius (A) of "
        "the input position, harmonic beyond. 0 = the original hard harmonic pin.",
    )
    ap.add_argument(
        "--k-atoms",
        type=float,
        default=83680.0,
        help="force constant for --restrain-atoms, kJ/mol/nm^2 (83680 = 200 kcal/mol/A^2, stiff but yielding)",
    )
    ap.add_argument(
        "--restrain-pair",
        action="append",
        default=[],
        metavar="CH:RES:ATOM-CH:RES:ATOM",
        help="flat-bottom distance restraint on this atom pair, free inside [lo, hi] A (default 2.7-3.2); "
        "suffix :lo:hi for another window",
    )
    ap.add_argument("--k-pair", type=float, default=100000.0, help="force constant for --restrain-pair, kJ/mol/nm^2")
    ap.add_argument(
        "--chirality-guard",
        action="store_true",
        help="add a one-sided C3' chiral-volume penalty so minimization cannot invert a "
        "ribose. Off by default: turning it on changes the relax output of the evaluated "
        "protocol. A free minimization can invert riboses, and OST and phenix do not "
        "detect it.",
    )
    ap.add_argument(
        "--ribose-chirality-guard",
        action="store_true",
        help="one-sided chiral-volume penalty on ALL FOUR ribose stereocentres (C1', C2', C3', C4'); "
        "use instead of --chirality-guard, which covers C3' only (the relax also inverts the other "
        "three). OFF by default; exclusive with --chirality-guard.",
    )
    args = ap.parse_args()
    if args.hydrogen_seed is not None:
        # Only this worker process runs the seeded variant. Leave ordinary predictions unchanged.
        import random

        random.seed(args.hydrogen_seed)
    pairs = [_parse_pair(s) for s in args.restrain_pair]
    try:
        relax(
            args.input,
            args.output,
            k_kjmol_nm2=args.k,
            max_iter=args.iter,
            restrain_pairs=pairs,
            k_pair=args.k_pair,
            restrain_atoms=args.restrain_atoms or None,
            k_atoms=args.k_atoms,
            restrain_atoms_flat_radius_A=args.restrain_atoms_flat_radius,
            chirality_guard=args.chirality_guard,
            ribose_chirality_guard=args.ribose_chirality_guard,
            use_cuda=args.cuda,
        )
    except Exception as e:  # noqa: BLE001 - preserve the CLI's single-line failure protocol for the parent
        print(f"FAILED: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
