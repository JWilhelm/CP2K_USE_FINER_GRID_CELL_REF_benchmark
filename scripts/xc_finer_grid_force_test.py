#!/usr/bin/env python3
# Do CP2K forces equal the derivative of the total energy with XC on the finer grid (USE_FINER_GRID)? (0157, 1 Dec 2026)
# In the 12 A Phonopy supercells, E(+d) - E(-d) of opposite displacements differs from the force work by up to 48 meV and the energy
# curvature from the force constant by 2-7 % for every crystal with USE_FINER_GRID, but by <= 0.1 meV / 0.1 % for the crystals on the
# normal XC grid (energy_force_consistency.py). Test in the relaxed primitive cell: one atom moved by delta along a direction,
# finite-difference energy derivative against the analytic force, for XC on the finer grid and on the normal grid.
# usage: xc_finer_grid_force_test.py write <restart file> <test folder> <atom (1-based)> <dx> <dy> <dz>   (queue lines on stdout)
#        (append "cutoff_scan" to write the CUTOFF_SCAN settings instead)
#        xc_finer_grid_force_test.py write_system <Si2 | H2O> <test folder> [<CELL_REF / CELL, default 1>]   (queue lines on stdout)
# Cause (2 Dec 2026): pw_env_rebuild (pw_env_methods.F) moves every plane-wave pool from CELL_REF to the actual cell with
# pw_grid_change, but not the finer XC pool; with CELL_REF != CELL the finer-grid E_xc uses the G vectors and volume of CELL_REF.
#        xc_finer_grid_force_test.py analyse <test folder> <atom (1-based)> <dx> <dy> <dz>
import os
import re
import sys

import numpy as np

import zpc

DELTAS = [-0.01, -0.005, 0.0, 0.005, 0.01]  # Angstrom
SETTINGS = {"gpw1600_finer": (1600, True), "gpw1600": (1600, False), "gpw3200": (3200, False)}
# CUTOFF scan with the finer grid: does E_xc approach the converged normal-grid value? (written with write ... cutoff_scan)
CUTOFF_SCAN = {"gpw3200_finer": (3200, True), "gpw6400_finer": (6400, True), "gpw6400": (6400, False)}


def displaced_input(restart, cutoff, finer, atom, shift):
    text = re.sub(r"^ *&MOTION\n.*?^ *&END MOTION\n", "", open(restart).read(), flags=re.S | re.M)
    text = re.sub(r"^( *&EXT_RESTART\n.*?^ *&END EXT_RESTART\n)", "", text, flags=re.S | re.M)
    text = re.sub(r"RUN_TYPE +\S+", "RUN_TYPE ENERGY_FORCE", text)
    text = re.sub(r"^( *)CUTOFF +\S+", rf"\g<1>CUTOFF {cutoff}", text, count=1, flags=re.M)
    text = re.sub(r"^ *&XC_GRID\n.*?^ *&END XC_GRID\n", "", text, flags=re.S | re.M)
    if finer:
        text = re.sub(r"^( *)&XC\n", r"\g<1>&XC\n\g<1>  &XC_GRID\n\g<1>    USE_FINER_GRID T\n\g<1>  &END XC_GRID\n", text,
                      count=1, flags=re.M)
    lines = text.split("\n")
    first = next(k for k, line in enumerate(lines) if line.strip() == "&COORD") + 1
    fields = lines[first + atom - 1].split()
    position = np.array([float(v) for v in fields[1:4]]) + shift
    lines[first + atom - 1] = "       %s %22.14f %22.14f %22.14f" % (fields[0], *position)
    return "\n".join(lines)


# small systems built with zpc.cp2k_input (PBE-D3, TZV2P-MOLOPT-PBE-GTH): cell (A), atoms (A), k mesh (None: Gamma point only, no
# &KPOINTS section), displaced atom (1-based), direction
SYSTEMS = {
    "Si2": ([[0.0, 2.735, 2.735], [2.735, 0.0, 2.735], [2.735, 2.735, 0.0]],
            [("Si", (0.0, 0.0, 0.0)), ("Si", (1.3675, 1.3675, 1.3675))], (6, 6, 6), 1, (1.0, 1.0, 1.0)),
    "H2O": ([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
            [("O", (5.0, 5.0, 5.0)), ("H", (5.757, 5.586, 5.0)), ("H", (4.243, 5.586, 5.0))], None, 1, (0.0, 1.0, 0.0)),
}


def system_input(name, cutoff, finer, shift, cell_ref_scale):
    cell, atoms, kmesh, atom, _ = SYSTEMS[name]
    atoms = [(el, tuple(np.array(p) + (shift if k == atom - 1 else 0.0))) for k, (el, p) in enumerate(atoms)]
    cell_ref = (cell_ref_scale * np.array(cell)).tolist()
    text = zpc.cp2k_input(name, "ENERGY_FORCE", name, cell, atoms, kmesh or (1, 1, 1), cell_ref, cutoff=cutoff,
                          xc_finer_grid=finer)
    if kmesh is None:
        text = re.sub(r"^ *&KPOINTS\n.*?^ *&END KPOINTS\n", "", text, flags=re.S | re.M)
    return text


def write_system(name, folder, cell_ref_scale):
    _, _, _, atom, direction = SYSTEMS[name]
    u = np.array(direction) / np.linalg.norm(direction)
    for setting, delta, d, stem in runs(folder):
        os.makedirs(d, exist_ok=True)
        cutoff, finer = SETTINGS[setting]
        with open(f"{d}/{stem}.inp", "w") as f:
            f.write(system_input(name, cutoff, finer, delta * u, cell_ref_scale))
        print(f"{os.path.abspath(d)} {stem}.inp 32")


def energy_terms(out_file):
    """Hartree, exchange-correlation and core Hamiltonian energy (eV) of the last SCF in a CP2K output."""
    text = open(out_file).read()
    return [float(re.findall(rf"{label}:\s+(\S+)", text)[-1]) * zpc.HARTREE_EV
            for label in ("Hartree energy", "Exchange-correlation energy", "Core Hamiltonian energy")]


def runs(folder, settings=SETTINGS):
    for setting in settings:
        for delta in DELTAS:
            yield setting, delta, f"{folder}/{setting}", f"d{delta:+.3f}"


def write(restart, folder, atom, direction, settings=SETTINGS):
    for setting, delta, d, stem in runs(folder, settings):
        os.makedirs(d, exist_ok=True)
        cutoff, finer = settings[setting]
        with open(f"{d}/{stem}.inp", "w") as f:
            f.write(displaced_input(restart, cutoff, finer, atom, delta * direction))
        print(f"{os.path.abspath(d)} {stem}.inp 32")


def analyse(folder, atom, direction):
    print("setting          dE/dx (finite difference, +-0.005 / +-0.01 A)   -F.u at 0   E curvature   -dF.u/dx   [eV/A, eV/A^2]")
    settings = {**SETTINGS, **CUTOFF_SCAN}
    for setting in settings:
        if not os.path.isdir(f"{folder}/{setting}"):
            continue
        e, f, terms = {}, {}, {}
        for _, delta, d, stem in runs(folder, settings):
            if not d.endswith(setting):
                continue
            out = f"{d}/{stem}.out"
            n_atoms = len(re.findall(r"^\s*FORCES\|\s+\d+\s", open(out).read(), re.M)) or None
            e[delta] = zpc.cp2k_energy(out) * zpc.HARTREE_EV
            f[delta] = zpc.cp2k_forces(out, n_atoms)[atom - 1] @ direction
            terms[delta] = np.array(energy_terms(out))
        slopes = [(e[h] - e[-h]) / (2 * h) for h in (0.005, 0.01)]
        curvature = (e[0.005] + e[-0.005] - 2 * e[0.0]) / 0.005**2
        force_constant = -(f[0.005] - f[-0.005]) / 0.01
        term_slopes = (terms[0.01] - terms[-0.01]) / 0.02
        print(f"{setting:16s} {slopes[0]:12.5f} {slopes[1]:12.5f}   {-f[0.0]:12.5f}   {curvature:10.3f}   {force_constant:10.3f}"
              f"   slopes Hartree / XC / core {term_slopes.round(4).tolist()}   E_xc(0) {terms[0.0][1]:.5f} eV")


if __name__ == "__main__":
    if sys.argv[1] == "write_system":
        write_system(sys.argv[2], sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else 1.0)
    elif sys.argv[1] == "write":
        u = np.array([float(v) for v in sys.argv[5:8]])
        write(sys.argv[2], sys.argv[3], int(sys.argv[4]), u / np.linalg.norm(u),
              CUTOFF_SCAN if sys.argv[8:9] == ["cutoff_scan"] else SETTINGS)
    else:
        u = np.array([float(v) for v in sys.argv[4:7]])
        analyse(sys.argv[2], int(sys.argv[3]), u / np.linalg.norm(u))
