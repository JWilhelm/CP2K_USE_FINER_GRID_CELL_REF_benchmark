#!/usr/bin/env python3
# Zero-point and thermal lattice expansion of the crystals of the RPA lattice-constant benchmark round 1 (0142) in the
# quasi-harmonic approximation (QHA), to turn measured lattice parameters into static-lattice values.
# Electronic structure: PBE-D3(BJ) with the settings of the 0142 DFT cell optimisations (UZH TZV2P-MOLOPT basis, GTH-PBE
# potentials, CUTOFF 1000 / REL_CUTOFF 60, k mesh ceil(30 A / |a_i|) made odd); plain PBE for TlCl and TlBr as in 0142
# (D3(BJ) energy of Tl oscillates with the volume). Phonon supercells: CUTOFF 1600, because at 1000 the forces of a
# displaced F atom are not translation invariant (LiF: sum of all forces 39 % of the force on the displaced atom, 2 % at 1600),
# and XC on the finer grid (USE_FINER_GRID): without it the sum is 34-75 % for displaced Na (NaCl), with it 5 %. H, Li, Be: GTH-PBE pseudopotentials here (the RPA runs are all-electron).
# Lattice strains x_i (relative change of lattice parameter i) are applied as F = sum_i (1 + x_i) e_i e_i^T to the PBE-D3
# minimum cell: cubic crystals one parameter (isotropic), hexagonal / trigonal / tetragonal two (in-plane a, axis c),
# orthorhombic three. At every strain point the atoms are relaxed at fixed cell (static energy E(x)); at the phonon points
# Phonopy finite displacements give F_vib(x, T); the minimum of E(x) + F_vib(x, T) gives x(T).
# usage (Otus, run folder 0157):
#   zpc.py cellopt <crystal> ...               PBE-D3 cell optimisation from the experimental structure -> cellopt/<crystal>/
#   zpc.py static <crystal> ...                internal relaxation on the strain grid -> static/<crystal>/<point>/geo.inp
#   zpc.py static_from_relaxed_point <crystal> <source point> <point> ...   same, started from the relaxed source point
#   zpc.py phonon <width> <disp> <crystal> ... displaced supercells, smallest supercell whose three perpendicular widths are
#                                              >= <width> (A; one value or w1xw2xw3), displacement <disp> (A)
#                                              -> phonon_w<width>_d<disp>/<crystal>/<point>/
#   zpc.py qha <phonon folder> <crystal> ...   F_vib(x, T) and minima of E + F_vib -> <phonon folder>/<crystal>/qha.json
# Every step that writes CP2K inputs appends "<directory> <input> <MPI ranks>" lines to tasks_new.txt for run_farm.sbatch.
import glob
import itertools
import json
import math
import os
import re
import sys

import numpy as np

from make_inputs import XC, restart_structure, structure, uzh_valence

RUN = os.path.dirname(os.path.abspath(__file__))
BASIS_FILE = "/scratch/hpc-prf-metdyn/eprop2d1_Jan/54_Claude/gw_p43_rpa_rirs_small_cell_full_kp/0000_build_otus_forces/source/data/BASIS_MOLOPT_UZH"
HARTREE_EV = 27.211386245988
BOHR_A = 0.529177210903
KJMOL_EV = 1.0 / 96.48533212

CUBIC = ["AgBr", "AgCl", "AlAs", "AlP", "Ar", "BaHfO3", "BaZrO3", "Be2C", "BeS", "CaF2", "CaO", "CdTe", "CsI", "CuCl", "CuI",
         "GaAs", "InP", "KBr", "KTaO3", "Kr", "LiCl", "LiF", "LiH", "Mg2Ge", "MgS", "NaCl", "NaF", "Ne", "PbS", "RbF", "RbI",
         "RuS2", "ScN", "SrO", "SrTiO3", "TlBr", "TlCl", "Xe", "YN", "ZnS", "ZnSe"]
UNIAXIAL = ["Bi2Se3", "Bi2Te3", "BiI3", "GaS", "GaSe", "InSe", "MgOH2_brucite", "MoS2", "MoSe2", "MoTe2", "PbI2",
            "PbO_litharge", "PdO", "PtS2", "SnS2", "SnSe2", "WS2", "WSe2", "XeF2", "ZrSe2", "h_bn", "ice_xi"]
ORTHORHOMBIC = ["MoO3", "black_p"]
RHOMBOHEDRAL = ["Bi2Se3", "Bi2Te3", "BiI3", "InSe"]  # primitive rhombohedral cell, axis c along A + B + C
WIDE_GRID = ["Ne", "Ar", "Kr", "Xe", "LiH"]  # large zero-point expansion: wider strain range
# XeF2: harmonic estimate of the thermal expansion of a at 295 K +2.8 % (outside the standard +1.5 %): a up to +5 %
WIDE_GRID_IN_PLANE = ["XeF2"]
# cubic crystals whose thermal part moved by more than 0.02 % when one of the four phonon points was left out (1 Dec 2026):
# fifth phonon point at +3 %
CUBIC_FIFTH_POINT = ["AgBr", "AgCl", "CuCl", "KBr", "KTaO3", "LiF", "NaF", "PbS", "RbF", "ScN", "SrTiO3"]
# compressed-c phonon point at -1 % instead of -2 %: SnSe2 at c -2 % has a zone-boundary instability (-3.5 THz, 12 A supercell;
# a Se displacement along -z lowers the energy by 9 meV), the other four phonon points have none; with c -1 % the
# thermal part of c changed from +0.51 to -0.02 %, so c +1 and +3 % are added as well
C_COMPRESSION_UNSTABLE = ["SnSe2"]
# phonon supercells at CUTOFF 1600 except these (sum of all forces of a displaced supercell / force on the displaced atom:
# Ne 1.2 at 1600, 0.15 at 3200 for +6 % strain, 0.01 at 4800; Ar, Kr, Xe 0.000 at 3200; MgS 0.25-0.60 at 1600;
# RbF 0.11-0.17 at 1600, now GAPW)
PHONON_CUTOFF = {"Ar": 3200, "Kr": 3200, "Xe": 3200, "Mg2Ge": 1600, "MgS": 1600}  # Mg2Ge, MgS: GAPW 12 A finished at 1600 Ry
# GAPW for every run (statics and phonons) of the Mg crystals: the hard 2s2p semicore density of GTH-PBE-q10 Mg gives an egg-box
# force on the plane-wave grid. Mg2Ge 12 A supercell with displaced Mg, change of the force on Mg atoms under a rigid shift of the
# whole supercell by half a grid spacing, in % of the force on the displaced atom (largest over atoms > 5 A away / displaced atom):
# GPW 2400 Ry 12.6 / 1.4, 3200 Ry 8.2 / 0.9, 4800 Ry 4.8 / 0.2; GAPW 1600 Ry 0.00 / 0.00 (test_mg2ge_force_sum/, 1 Dec 2026).
# XC density smoothing was rejected: it moves the PBE-D3 a0 of Mg2Ge by -1.4 % (test_xc_smoothing/). Same test for other crystals
# (egg_box_shift_test.py, test_egg_box/, largest change on the neighbours within 5 A of the displaced atom, GPW 1600 Ry): LiF 2.7 %,
# PbO 0.53 % (every O atom 0.0011 eV/A), RbF 2.1 % at 2400 Ry, GAPW 0.00 %; AlP 0.00 %, NaCl 0.28 % (displaced Na), CaO 0.12 %
# stay GPW. Limit 0.5 %. All fluorides GAPW (both tested ones failed; router, 1 Dec 2026).
# Shift test with the perfect supercell subtracted (as in the phonon fit), 1 Dec 2026: BaHfO3 0.59 % (displaced Hf) -> GAPW.
# Ne: GPW 4800 Ry 2.22 % (displaced atom), GAPW 600/1000 Ry 0.00 % (test_gapw_cutoff/Ne_*).
GAPW = ["Mg2Ge", "MgS", "MgOH2_brucite", "LiF", "PbO_litharge", "RbF", "NaF", "CaF2", "XeF2", "BaHfO3", "Ne"]
# XC on the normal grid: Bi2Se3 at CUTOFF 1600, displaced Bi, sum of forces 0.000 with and without the finer XC grid, force on
# the displaced atom 0.160 vs 0.161 eV/A, half the run time (grid_test6)
PHONON_XC_NORMAL_GRID = ["Bi2Se3", "Bi2Te3", "InSe"]
# plain PBE: D3(BJ) energy of Tl oscillates with the volume (0142); D3(BJ) binds LiH by 0.31 eV per formula unit and
# contracts the cell by 6 % (a 3.84 vs 4.08 A exp.). PBE-D4 is no way out (d4_tl_lih_test/, cell optimisations): TlCl a 3.958 A
# (PBE 3.906, exp 3.834: D4 expands the lattice like D3), TlBr 4.014 (PBE 4.058, exp 3.986), LiH 3.960 (PBE 4.007)
PLAIN_PBE = ["TlBr", "TlCl", "LiH"]
# Fermi-Dirac smearing (electronic temperature, K): PdO has no PBE gap (left out of the 0142 PBE-D3 runs for that reason); the
# PBE gap of GaAs closes at +2 % strain (SCF does not converge with fixed occupations); black P: the undisplaced phonon supercell
# does not converge with fixed occupations (density residual stays at 8e-4, occupation flips at the near-zero PBE-D3 gap).
# Smearing on all points (static and phonon) of these crystals for a consistent E(x) and F_vib(x). GaAs and PdO: 500 and 200 K
# give corrections within 0.011 %; black P: zero-point / thermal expansion of a 0.336/0.163 % at 500 K, 0.293/0.133 at 200 K,
# 0.274/0.110 at 100 K, 0.261/0.085 at 50 K (smear*_test/), so black P runs at 50 K, the lowest temperature computed
# ZrSe2: at c -2 % the undisplaced and one displaced 12 A supercell do not converge with fixed occupations (density residual
# stays at 1.5e-3 for 300 steps, energy fixed to 1e-7 Ha; 1 Dec 2026), the 8 A ones do: 50 K as for black P.
FERMI_DIRAC_TEMPERATURE = {"PdO": 500, "GaAs": 500, "black_p": 50, "ZrSe2": 50}
# PBE-D4: in MoO3 the D3 coordination number of Mo (6.3-6.6) lies halfway between the only two Mo reference values (1.94,
# 11.06), where the D3 weights switch C6(Mo) from 502 to 337 a.u. within 0.05 A of atomic motion: the D3(BJ) energy jumps by
# 0.6 eV (same in CP2K and s-dftd3 1.4.0); D4 changes by 7 meV for the same two geometries (d3_jump_test/)
PBE_D4 = ["MoO3"]
# crystal: name in real_crystals.py; no PBE-D3 cell in 0142 or 0120 (LiH, PdO), PBE-D4 (MoO3)
OWN_CELLOPT = {"LiH": "LiH", "PdO": "PdO", "MoO3": "MoO3"}

# temperature (K) of the experimental lattice parameters of lattice_table.csv (0142) and of the 0141 table
T_EXP = {name: 295.0 for name in CUBIC + UNIAXIAL + ORTHORHOMBIC}
T_EXP.update({"Ne": 4.0, "Ar": 4.0, "Kr": 4.0, "Xe": 4.0, "black_p": 293.0, "ice_xi": 10.0})


def lattice_kind(name):
    return "cubic" if name in CUBIC else "uniaxial" if name in UNIAXIAL else "orthorhombic"


def parameter_names(name):
    return {"cubic": ["a"], "uniaxial": ["a", "c"], "orthorhombic": ["a", "b", "c"]}[lattice_kind(name)]


def reference_structure(name):
    """PBE-D3 (PLAIN_PBE: PBE, PBE_D4: PBE-D4) minimum cell (rows, A) and atoms of the crystal."""
    if name in OWN_CELLOPT:
        return restart_structure(f"{RUN}/cellopt/{name}/cellopt-1.restart")
    xc = "pbe" if name in PLAIN_PBE else "pbed3"
    return restart_structure(f"{RUN}/pbed3_cells/{xc}_{name}-1.restart")


def strain_axes(name, cell):
    """Orthonormal directions e_i of the lattice parameters and their lengths p_i in the reference cell."""
    a, b, c = (np.array(v) for v in cell)
    kind = lattice_kind(name)
    if kind == "cubic":
        return None, [np.linalg.det(np.array(cell)) ** (1.0 / 3.0)]
    if kind == "uniaxial":
        axis = a + b + c if name in RHOMBOHEDRAL else c
        a_hex = a - b if name in RHOMBOHEDRAL else a
        return [None, axis / np.linalg.norm(axis)], [np.linalg.norm(a_hex), np.linalg.norm(axis)]
    vectors = [a + b, b - a, c] if name == "black_p" else [a, b, c]  # black P: C-centred primitive cell
    q, _ = np.linalg.qr(np.array(vectors).T)
    axes = [q[:, i] * np.sign(q[:, i] @ v) for i, v in enumerate(vectors)]
    return axes, [np.linalg.norm(v) for v in vectors]


def deformation(name, cell, x):
    axes, _ = strain_axes(name, cell)
    kind = lattice_kind(name)
    if kind == "cubic":
        return (1.0 + x[0]) * np.eye(3)
    if kind == "uniaxial":
        n = axes[1]
        return (1.0 + x[0]) * (np.eye(3) - np.outer(n, n)) + (1.0 + x[1]) * np.outer(n, n)
    return sum((1.0 + xi) * np.outer(e, e) for xi, e in zip(x, axes))


def strain_grid(name):
    """Static-energy grid and phonon points (tuples of x_i)."""
    kind = lattice_kind(name)
    if kind == "cubic":
        if name in WIDE_GRID:
            return [(round(v, 4),) for v in np.arange(-0.02, 0.0801, 0.01)], [(round(v, 4),) for v in np.arange(-0.01, 0.0601, 0.01)]
        points = [(v,) for v in (-0.01, 0.0, 0.01, 0.02)] + ([(0.03,)] if name in CUBIC_FIFTH_POINT else [])
        return [(round(v, 4),) for v in np.arange(-0.01, 0.0301, 0.005)], points
    if kind == "uniaxial":
        a_max = 0.0501 if name in WIDE_GRID_IN_PLANE else 0.0151
        grid = list(itertools.product([round(v, 4) for v in np.arange(-0.01, a_max, 0.005)],
                                      [round(v, 4) for v in np.arange(-0.02, 0.0301, 0.01)]))
        # five points along each axis, all on the static grid (the phonons need the relaxed atoms): a -1, 0, +0.5, +1, +1.5 %
        # (the side of thermal expansion), c -2, -1, 0, +2, +3 %; with three points per axis the curvature of F_vib changed
        # the thermal part by up to 0.5 % and could not be checked (leave-one-point-out, 1 Dec 2026)
        a_values = [-0.01, 0.005, 0.01, 0.015] if name not in WIDE_GRID_IN_PLANE else [-0.01, 0.01, 0.02, 0.03, 0.04]
        c_values = [-0.02, -0.01, 0.02, 0.03]
        if name in C_COMPRESSION_UNSTABLE:  # c -1 % instead of -2 %, plus c +1 %
            c_values = [-0.01, 0.01, 0.02, 0.03]
        points = [(0.0, 0.0)] + [(v, 0.0) for v in a_values] + [(0.0, v) for v in c_values]
        return grid, points
    steps = [0.01, 0.02, 0.01]  # axis b is the stacking axis of MoO3 and black P
    grid = list(itertools.product(*[[round(s * k, 4) for k in (-1, 0, 1, 2)] for s in steps]))
    # star of five values along each axis, -2 to +2 steps; the -2 step points lie outside the static grid and are relaxed on
    # their own (write_static), MoO3 b -4 % from the relaxed b -2 % point (write_static_from_relaxed_point)
    star = [(0.0, 0.0, 0.0)] + [tuple(k * steps[i] if j == i else 0.0 for j in range(3)) for i in range(3) for k in (-2, -1, 1, 2)]
    return grid, star


def grid_cell(name, cell):
    """CELL_REF of every run of a crystal: the reference cell stretched to the largest strain of the grid, so that all strain
    points use the same plane-wave grid (a grid change between neighbouring strains shifted E(x) of NaCl by 0.24 mHa) with
    an effective cutoff >= 1000 Ry."""
    grid, _ = strain_grid(name)
    f_mat = deformation(name, cell, np.array(grid).max(axis=0))
    return [list(f_mat @ np.array(v)) for v in cell]


def point_label(name, x):
    return "_".join(f"x{p}{v:+.3f}" for p, v in zip(parameter_names(name), x))


def kmesh_odd(cell, length=30.0):
    return [k + 1 - k % 2 for k in (math.ceil(length / np.linalg.norm(v)) for v in cell)]


def cp2k_input(project, run_type, name, cell, atoms, kmesh, cell_ref, cutoff=1000, cell_symmetry=None, xc_finer_grid=False,
               extended_fft_lengths=False):
    xc_key = "pbe" if name in PLAIN_PBE else "pbed4" if name in PBE_D4 else "pbed3"
    family, xc_section = XC[xc_key]
    kinds = ""
    for el in sorted({el for el, _ in atoms}):
        q = uzh_valence(el, family, BASIS_FILE)
        kinds += f"    &KIND {el}\n      BASIS_SET TZV2P-MOLOPT-{family}-GTH-q{q}\n      POTENTIAL GTH-{family}-q{q}\n    &END KIND\n"
    coords = "".join("      %-3s %20.14f %20.14f %20.14f\n" % (el, *p) for el, p in atoms)
    motion = {"GEO_OPT": "&MOTION\n  &GEO_OPT\n    KEEP_SPACE_GROUP T\n    MAX_ITER 200\n    MAX_FORCE 5.0E-5\n  &END GEO_OPT\n&END MOTION\n",
              "CELL_OPT": "&MOTION\n  &CELL_OPT\n    KEEP_SPACE_GROUP T\n    MAX_ITER 100\n    PRESSURE_TOLERANCE 1.0\n"
                          "    EXTERNAL_PRESSURE 0.0\n  &END CELL_OPT\n&END MOTION\n",
              "ENERGY_FORCE": ""}[run_type]
    # GAPW: the Broyden mixing must include the one-centre density coefficients (GMIX_P), otherwise the SCF of LiF takes 106 instead
    # of 22 steps and RbF, XeF2 do not converge in 300 (test_gapw_cutoff/LiF_600_mixing, RbF_static_gmix_p; 1 Dec 2026)
    gmix_p = "        GMIX_P\n" if name in GAPW else ""
    smear = (f"      &SMEAR ON\n        METHOD FERMI_DIRAC\n        ELECTRONIC_TEMPERATURE {FERMI_DIRAC_TEMPERATURE[name]}\n"
             "      &END SMEAR\n      ADDED_MOS 40\n" if name in FERMI_DIRAC_TEMPERATURE else "")
    return f"""&GLOBAL
  PROJECT {project}
  PRINT_LEVEL MEDIUM
  RUN_TYPE {run_type}
{'  EXTENDED_FFT_LENGTHS T' + chr(10) if extended_fft_lengths else ''}&END GLOBAL
{motion}&FORCE_EVAL
{"  STRESS_TENSOR ANALYTICAL" + chr(10) if run_type == "CELL_OPT" else ""}  &DFT
    BASIS_SET_FILE_NAME BASIS_MOLOPT_UZH
    POTENTIAL_FILE_NAME POTENTIAL_UZH
    &KPOINTS
      SCHEME MONKHORST-PACK {kmesh[0]} {kmesh[1]} {kmesh[2]}
      PARALLEL_GROUP_SIZE -1
    &END KPOINTS
    &MGRID
      CUTOFF {cutoff}
      REL_CUTOFF 60
    &END MGRID
    &QS
      METHOD {"GAPW" if name in GAPW else "GPW"}
      EPS_DEFAULT 1.0E-14
    &END QS
    &SCF
      EPS_SCF 1.0E-08
      MAX_SCF 300
{smear}      &MIXING
        METHOD BROYDEN_MIXING
        ALPHA 0.2
        BETA 0.5
        NBUFFER 32
{gmix_p}      &END MIXING
      &PRINT
        &RESTART OFF
        &END RESTART
      &END PRINT
    &END SCF
    &XC
{'      &XC_GRID' + chr(10) + '        USE_FINER_GRID T' + chr(10) + '      &END XC_GRID' + chr(10) if xc_finer_grid else ''}{xc_section}    &END XC
  &END DFT
  &PRINT
    &FORCES ON
    &END FORCES
  &END PRINT
  &SUBSYS
    &CELL
      A {cell[0][0]:20.14f} {cell[0][1]:20.14f} {cell[0][2]:20.14f}
      B {cell[1][0]:20.14f} {cell[1][1]:20.14f} {cell[1][2]:20.14f}
      C {cell[2][0]:20.14f} {cell[2][1]:20.14f} {cell[2][2]:20.14f}
{f'      SYMMETRY {cell_symmetry}' + chr(10) if cell_symmetry else ''}      &CELL_REF
        A {cell_ref[0][0]:20.14f} {cell_ref[0][1]:20.14f} {cell_ref[0][2]:20.14f}
        B {cell_ref[1][0]:20.14f} {cell_ref[1][1]:20.14f} {cell_ref[1][2]:20.14f}
        C {cell_ref[2][0]:20.14f} {cell_ref[2][1]:20.14f} {cell_ref[2][2]:20.14f}
      &END CELL_REF
    &END CELL
    &COORD
{coords}    &END COORD
{kinds}  &END SUBSYS
&END FORCE_EVAL
"""


def ranks_for(n_atoms):
    return 8 if n_atoms <= 4 else 16 if n_atoms <= 16 else 48 if n_atoms <= 96 else 96


def add_task(directory, inp, ranks):
    with open(f"{RUN}/tasks_new.txt", "a") as f:
        f.write(f"{directory} {inp} {ranks}\n")


def write_cellopt(name):
    """PBE-D3 (PLAIN_PBE: PBE, PBE_D4: PBE-D4) cell optimisation. Cubic crystals in the conventional cell with SYMMETRY CUBIC: in the fcc primitive cell
    KEEP_SPACE_GROUP did not keep LiH cubic (triangular distortion, volume -13 %)."""
    import spglib
    cell, atoms = structure(OWN_CELLOPT[name])
    symmetry = None
    if name in CUBIC:
        numbers = {el: i + 1 for i, el in enumerate(sorted({el for el, _ in atoms}))}
        symbols = {i: el for el, i in numbers.items()}
        frac = np.linalg.solve(np.array(cell).T, np.array([r for _, r in atoms]).T).T
        conv_cell, conv_frac, conv_numbers = spglib.standardize_cell(
            (cell, frac, [numbers[el] for el, _ in atoms]), to_primitive=False, no_idealize=False)
        cell = conv_cell.tolist()
        atoms = [(symbols[n], list(np.array(p) @ conv_cell)) for p, n in zip(conv_frac, conv_numbers)]
        symmetry = "CUBIC"
    d = f"{RUN}/cellopt/{name}"
    os.makedirs(d, exist_ok=True)
    with open(f"{d}/cellopt.inp", "w") as f:
        f.write(cp2k_input("cellopt", "CELL_OPT", name, cell, atoms, kmesh_odd(cell), grid_cell(name, cell),
                           cell_symmetry=symmetry))
    add_task(d, "cellopt.inp", ranks_for(len(atoms)))


def strain_points_to_relax(name):
    """Static grid plus the phonon points outside it (orthorhombic -2 steps): their relaxed atoms are needed for the phonons,
    their energies do not enter the E(x) fit."""
    grid, points = strain_grid(name)
    return grid + [x for x in points if x not in grid]


def write_static(name):
    """Relaxation inputs for every strain point without a finished relaxation."""
    cell, atoms = reference_structure(name)
    for x in strain_points_to_relax(name):
        if os.path.exists(f"{RUN}/static/{name}/{point_label(name, x)}/geo.out") and \
                "PROGRAM ENDED" in open(f"{RUN}/static/{name}/{point_label(name, x)}/geo.out").read():
            continue
        f_mat = deformation(name, cell, x)
        cell_x = [list(f_mat @ np.array(v)) for v in cell]
        atoms_x = [(el, list(f_mat @ np.array(r))) for el, r in atoms]
        d = f"{RUN}/static/{name}/{point_label(name, x)}"
        os.makedirs(d, exist_ok=True)
        with open(f"{d}/geo.inp", "w") as f:  # k mesh of the reference cell at every strain (no jumps in E(x))
            f.write(cp2k_input("geo", "GEO_OPT", name, cell_x, atoms_x, kmesh_odd(cell), grid_cell(name, cell)))
        add_task(d, "geo.inp", ranks_for(len(atoms)))


def write_static_from_relaxed_point(name, source_label, labels):
    """Internal relaxation at the strain points <labels>, started from the fractional coordinates of the relaxed point
    <source_label> instead of the affinely strained reference. MoO3: with the stacking axis compressed by 2 % the affine start
    lies 0.74 eV above the relaxed energy and half of these points ended in a local minimum 0.6 eV above the smooth E(x)."""
    reference_cell = reference_structure(name)[0]
    source_cell, source_atoms = restart_structure(f"{RUN}/static/{name}/{source_label}/geo-1.restart")
    source_frac = np.linalg.solve(np.array(source_cell).T, np.array([r for _, r in source_atoms]).T).T
    for x in [x for x in strain_points_to_relax(name) if point_label(name, x) in labels]:
        f_mat = deformation(name, reference_cell, x)
        cell_x = np.array([f_mat @ np.array(v) for v in reference_cell])
        atoms_x = [(el, list(frac @ cell_x)) for (el, _), frac in zip(source_atoms, source_frac)]
        d = f"{RUN}/static/{name}/{point_label(name, x)}"
        os.makedirs(d, exist_ok=True)
        with open(f"{d}/geo.inp", "w") as f:
            f.write(cp2k_input("geo", "GEO_OPT", name, cell_x.tolist(), atoms_x, kmesh_odd(reference_cell),
                               grid_cell(name, reference_cell)))
        add_task(d, "geo.inp", ranks_for(len(atoms_x)))


def cp2k_energy(out_file):
    values = re.findall(r"ENERGY\| Total FORCE_EVAL \( QS \) energy \[hartree\]\s+(\S+)", open(out_file).read())
    return float(values[-1])


def cp2k_forces(out_file, n_atoms):
    """Forces (eV/A) of the last force evaluation in a CP2K output."""
    text = open(out_file).read()
    rows = re.findall(r"^\s*FORCES\|\s+(\d+)\s+(-?\d\.\d+E[+-]\d+)\s+(-?\d\.\d+E[+-]\d+)\s+(-?\d\.\d+E[+-]\d+)", text, re.M)
    if not rows:  # older layout: "ATOMIC FORCES in [a.u.]" block
        block = text[text.rindex("ATOMIC FORCES in [a.u.]"):]
        rows = [(m[0], m[1], m[2], m[3]) for m in re.findall(
            r"^\s*(\d+)\s+\d+\s+\S+\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*$", block, re.M)][:n_atoms]
    forces = np.array([[float(v) for v in r[1:]] for r in rows[-n_atoms:]])
    assert forces.shape == (n_atoms, 3), out_file
    return forces * HARTREE_EV / BOHR_A


def relaxed_structure(name, x):
    d = f"{RUN}/static/{name}/{point_label(name, x)}"
    assert "PROGRAM ENDED" in open(f"{d}/geo.out").read(), d
    return restart_structure(f"{d}/geo-1.restart")


def perpendicular_widths(lattice):
    volume = abs(np.linalg.det(lattice))
    return [volume / np.linalg.norm(np.cross(lattice[(i + 1) % 3], lattice[(i + 2) % 3])) for i in range(3)]


def supercell_matrix(cell, widths):
    """Smallest supercell (diagonal multiples of the primitive cell or of a centred conventional cell) whose perpendicular
    widths are >= widths (three values, A; along the cell vectors of the candidate); ties go to the larger smallest width."""
    lattice = np.array(cell)
    centred = [np.eye(3, dtype=int), np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]]), np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]),
               np.array([[1, -1, 0], [0, 1, -1], [1, 1, 1]]), np.array([[1, 1, 0], [-1, 1, 0], [0, 0, 1]])]
    best = None
    for t in centred:
        conventional = t @ lattice
        n = [max(1, math.ceil(w / h - 1e-6)) for w, h in zip(widths, perpendicular_widths(conventional))]
        m = np.diag(n) @ t
        if np.linalg.det(m) < 0:
            m = -m
        size = round(np.linalg.det(m))
        key = (size, -min(perpendicular_widths(m @ lattice)))
        if best is None or key < best[0]:
            best = (key, m)
    return best[1]


def write_phonon(name, width_text, disp):
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms
    _, points = strain_grid(name)
    reference_cell = reference_structure(name)[0]
    m = supercell_matrix(reference_cell, [float(w) for w in width_text.split("x")] * (3 if "x" not in width_text else 1))  # supercell and its k mesh fixed by the reference cell for all strains
    kmesh = kmesh_odd((m @ np.array(reference_cell)).tolist())
    supercell_grid = (m @ np.array(grid_cell(name, reference_cell))).tolist()
    # GAPW phonons at 600 Ry: shift test 0.00 % for Mg2Ge and LiF, static a0 equal within 0.01 mA from 600 to 1600 Ry
    # (test_gapw_cutoff/, 1 Dec 2026)
    cutoff = PHONON_CUTOFF.get(name, 600 if name in GAPW else 1600)
    # points of the finest grid (XC finer grid: 4 x cutoff) along the longest supercell vector; above 1024 (end of the CP2K FFT
    # length table) CP2K needs the FFT library lengths (Kr, Xe at 3200)
    xc_finer_grid = name not in PHONON_XC_NORMAL_GRID
    finest_cutoff = 4.0 * cutoff if xc_finer_grid else cutoff
    extended_fft = max(np.linalg.norm(v) for v in supercell_grid) / BOHR_A * math.sqrt(finest_cutoff) / math.pi > 1024
    for x in points:
        cell, atoms = relaxed_structure(name, x)
        unit = PhonopyAtoms(symbols=[el for el, _ in atoms], cell=cell, positions=[r for _, r in atoms])
        phonon = Phonopy(unit, supercell_matrix=m.T)  # Phonopy: supercell rows = M^T (unit rows); here rows = m (unit rows)
        phonon.generate_displacements(distance=disp)
        d = f"{RUN}/phonon_w{width_text}_d{disp:g}/{name}/{point_label(name, x)}"
        os.makedirs(d, exist_ok=True)
        phonon.save(f"{d}/phonopy_disp.yaml")
        supercells = [phonon.supercell] + phonon.supercells_with_displacements
        for i, sc in enumerate(supercells):
            sc_cell = sc.cell.tolist()
            sc_atoms = list(zip(sc.symbols, sc.positions.tolist()))
            with open(f"{d}/sc{i:03d}.inp", "w") as f:
                f.write(cp2k_input(f"sc{i:03d}", "ENERGY_FORCE", name, sc_cell, sc_atoms, kmesh, supercell_grid,
                                    cutoff=cutoff, xc_finer_grid=xc_finer_grid, extended_fft_lengths=extended_fft))
            add_task(d, f"sc{i:03d}.inp", ranks_for(len(sc_atoms)))
        print(f"{name:14s} {point_label(name, x):28s} supercell {m.tolist()} atoms {len(phonon.supercell.symbols):4d} "
              f"displacements {len(supercells) - 1}  k {kmesh}")


def free_energies(d, temperatures):
    """F_vib(T) (eV per primitive cell), smallest frequency (THz), fraction of imaginary modes on the q mesh and the
    largest |sum of all forces| / |force on the displaced atom| over the displaced supercells (translation invariance)."""
    import phonopy
    phonon = phonopy.load(f"{d}/phonopy_disp.yaml", produce_fc=False, log_level=0)
    n_atoms = len(phonon.supercell.symbols)
    perfect = cp2k_forces(f"{d}/sc000.out", n_atoms)
    outs = sorted(glob.glob(f"{d}/sc[0-9][0-9][0-9].out"))[1:]
    assert len(outs) == len(phonon.supercells_with_displacements), d
    phonon.forces = np.array([cp2k_forces(o, n_atoms) - perfect for o in outs])
    force_sum_ratio = max(np.linalg.norm(f.sum(axis=0)) / np.linalg.norm(f[disp["number"]])
                          for f, disp in zip(phonon.forces, phonon.dataset["first_atoms"]))
    phonon.produce_force_constants()
    phonon.symmetrize_force_constants()
    reciprocal = np.linalg.inv(phonon.primitive.cell).T
    mesh = [max(4, math.ceil(100.0 * np.linalg.norm(b))) for b in reciprocal.T]
    phonon.run_mesh(mesh)
    freqs = phonon.get_mesh_dict()["frequencies"]
    weights = phonon.get_mesh_dict()["weights"]
    imaginary = float(np.sum(weights[:, None] * (freqs < -0.05)) / (np.sum(weights) * freqs.shape[1]))
    phonon.run_thermal_properties(temperatures=temperatures)
    f_vib = np.array(phonon.get_thermal_properties_dict()["free_energy"]) * KJMOL_EV
    return f_vib, float(freqs.min()), imaginary, float(force_sum_ratio)


def polynomial_terms(x, degree):
    x = np.atleast_2d(x)
    columns = [np.ones(len(x))]
    for total in range(1, degree + 1):
        for powers in itertools.combinations_with_replacement(range(x.shape[1]), total):
            columns.append(np.prod([x[:, i] for i in powers], axis=0))
    return np.array(columns).T


def static_energies(name):
    """Strain grid (array) and static energies E(x) (eV) of a crystal."""
    grid, _ = strain_grid(name)
    return np.array(grid), np.array([cp2k_energy(f"{RUN}/static/{name}/{point_label(name, x)}/geo.out") for x in grid]) * HARTREE_EV


def vibrational_terms(x, x_points):
    """Basis of the F_vib(x) fit through the phonon points x_points. One lattice parameter: polynomial of degree 2 (up to four
    points) or 3. Several (star of points along each axis): F0 + sum_i (g_i x_i + h_i x_i^2 / 2), cross terms neglected;
    the x_i^2 term only for axes with at least three distinct point values, the x_i term only for axes with two or more."""
    x = np.atleast_2d(x)
    if x_points.shape[1] == 1:
        return polynomial_terms(x, 2 if len(x_points) <= 4 else 3)
    distinct = [len(set(np.round(x_points[:, i], 6))) for i in range(x_points.shape[1])]
    columns = [np.ones(len(x))]
    columns += [x[:, i] for i in range(x.shape[1]) if distinct[i] >= 2]
    columns += [x[:, i] ** 2 for i in range(x.shape[1]) if distinct[i] >= 3]
    return np.array(columns).T


def qha_minima(x_grid, energies, x_points, f_points, temperatures, model_points):
    """Static minimum x_static, minima x(T) of E(x) + F_vib(x, T) and rms of the E(x) fit. E(x): polynomial of degree 4 (one
    or two parameters) or 3 (three); F_vib: vibrational_terms of the point set model_points, fitted to the points x_points
    (a subset of model_points in the leave-one-point-out check, so that the model stays the same). Minima only inside the strain grid: outside, the polynomial fit
    of E(x) is an extrapolation (XeF2 at 295 K ran off to x ~ 1e40 with an unbounded Nelder-Mead); best point of a 9^dim
    scan of the grid box, then bounded L-BFGS-B."""
    from scipy.optimize import minimize
    degree = {1: 4, 2: 4, 3: 3}[x_grid.shape[1]]
    e_coef, *_ = np.linalg.lstsq(polynomial_terms(x_grid, degree), energies, rcond=None)
    e_rms = float(np.sqrt(np.mean((polynomial_terms(x_grid, degree) @ e_coef - energies) ** 2)))
    f_coef, *_ = np.linalg.lstsq(vibrational_terms(x_points, model_points), f_points, rcond=None)

    def static(x):
        return float(polynomial_terms(np.atleast_2d(x), degree) @ e_coef)

    def total(x, it):
        return static(x) + float(vibrational_terms(x, model_points) @ f_coef[:, it])

    bounds = list(zip(x_grid.min(axis=0), x_grid.max(axis=0)))

    def minimum_in_grid(fun, *args):
        scan = [np.array(x) for x in itertools.product(*[np.linspace(lo, hi, 9) for lo, hi in bounds])]
        start = min(scan, key=lambda x: fun(x, *args))
        return minimize(fun, start, args=args, method="L-BFGS-B", bounds=bounds, options={"ftol": 1e-15, "gtol": 1e-10}).x

    x_static = minimum_in_grid(static)
    x_t = np.array([minimum_in_grid(total, it) for it in range(len(temperatures))])
    return x_static, x_t, e_rms


def write_qha(folder, name):
    _, points = strain_grid(name)
    x_grid, energies = static_energies(name)
    temperatures = sorted({0.0, T_EXP[name]} | set(np.arange(0.0, 301.0, 10.0)))
    f_points, min_freq, imaginary, force_sum_ratio = [], [], [], []
    for x in points:
        f_vib, w_min, imag, sum_ratio = free_energies(f"{RUN}/{folder}/{name}/{point_label(name, x)}", temperatures)
        f_points.append(f_vib)
        min_freq.append(w_min)
        imaginary.append(imag)
        force_sum_ratio.append(sum_ratio)
    x_static, x_t, e_rms = qha_minima(x_grid, energies, np.array(points), np.array(f_points), temperatures, np.array(points))
    _, p_ref = strain_axes(name, reference_structure(name)[0])
    x_used = x_t[[0, temperatures.index(T_EXP[name])]]  # T = 0 and T_exp (rare gases melt far below 300 K)
    # a minimum on the grid boundary is reported as not inside
    inside = bool(np.all(x_used > x_grid.min(axis=0) + 1e-6) and np.all(x_used < x_grid.max(axis=0) - 1e-6))
    result = {"crystal": name, "parameters": parameter_names(name), "p_reference": list(map(float, p_ref)),
              "temperatures": temperatures, "T_exp": T_EXP[name], "x_static": x_static.tolist(), "x_T": x_t.tolist(),
              "static_fit_rms_meV": 1000.0 * e_rms, "min_frequency_THz": min_freq, "imaginary_fraction": imaginary,
              "force_sum_ratio": force_sum_ratio, "phonon_points": [list(x) for x in points],
              "f_vib_points_eV": [list(map(float, f)) for f in f_points],
              "minimum_inside_grid": inside, "phonon_folder": folder}
    with open(f"{RUN}/{folder}/{name}/qha.json", "w") as f:
        json.dump(result, f, indent=1)
    it_exp = temperatures.index(T_EXP[name])
    for i, p in enumerate(parameter_names(name)):
        zp = (1 + x_t[0, i]) / (1 + x_static[i]) - 1
        th = (1 + x_t[it_exp, i]) / (1 + x_t[0, i]) - 1
        print(f"{name:14s} {p}  zero-point {100 * zp:7.3f} %  thermal 0-{T_EXP[name]:.0f} K {100 * th:7.3f} %  "
              f"E fit rms {1000 * e_rms:.3f} meV  min freq {min(min_freq):.2f} THz  "
              f"|sum F|/|F_atom| {max(force_sum_ratio):.3f}  inside {inside}")


def k_grid_of_output(out_file):
    found = re.findall(r"BRILLOUIN\|\s+K-point grid\s+(\d+)\s+(\d+)\s+(\d+)", open(out_file).read(), re.I)
    return [int(v) for v in found[0]] if found else None


def cutoff_of_output(out_file):
    found = re.findall(r"QS\| Density cutoff \[a\.u\.\]:\s+(\S+)", open(out_file).read())
    return 2.0 * float(found[0]) if found else None  # Hartree -> Ry


def write_pending(pattern):
    """Queue lines for every input matching <pattern> without a finished run (output present, k mesh and cutoff of the input)."""
    for inp in sorted(glob.glob(f"{RUN}/{pattern}")):
        d, stem = os.path.dirname(inp), os.path.basename(inp)[:-4]
        k_input = [int(v) for v in re.search(r"MONKHORST-PACK\s+(\d+)\s+(\d+)\s+(\d+)", open(inp).read()).groups()]
        cutoff_input = float(re.search(r"\n\s*CUTOFF\s+(\S+)", open(inp).read()).group(1))
        if os.path.exists(f"{d}/{stem}.done"):
            if os.path.exists(f"{d}/{stem}.out") and k_grid_of_output(f"{d}/{stem}.out") == k_input \
                    and cutoff_of_output(f"{d}/{stem}.out") == cutoff_input:
                continue
            os.remove(f"{d}/{stem}.done")
        if os.path.isdir(f"{d}/{stem}.claim"):  # claim of run_farm.sbatch from a run that did not finish
            os.rmdir(f"{d}/{stem}.claim")
        n_atoms = len(re.search(r"&COORD\n(.*?)&END COORD", open(inp).read(), re.S).group(1).splitlines())
        add_task(d, f"{stem}.inp", ranks_for(n_atoms))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "cellopt":
        for n in sys.argv[2:]:
            write_cellopt(n)
    elif mode == "static":
        for n in sys.argv[2:]:
            write_static(n)
    elif mode == "static_from_relaxed_point":
        write_static_from_relaxed_point(sys.argv[2], sys.argv[3], sys.argv[4:])
    elif mode == "phonon":
        for n in sys.argv[4:]:
            write_phonon(n, sys.argv[2], float(sys.argv[3]))
    elif mode == "pending":
        write_pending(sys.argv[2])
    elif mode == "qha":
        for n in sys.argv[3:]:
            write_qha(sys.argv[2], n)
