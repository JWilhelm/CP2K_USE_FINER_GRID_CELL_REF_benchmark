#!/usr/bin/env python3
# Per-case table of the USE_FINER_GRID + CELL_REF benchmark: for every case and CP2K version, one atom is moved by
# delta = -0.01, -0.005, 0, +0.005, +0.01 A along a fixed direction u. Compared, XC on the finer grid (gpw1600_finer) against the
# normal XC grid (gpw1600, gpw3200 = converged reference):
#   dE/du  finite-difference energy derivative (E(+0.005) - E(-0.005)) / 0.01 A, in eV/A
#   -F.u   analytic force at delta = 0 projected on u, in eV/A
#   E_xc   exchange-correlation energy at delta = 0, in Ha
# A case is wrong if |E_xc(finer) - E_xc(normal)| > 1 mHa or |dE/du(finer) - dE/du(normal)| > 0.01 eV/A.
# usage: python3 scripts/make_table.py   (run in the repository root)
import os
import re

import numpy as np

HARTREE_EV = 27.211386245988
BOHR_A = 0.529177210903
# case: (displaced atom, 1-based; direction)
CASES = {
    "MoS2_S3_z": (3, (0, 0, 1)),
    "ZrSe2_Se2_z": (2, (0, 0, 1)),
    "NaCl_Na_x": (1, (1, 0, 0)),
    "Si2_Si1_111": (1, (1, 1, 1)),
    "H2O_O_y": (1, (0, 1, 0)),
    "Si2_Si1_111_cellref103": (1, (1, 1, 1)),
    "H2O_O_y_cellref103": (1, (0, 1, 0)),
}
VERSIONS = ["cp2k_2026.2", "master_2bb242e7d", "master_2bb242e7d_with_fix"]


def read(out_file, atom):
    text = open(out_file).read()
    energy = float(re.findall(r"ENERGY\| Total FORCE_EVAL \( QS \) energy \[hartree\]\s+(\S+)", text)[-1])
    exc = float(re.findall(r"Exchange-correlation energy:\s+(\S+)", text)[-1])
    rows = re.findall(r"^\s*FORCES\|\s+(\d+)\s+(\S+)\s+(\S+)\s+(\S+)", text, re.M)
    if rows:
        force = np.array([float(v) for v in rows[atom - 1][1:]])
    else:
        block = text[text.rindex("ATOMIC FORCES in [a.u.]"):]
        rows = re.findall(r"^\s*(\d+)\s+\d+\s+\S+\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*$", block, re.M)
        force = np.array([float(v) for v in rows[atom - 1][1:]])
    return energy * HARTREE_EV, exc, force * HARTREE_EV / BOHR_A


def setting_values(folder, atom, u):
    e = {d: read(f"{folder}/d{d:+.3f}.out", atom) for d in (-0.005, 0.0, 0.005)}
    slope = (e[0.005][0] - e[-0.005][0]) / 0.01
    return slope, -e[0.0][2] @ u, e[0.0][1]


def main():
    print("| case | CP2K | E_xc finer grid (Ha) | E_xc normal grid (Ha) | dE/du finer (eV/A) | dE/du normal (eV/A) |"
          " -F.u finer (eV/A) | -F.u normal (eV/A) | verdict |")
    print("|---|---|---|---|---|---|---|---|---|")
    wrong = {v: [0, 0] for v in VERSIONS}
    for case, (atom, direction) in CASES.items():
        u = np.array(direction, float) / np.linalg.norm(direction)
        for version in VERSIONS:
            folder = f"cases/{case}/{version}"
            if not os.path.isdir(folder):
                continue
            s_f, f_f, x_f = setting_values(f"{folder}/gpw1600_finer", atom, u)
            s_n, f_n, x_n = setting_values(f"{folder}/gpw1600", atom, u)
            bad = abs(x_f - x_n) > 1e-3 or abs(s_f - s_n) > 0.01
            wrong[version][0] += bad
            wrong[version][1] += 1
            print(f"| {case} | {version} | {x_f:.6f} | {x_n:.6f} | {s_f:.4f} | {s_n:.4f} | {f_f:.4f} | {f_n:.4f} |"
                  f" {'wrong' if bad else 'right'} |")
    for version, (n, m) in wrong.items():
        print(f"\n{version}: wrong in {n} of {m} cases")


if __name__ == "__main__":
    main()
