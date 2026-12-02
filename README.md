# CP2K: wrong XC energy with `USE_FINER_GRID` and `CELL_REF`

Benchmark for the CP2K pull request that fixes the exchange-correlation (XC) energy on the finer XC grid (`&XC_GRID USE_FINER_GRID`) when the input contains a reference cell (`&CELL_REF`) that differs from the actual cell.

## Cause

With a `&CELL_REF`, `pw_env_rebuild` (`src/pw_env_methods.F`) moves every plane-wave grid and the grid of the nonlocal vdW functional from the reference cell to the actual cell with `pw_grid_change(cell%hmat, ...)`, but not the finer XC grid `pw_env%xc_pw_pool`, which `setup_super_ref_grid` creates from `cell_ref%hmat`. The XC energy on the finer grid is then evaluated with the G vectors and the volume element of the reference cell. The fix (`fix.patch`) adds the missing `pw_grid_change` for the finer XC grid.

## Cases

One atom is moved by δ = −0.01, −0.005, 0, +0.005, +0.01 Å along a fixed direction u; PBE-D3(BJ), TZV2P-MOLOPT-PBE-GTH basis sets and GTH-PBE pseudopotentials (UZH files), CUTOFF 1600 Ry, REL_CUTOFF 60 Ry. Each case is run with XC on the finer grid (`gpw1600_finer`), on the normal grid (`gpw1600`) and with the normal grid at 3200 Ry (`gpw3200`, converged reference).

- `MoS2_S3_z`, `ZrSe2_Se2_z`, `NaCl_Na_x`: real crystals (primitive cells, k meshes 11x11x3, 9x9x5, 9x9x9) at the relaxed PBE-D3 geometry; the `&CELL_REF` is the cell of the preceding cell optimisation (1.5 % and 3 % larger lattice parameters for MoS₂), as written by a CP2K cell optimisation restart.
- `Si2_Si1_111`, `H2O_O_y`: Si (diamond, 6x6x6) and a water molecule in a 10 Å box (Γ point) with `&CELL_REF` equal to `&CELL` (controls).
- `Si2_Si1_111_cellref103`, `H2O_O_y_cellref103`: the same with `&CELL_REF` = 1.03 × `&CELL`.

A case is wrong if the finer-grid XC energy differs from the normal-grid one by more than 1 mHa or the finite-difference energy derivative dE/du differs by more than 0.01 eV/Å.

CP2K versions: `cp2k_2026.2` (release 2026.2, git c92cc08), `master_2bb242e7d` (current master 2bb242e7d, without the fix), `master_2bb242e7d_with_fix` (the same with `fix.patch`). Results with 2026.2 and the current master agree to all printed digits.

## Result

| CP2K | wrong cases |
|---|---|
| 2026.2 | 5 of 7 |
| current master 2bb242e7d | 3 of 5 (the two `cellref103` controls were run with 2026.2 only) |
| current master 2bb242e7d with the fix | 0 of 7 |

Per-case table: `table.md` (created by `python3 scripts/make_table.py` in this folder). With the fix, the finer-grid XC energy equals the normal-grid one within 1e-5 Ha and the energy derivative equals the analytic force. The forces are affected as well, less strongly (H₂O with `&CELL_REF` = 1.03 × `&CELL`: 2.3 %).

## Regression test

`regtest/Ar-fine-cell-ref-1.inp` (new test in `tests/QS/regtest-gpw-1`) is `Ar-fine-1.inp` with a 3 % larger `&CELL_REF`:

| Input | CP2K 2026.2 (Ha) | with the fix (Ha) |
|---|---|---|
| `Ar-fine-1.inp` (no `&CELL_REF`) | −21.103445024 | −21.103445024 |
| `Ar-fine-cell-ref-1.inp` | −21.439830279 | −21.103447233 |
| `Ar-cell-ref-normal.inp` (normal XC grid) | −21.103879712 | −21.103879712 |

Outputs: `*.old.out` (2026.2), `*.fix.out` (fix, 1 rank), `*.2x2.out` (fix, 2 MPI ranks x 2 threads as in the CI).

## Files

- `cases/<case>/<CP2K version>/<setting>/d<δ>.inp`, `.out`: all inputs and outputs (MoS₂ with the current master also at 3200 and 6400 Ry on the finer grid: the wrong XC energy does not change with the cutoff).
- `scripts/xc_finer_grid_force_test.py` (writes the inputs; uses `scripts/zpc.py` for the input template), `scripts/make_table.py` (table).
- `fix.patch`.
