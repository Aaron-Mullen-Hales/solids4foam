# Neo-Hookean manufactured-solution benchmark: compact vs least-squares reconstructions

This folder holds Ivan Batistić's 3-D finite-strain manufactured-solution case
(upstream `tutorials/solids/hyperelasticity/manufacturedSolution`, steady
neo-Hookean), set up so that every reconstruction method runs **on the same
meshes, serially, with the same solver settings**:

| method     | reconstruction                                      | dictionary                    |
|------------|-----------------------------------------------------|-------------------------------|
| `compact1` | compact variational, coefficients as outer unknowns (coupled)  | `methods/compact1/` |
| `compact2` | compact variational, coefficients eliminated (one coefficient solve per residual); the original settings (CG + point-block Jacobi, no warm start, components one by one, predictor off), now set explicitly in the folder since they are no longer the defaults | `methods/compact2/` |
| `compact2_fast` | Compact 2 with the fast settings: ILU(1) coefficient preconditioner, warm start, the three components solved together with own block kernels (fused), coefficient tolerance relaxed inside the outer Krylov solve (relaxTheta 1), predictor on. Same discrete solution as `compact2` (norms within 9e-12 on the laptop). Since 21 Dec 2026 these coefficient-solve settings are the code defaults for `method petsc`; the folder still states them explicitly | `methods/compact2_fast/` |
| `kexact`   | k-exact least squares (upstream dictionary)          | `methods/kexact/`             |
| `mls`      | moving least squares (upstream dictionary)           | `methods/mls/`                |

The matrix has 5 methods × p = 1, 2, 3 × 16 meshes (hex N = 5, 10, …, 45 from
blockMesh; tet N = 5, 10, …, 35 from Gmsh 4.14.1, dx = 1/N) = **240 cases**. The `methods/c2*`, `f_*` and `compact2_warm` folders are single-change variants from the Compact 2 speed-up experiments; they are not part of the matrix (they set the settings that were defaults at the time explicitly, so they reproduce their runs).

## What is fixed

Everything except the reconstruction is identical between methods, orders and
meshes. This includes:

- the physics and manufactured solution (`case/constant`);
- the boundary conditions (`case/0`);
- alpha stabilisation 0.1;
- 4 load increments to t = 1 (`case/system/controlDict`);
- JFNK: SNES newtonls, matrix-free operator, LGMRES(100) with rtol 1e-6, and a
  preconditioner built once from the low-order Jacobian;
- SNES rtol 1e-10, atol 1e-14, stol 1e-12;
- every run is **serial**: one process, one thread, no MPI, no decomposition.

The k-exact and MLS dictionaries are the upstream ones, with `polynomialOrder` set to p.

The compact variants use the algebraic settings that reproduced the converged
laptop rows exactly (`reference/laptop_compact_rows.csv`):

- **Compact 1:** block preconditioner, lower variant, scalar coefficient block,
  symmetric coefficient storage.
- **Compact 2:** PETSc CG coefficient solve to a 1e-14 true residual.

These settings change only the linear algebra, not the discrete solution. On
the laptop, Compact 1 and Compact 2 agree to ≤ 2.2e-11 in every norm.

## How to run

The benchmark needs OpenFOAM v2312, PETSc 3.22 with MUMPS, solids4foam built
from this repository, Gmsh 4.14.1 and Python 3 with matplotlib.

```bash
cp tools/env.example.sh tools/env.sh      # edit: OpenFOAM, PETSc, Gmsh, WORK_ROOT
tools/build_mms_lib.sh                    # manufactured-solution library
tools/make_meshes.sh                      # 16 meshes -> $WORK_ROOT/meshes
tools/submit_all.sh --smoke               # Slurm: every method and p at N = 5
tools/submit_all.sh                       # Slurm: 12 jobs, one per (method, p), one core each
tools/status.sh                           # progress
python3 tools/collect.py                  # results/benchmark_runs.csv, observed_orders.csv, checks.csv
python3 tools/plot.py                     # results/plots/
```

For the reduced matrix (N = 5, 10, 15, 20 only), use these instead:

- `tools/submit_all.sh --max-n 20`
- `python3 tools/collect.py --max-n 20`

`collect.py --reuse-laptop` fills compact cases that have no run of their own
from the verified laptop rows on meshes with the same cell count. The `source`
column marks those rows.

`RESULTS_DIR` moves `results/` elsewhere.

### Predictor

The upstream k-exact and MLS dictionaries use `predictor yes`: each load step
starts from a linear extrapolation of the displacement. The compact variants
use `predictor no`, because the compact code does not support it.

`PREDICTOR=no tools/run_one.sh ...` (or `run_series.sh`) runs any method
without the predictor, so every method has the same solver settings.

On the laptop, N <= 20:

- With matched settings, all four methods took 16 Newton iterations, and
  their Krylov counts were within about 15 %.
- The k-exact/MLS norms were unchanged (1.5e-11).
- k-exact/MLS took 10-20 % more time.

`command.txt` records the predictor used.

### Time

`run.csv` has two times:

- `wall_s`: wall time in whole seconds, including the process start-up.
- `cpu_s`: the solver's CPU time, i.e. the last OpenFOAM `ExecutionTime`.

The time-vs-error plots use `cpu_s`.

To run without Slurm, use `tools/run_series.sh <method> <p> ["hex tet"] ["N list"]`
or `tools/run_one.sh <method> <mesh> <N> <p>`.

## Series and resubmission

Each Slurm job is one *series*: one method at one order. It runs every mesh,
coarse to fine, one after the other on a single core. A case that has
`run.csv` is done and is skipped, so a series that hits its time limit (or is
killed for memory) continues from its first unfinished case when resubmitted:

```bash
tools/submit_all.sh --methods compact1 --orders 3
```

An interrupted case directory is kept as `N<N>.incomplete.<date>`.

`--split` submits one job per (method, p, mesh type) instead: 24 jobs, still one core each.

## Verification of a case

`tools/parse_run.py` marks a case `verified = yes` only when all of these hold:

- the solver ended normally;
- 4 of 4 load increments converged;
- time 1 was written;
- all six error norms (D and σ, volume-weighted L1, L2, L∞) are finite;
- the log reports the benchmark's SNES tolerances.

`tools/collect.py` also checks two things:

- **Compact 1 vs Compact 2** on the same mesh: the same discrete solution, so
  the norms must agree to round-off.
- **Compact rows vs the laptop rows** where the mesh has the same cell count.

## Outputs

`results/` (not committed) contains:

- `benchmark_runs.csv`: all 192 cases, including those not run.
- `observed_orders.csv`: h = (1/cells)^(1/3).
- `checks.csv`
- `summary.txt`
- `plots/accuracy_{hex,tet}_{L2,Linf}.{png,pdf}`: rows p = 1–3, columns
  displacement / stress, the four methods per panel.
- `plots/time_vs_error_{hex,tet}[_Linf].{png,pdf}`: displacement error
  against wall time, one graph per mesh type. Colour shows the method, the
  marker shows p, and each line runs coarse to fine. Reused laptop rows are
  drawn with open markers.
- `plots/wall_time_{hex,tet}.png`: wall time is a diagnostic only.

## Files

| path | content |
|------|---------|
| `case/` | template case (`0/`, `constant/`, `system/controlDict`, `fvSchemes`) |
| `methods/<method>/` | `solidProperties` (`POLYNOMIAL_ORDER` placeholder) and `fvSolution` |
| `mesh/` | blockMeshDict, createPatchDict and the Gmsh geometry |
| `src/` | manufactured-solution library (upstream; the error function object identifies the cell-average schemes by type, since this branch has no `cellAverageUnknowns()`) |
| `tools/` | scripts listed above; `runlog.py` is the log parser shared with the laptop study |
| `slurm/series.sbatch` | the job script (one task, one CPU) |
| `reference/` | the 70 verified laptop rows (Compact 1/2, hex and the tet meshes matching Ivan's counts) and the laptop mesh counts |
| `HPC_HANDOFF.md` | step-by-step instructions for running the benchmark on a cluster |
