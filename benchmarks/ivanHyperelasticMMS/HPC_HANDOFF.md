# Handoff: run the manufactured-solution benchmark on the HPC (Slurm)

You are taking over the running of this benchmark on a Slurm cluster. Read
`README.md` in this folder first: it describes the case, the four methods, the
matrix and the scripts. This file says what to do, in order, and what to
report.

## Goal

Run Ivan Batistić's 3-D neo-Hookean manufactured-solution case with the four
reconstruction methods on the same meshes:

- **Methods:** `compact1`, `compact2`, `compact2_fast`, `kexact`, `mls`.
  `compact2_fast` is Compact 2 with the fast algebraic settings: the same
  discrete solution, about 5–10× faster at p = 3. These fast coefficient-solve
  settings are the code defaults for `method petsc` (since 21 Dec 2026);
  `methods/compact2` sets the original ones explicitly.
- **Orders:** p = 1, 2, 3.
- **Hex meshes:** N = 5…45, generated on the cluster.
- **Tet meshes:** N = 5…35, generated on the cluster.

Then:

1. Collect and verify the results.
2. Make the accuracy plots and the time-vs-error plots.
3. Package them for the user, who will share them with Ivan.

The user may ask for the reduced matrix (N ≤ 20) or the full one. If they
haven't said, ask them which they want.

## Hard rules

1. **Every run is serial: one process, one thread.**
   - No `mpirun`/`srun -n >1`, no `decomposePar`, no threaded BLAS.
   - The job script and `tools/env.sh` set `OMP_NUM_THREADS=1` etc.; keep it so.
2. **One Slurm job = one series = one method at one order p, on one core.**
   - The job runs every mesh of the series one after the other (coarse to
     fine) with `tools/run_series.sh`.
   - Example: `kexact` p = 1 on all meshes is one job on one core; `compact1`
     p = 2 on all meshes is another job on another core.
   - `tools/submit_all.sh` submits the 15 series this way.
   - `--split` gives one job per (method, p, mesh type) if a series is too long
     for the partition's time limit. Each is still one core.
   - Always run both `compact2` and `compact2_fast`. The original keeps the
     baseline algebraic settings: its coefficient solve uses CG with cell-block
     Jacobi, and it runs without the predictor. The fast one shows the
     optimised cost. `collect.py` checks that the two give the same norms.
3. **Don't change the physics or numerics** of any method, nor change settings
   between meshes or orders. This covers:
   - `case/`, `methods/` and `mesh/`;
   - the alpha stabilisation, the 4 load increments to t = 1, and the SNES
     tolerances.

   If a case fails, record it and report it. Don't tune that case to make it
   pass. If you believe a change is needed, stop and ask the user.
4. **All methods run on the meshes generated on the cluster** by
   `tools/make_meshes.sh`, with Gmsh **4.14.1** (the script refuses other
   versions). Don't substitute other meshes.
5. **Never fabricate or estimate a result.** A case is a result only if
   `verified = yes` in its `run.csv`.
6. **Git:**
   - Don't commit or push meshes, runs, logs, results or ZIPs. `work/` and
     `results/` are gitignored.
   - Commit script fixes only if the user asks.
   - No pull requests, no e-mails, no messages on the user's behalf.

## Steps

### 1. Learn the cluster

Run these and note the results:

- `sinfo -s` and `scontrol show partition`: partitions, maximum time limits,
  memory per node, CPU types.
- `module avail` for OpenFOAM, PETSc, gcc/openmpi, Python and Gmsh.

For comparable timings, pick **one partition with a single CPU type** and use
it for every job. Wall time is still a diagnostic: other jobs on the node are
not controlled.

### 2. Build the software

Build the software unless suitable builds already exist.

1. **OpenFOAM v2312:** a module, or build from source.
2. **PETSc 3.22.x with MUMPS:** the laptop build is 3.22.3, configured with:

   ```
   --with-debugging=0 --with-mpi=1 --download-mumps --download-scalapack
   --download-hypre --download-sowing COPTFLAGS=-O3 CXXOPTFLAGS=-O3 FOPTFLAGS=-O3
   ```

   (`-march=native` is optional). PETSc must be built with 32-bit indices, the
   default, to match the laptop.
3. **solids4foam from this repository**, on branch
   `research/2027-fs-compact-petsc`. Record its commit.

   ```bash
   source <OpenFOAM-v2312>/etc/bashrc
   export PETSC_DIR=... PETSC_ARCH=...
   export S4F_NO_FILE_FIXES=1
   ./Allwmake -j <cores of the login/build node>   # from the repository root
   ```

   Building in parallel is fine; only the runs must be serial.
4. **Gmsh 4.14.1:** for example `python3 -m pip install --user gmsh==4.14.1`,
   which provides a `gmsh` executable. If it needs missing X/GL libraries,
   use a conda-forge or module Gmsh 4.14.1.
5. **Python 3 with matplotlib.**
6. **The environment file:**

   ```bash
   cd benchmarks/ivanHyperelasticMMS
   cp tools/env.example.sh tools/env.sh     # edit: modules, OpenFOAM, PETSc, GMSH, WORK_ROOT
   ```

   Put `WORK_ROOT` on a scratch/work filesystem: the full matrix writes a few GB.
7. **The manufactured-solution library:** `tools/build_mms_lib.sh`.

### 3. Meshes

Run `tools/make_meshes.sh`. It writes `$WORK_ROOT/meshes/mesh_counts.csv`,
which puts our cell count next to the laptop's and Ivan's.

- Every mesh must pass checkMesh (`OK`).
- Hex counts are N³.
- With Gmsh 4.14.1, the tet counts should equal the laptop's:
  `710, 4636, 15919, 36539, 71735, 122545, 192937`. Report any difference;
  don't fix it by hand.

### 4. Smoke test

1. Run `tools/submit_all.sh --smoke`. This is one short job: every method and
   p at hex N5 and tet N5, 24 cases.
2. When it ends, check:
   - `tools/status.sh` shows all 24 as verified (`5+`).
   - `python3 tools/collect.py --reuse-laptop` writes `results/checks.csv`.
     There, the `hpc_vs_laptop` relative differences of the compact cases at
     N5 should be ≤ 1e-8, and `compact1_vs_compact2` should be ≤ 1e-9.

   If either check fails, stop and report: the build differs from the laptop's.

### 5. Submit the series

| Matrix | Command |
|---|---|
| Full | `tools/submit_all.sh --time <partition max> --sbatch "--partition=<p> [--account=<a>]"` |
| Reduced | the same, plus `--max-n 20` |

- Use `--dry-run` first to see the commands.
- Memory requests come from the table in `submit_all.sh`: 8/16/32 GB for
  p = 1/2/3.

  On the laptop, the largest compact cases peaked at about 6 GB (hex N45,
  p = 3). The biggest expected is Compact 1 tet N35 p = 3, at an estimated
  ~16 GB.
- Expected run times are diagnostics from the laptop, with other runs going
  alongside:
  - Compact 1 p = 3 tet N25 took 14 h, so tet N35 may take 2–4 days.
  - All p ≤ 2 cases and all N ≤ 20 cases take minutes to an hour.

  If one case cannot finish within the longest partition time limit, report it
  to the user rather than changing the case.

### 6. Monitor and recover

- `tools/status.sh` shows progress; Slurm logs are in `slurm/logs/`.
- **Time limit reached:** resubmit the same series, e.g.
  `tools/submit_all.sh --methods compact1 --orders 3 ...`. Done cases are
  skipped; the interrupted case is moved aside and restarted.
- **Killed for memory** (`OUT_OF_MEMORY`/`oom-kill` in the Slurm log or
  `sacct`): resubmit that series with more memory, via
  `--sbatch "--mem=64G ..."` or by editing `mem_for`. Report it.
- **Case not converged or solver error:** the series continues with the next
  mesh. Keep the case. Report the method, mesh, N, p, the `note` column and
  the end of its `log.solids4Foam`.

### 7. Collect, check, plot

```bash
python3 tools/collect.py [--max-n 20] --reuse-laptop
python3 tools/plot.py
```

**Use `--reuse-laptop` only for the reduced matrix.** It fills compact cases
that have no run of their own from the laptop rows; its `source` column marks
them. For the full matrix, run everything on the cluster and drop the flag.

Check:

- `results/summary.txt`: counts and every unverified case with its reason.
- `results/checks.csv`:
  - `compact1_vs_compact2` and `compact2_fast_vs_compact2`: the same
    discrete solution, so expect ≤ ~1e-9 relative.
  - `hpc_vs_laptop`: expect ≤ ~1e-8.
  - Report anything larger.
- `results/observed_orders.csv`: rates between successive meshes.
  - Displacement should tend to about p + 1, stress to about p.
  - Note any break in a trend: which method, which meshes.
  - Don't smooth over it.
- `results/plots/`:
  - `accuracy_{hex,tet}_{L2,Linf}`: error vs h, four methods per panel, rows p.
  - `time_vs_error_{hex,tet}[_Linf]`: displacement error vs wall time, one graph
    per mesh type. This is the comparison Ivan asked for.
  - `wall_time_{hex,tet}`.

### 8. Package

Make a ZIP outside the repository, for example
`$WORK_ROOT/ivanMMS_hpc_<date>.zip`. Include:

- `results/` (CSV files, summary, plots);
- `$WORK_ROOT/meshes/mesh_counts.csv`;
- for each case, its `command.txt`, `run.csv` and `log.solids4Foam`
  (gzip the logs);
- a short `README.txt`:
  - cluster, partition, CPU type;
  - solids4foam commit, OpenFOAM/PETSc/Gmsh versions;
  - matrix run, counts verified;
  - outstanding cases and why;
  - "wall times are diagnostics".

Do not include meshes or time directories.

Unzip it into an empty directory and check that the CSV files and plots open.

## Report to the user

When finished, or blocked, report:

- the solids4foam commit and the cluster and partition used;
- verified cases per method, out of the matrix run;
- cases not verified, each with its reason;
- the largest `compact1_vs_compact2` and `hpc_vs_laptop` differences;
- any break in an observed-order trend;
- the ZIP path;
- jobs still running or queued (`squeue`).

Keep the report factual. If something was skipped or failed, say so.
