# Opt-in user Schur pressure matrix for fieldsplit Schur (research, phases 4-5)

`s4fSchurJpp.C` installs a KSP pre-solve hook. When the SNES linear solver uses
`PCFIELDSPLIT` (Schur), the hook builds a user Schur preconditioning matrix

    Sp = C_J - gamma * w * diag(m),      m = -rowsum(A_pp),  w = 3 K / (4 mu_ref),

where C_J is the exact pressure-pressure block of the residual Jacobian (the
compressibility mass plus the higher-order pressure stabilisation) and A_pp is
the pressure block of the assembled Pmat (the compact a11). The hook passes Sp
with `PCFieldSplitSetSchurPre(pc, PC_FIELDSPLIT_SCHUR_PRE_USER, Sp)`.

Nothing else changes: the assembled Pmat A, the residual, the discretisation and
PETSc are left as they are. With neither `S4F_SCHUR_JPP_ASSEMBLE` nor
`S4F_SCHUR_JPP_GAMMAW` set, the hook is not registered, and runs are bitwise
identical to production (checked on Cook m5 and beam m4).

## Direct assembly (phase 5): `S4F_SCHUR_JPP_ASSEMBLE=1`

For `nonLinearGeometryTotalLagrangianTotalDisplacement` with `solvePressure true`
and the `generalisedEvenOrderLaplacian` pressure stabilisation (power m >= 1),
the solid model assembles C_J directly
(`solidModels/nonLinGeomTotalLagTotalDispSolid/nonLinGeomTotalLagTotalDispSolidSchurPp.C`):

    C_J = s_eq*s_u*( -diag(V/K)
                     + sgn*s_eff * L_{rAUf|Sf|delta^-2m} (V^-1 L_|Sf|)^(m-1) V^-1 L^(p)_|Sf| )

Here:
- L_w is the face Laplacian with face weights w. It uses the orthogonal snGrad,
  as the stabilisation does.
- At non-coupled boundaries the closure is zero flux: p is zeroGradient, and
  the intermediate fields are extrapolatedCalculated.
- Across processor and cyclic faces the neighbour cells are used.
- s_eq and s_u are the pressure row and unknown scales; s_eff is the
  stabilisation scale factor.

C_J is a product of sparse PETSc matrices, so it works in serial and in
parallel. The derivation, with file:line references, is in
`reports/phase5/IMPL.md` of the study.

Reuse rule. C_J depends only on the mesh geometry, rAUf, 1/K, the p boundary
coefficients and the scales. The hook stores these values and rebuilds Sp in
place only when one of them changes; it prints a message when it does. For a
total-Lagrangian model on a static mesh with a steady d2dt2 (Land), Sp is built
once per run.

## Switches

| variable | meaning |
|---|---|
| `S4F_SCHUR_JPP_ASSEMBLE=1` | direct assembly (above); serial and parallel |
| `S4F_SCHUR_JPP_GAMMA=<g>` | dimensionless gamma for the assembled path (default 0.1); w is computed in the solver |
| `S4F_SCHUR_JPP_GAMMAW=<g>` | gamma*w directly (phase-4 convention). With `_ASSEMBLE` it overrides gamma*w. Without `_ASSEMBLE` it enables the phase-4 paths below |
| `S4F_SCHUR_JPP_LOAD=<file>` | phase-4 path: load Sp (or C_J) from a PETSc binary. The shift gamma*w*m is added when `_GAMMAW` is non-zero. Serial only |
| (`_GAMMAW` without `_LOAD` or `_ASSEMBLE`) | phase-4 path: probe C_J by coloured one-sided residual differences, now with SNES-layout vectors (see below). Serial only |
| `S4F_SCHUR_JPP_DUMP=<prefix>` | write `<prefix>_CJ.bin`, `<prefix>_Sp.bin` and `<prefix>_mass_m.bin` (assembled path) |
| `S4F_SCHUR_JPP_VIEW=<file>` | write the Sp actually used |
| `S4F_SCHUR_JPP_CHECK=<prefix>` (+ `_CHECK_AT`, `_CHECK_VECS`, `_CHECK_NV`, `_CHECK_H`) | check C_J actions against the residual code path and against finite differences of the residual (assembled path) |
| `S4F_SCHUR_JPP_PCCHECK=<prefix>` (+ `_PCCHECK_VECS`, `_PCCHECK_NV`) | write PCApply of the full fieldsplit PC on fixed inputs at the first solve |
| `S4F_SCHUR_JPP_FORCE_REBUILD=1` | test only: rebuild Sp at every linear solve |
| `S4F_SCHUR_JPP_BS=<n>` | block size (default 4: 3 displacement + 1 pressure) |
| `S4F_SCHUR_JPP_H`, `S4F_SCHUR_JPP_NPASS` | step factor and residual repeats of the phase-4 probe |

## Why the phase-4 probe failed

The solid model writes the residual into the output vector with a stride equal
to that vector's block size. The phase-4 probe took its work vectors from
`MatCreateVecs` on the matrix-free (MFFD) operator, and those vectors have block
size 1. The residual was therefore scattered to the wrong entries:
- pressure rows above index nc+2 stayed zero;
- central-difference MFFD products then returned 0.5*C_J on those rows.

With vectors duplicated from the SNES solution (block size 4), residual
differences reproduce C_J.

A second, separate defect: the phase-4 `_LOAD` path never added the gamma*w*m
shift, because the shift sat in the probe branch. The file-backed CAND-J runs
used gamma*w = 0 with a pre-shifted file, so they were not affected.

## Reproduce (Land Problem 3)

```
# PETSc options for the pressure split (choose one; Sp is the same matrix in all three):
#   -pc_fieldsplit_schur_precondition user
#   ILU(3), RCM ordering (recommended in serial; stable on Land meshes 1 and 2):
#     -fieldsplit_1_pc_type ilu -fieldsplit_1_pc_factor_levels 3
#     -fieldsplit_1_pc_factor_mat_ordering_type rcm
#   or exact sparse LU:  -fieldsplit_1_pc_type lu -fieldsplit_1_pc_factor_mat_solver_type mumps
#   (ILU(1)/RCM, used in phase 4, is stable on mesh 1 but its frozen factor is unstable on mesh 2; see below)
# In parallel, use overlapping restricted additive Schwarz, not block Jacobi. Block Jacobi drops the radius-3
# coupling of Sp across ranks (+50 % iterations at np 2-4 on mesh 1). ASM with overlap 1 and sub-ILU(1) recovered
# the serial counts on mesh 1 (2 load steps). The sub-ILU(3) variant below is untested in parallel:
#   -fieldsplit_1_pc_type asm -fieldsplit_1_pc_asm_overlap 1
#   -fieldsplit_1_sub_pc_type ilu -fieldsplit_1_sub_pc_factor_levels 3
#   -fieldsplit_1_sub_pc_factor_mat_ordering_type rcm
S4F_SCHUR_JPP_ASSEMBLE=1 S4F_KSP_TRUE_ACCEPT=unprec solids4Foam > log.solids4Foam
grep "S4F_SchurJpp\|S4F_TrueUnprec" log.solids4Foam
```

`S4F_KSP_TRUE_ACCEPT=unprec` (from the phase-3 branch) only makes the stopping test use the true residual, so
that preconditioners are compared at the same accuracy. It is not needed in production use.

## Results (Land Problem 3, 100 load steps, matched true residual 1e-3, serial)

Mesh 1 (3,240 cells; phase 5, paired repeats, quiet machine):

| pressure model | its/solve | raw wall (s) | ratio to production (raw wall) |
|---|---|---|---|
| production (a11) | 97.0 | 262 | 1 |
| C_J − 0.1W from file (phase 4), ILU(1)/RCM | 44.4 | 119 | 0.456 |
| C_J − 0.1W assembled, ILU(1)/RCM | 44.4 | 120 | 0.457 |

Mesh 2 (25,920 cells; one run each):

| pressure model | its/solve | raw wall (s) | ratio to production (raw wall) |
|---|---|---|---|
| production (a11) | 170.2 | 4378 | 1 |
| assembled, ILU(3)/RCM | 54.1 | 1532 | 0.350 |
| assembled, MUMPS LU | 53.7 | 1454 | 0.332 |
| assembled, ILU(1)/RCM | 557.5 | invalid (host slept) | CPU time 3.05 |

- The machine was shared. The production reference is the faster of two repeats; both overlapped with other users'
  single-core jobs. Against the slower repeat (4536 s), the ratios are 0.338 and 0.321.
- ILU(3) and LU were chosen after the ILU(1) failure was diagnosed.
- Native PETSc stopping rule (no `S4F_KSP_TRUE_ACCEPT`), mesh 2: production 2512 s (633 Newton steps), ILU(3)/RCM
  867 s (379 Newton steps), ratio 0.345.
- Assembled and production solutions agree to 1e-11 (relative displacement and pressure).
- The Schur model holds on mesh 2: with a stable pressure solve, the counts stay at the mesh-1 level.
- The frozen ILU(1)/RCM factor of Sp is unstable on mesh 2 (pivot sign flips; condition estimate 3.6e4). ILU level
  stability is not monotone in the level: ILU(2)/RCM is far worse. Check the factor before relying on a given ILU
  level on a new mesh.
- Full data and the derivation are in the study's `reports/phase5/`.

## Notes

- The header comment in `s4fSchurJpp.H` still says that only `S4F_SCHUR_JPP_GAMMAW` registers the hook.
  `S4F_SCHUR_JPP_ASSEMBLE=1` also registers it (see `s4fSchurJpp.C`). The header was left unchanged so that the
  committed source matches the benchmarked binary byte for byte.
- Not yet measured: wall time in parallel, mesh 2 in parallel, mesh 3, and models other than
  `nonLinearGeometryTotalLagrangianTotalDisplacement`. Updated-Lagrangian and moving-mesh models are refused.
