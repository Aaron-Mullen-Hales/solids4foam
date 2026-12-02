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
# PETSc options (pressure split preconditioned by ILU(1), RCM ordering):
#   -pc_fieldsplit_schur_precondition user
#   -fieldsplit_1_pc_type ilu -fieldsplit_1_pc_factor_levels 1
#   -fieldsplit_1_pc_factor_mat_ordering_type rcm
# (in parallel: -fieldsplit_1_pc_type bjacobi -fieldsplit_1_sub_pc_type ilu
#  -fieldsplit_1_sub_pc_factor_levels 1 -fieldsplit_1_sub_pc_factor_mat_ordering_type rcm)
S4F_SCHUR_JPP_ASSEMBLE=1 S4F_KSP_TRUE_ACCEPT=unprec solids4Foam > log.solids4Foam
grep "S4F_SchurJpp\|S4F_TrueUnprec" log.solids4Foam
```

Land mesh 1, 100 load steps, phase 4 (file-backed CAND-J, matched true residual 1e-3):

| | its/solve | wall − check |
|---|---|---|
| production (a11 Schur preconditioner) | 97.0 | 1.00 |
| C_J − 0.1W, ILU(1) | 44.4 | 0.475 |
