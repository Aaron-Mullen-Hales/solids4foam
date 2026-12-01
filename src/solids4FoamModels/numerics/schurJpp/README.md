# Opt-in user Schur pressure matrix from the J pressure block (research, phase 4)

`s4fSchurJpp.C` installs a KSP pre-solve hook. When the SNES linear solver uses
`PCFIELDSPLIT` (Schur), the hook builds a user Schur preconditioning matrix

    Sp = J_pp - gamma * w * diag(m),      m = -rowsum(A_pp),

and passes it to `PCFieldSplitSetSchurPre(pc, PC_FIELDSPLIT_SCHUR_PRE_USER, Sp)`.
Nothing else changes: the assembled Pmat A, the residual, the discretisation and
PETSc are all left as they are. With `S4F_SCHUR_JPP_GAMMAW` unset the hook does nothing,
and per-solve iteration sequences are bitwise identical to production (checked on
Cook m5 and beam m4).

## Switches

| variable | meaning |
|---|---|
| `S4F_SCHUR_JPP_GAMMAW=<g>` | enable; diagonal shift g·w·m is added to Sp (with `_LOAD` it is added to the loaded matrix) |
| `S4F_SCHUR_JPP_LOAD=<file>` | load Sp (or J_pp) from a PETSc binary instead of probing |
| `S4F_SCHUR_JPP_BS=<n>` | block size (default 4: 3 displacement + 1 pressure) |
| `S4F_SCHUR_JPP_H`, `S4F_SCHUR_JPP_NPASS` | step factor / residual repeats of the probe |
| `S4F_SCHUR_JPP_VIEW=<file>` | write the Sp actually used |

Serial only.

## Status: the probe is defective, the load path works

- The coloured MFFD probe (one J action per distance-2 colour of pattern(A_pp³))
  does not recover J_pp. Central differences return 0.5·J_pp on 76 % of the
  entries plus junk; explicit one-sided differences respond only on the compact
  stencil. The cause is unidentified.
- The results so far therefore load the exact mesh-1 J_pp, which does not depend on
  the load state, from a file:
  `S4F_SCHUR_JPP_GAMMAW=0 S4F_SCHUR_JPP_LOAD=SpJ_g0.1_mesh1.bin`.
- Next step: assemble the higher-order (m = 2) pressure stabilisation directly as a
  separate Schur matrix.

## Reproduce (Land Problem 3, mesh 1)

```
cd src/solids4FoamModels && wmake libso
# PETSc options (pressure split preconditioned by ILU(1), RCM ordering):
#   -pc_fieldsplit_schur_precondition user
#   -fieldsplit_1_pc_type ilu -fieldsplit_1_pc_factor_levels 1
#   -fieldsplit_1_pc_factor_mat_ordering_type rcm
S4F_SCHUR_JPP_GAMMAW=0 S4F_SCHUR_JPP_LOAD=SpJ_g0.1_mesh1.bin \
S4F_KSP_TRUE_ACCEPT=unprec solids4Foam > log.solids4Foam
grep S4F_TrueUnprec log.solids4Foam
```

Land mesh 1, 100 load steps, run live at a matched true residual of 1e-3:

| | its/solve | wall − check |
|---|---|---|
| production (a11 Schur preconditioner) | 97.0 | 1.00 |
| this matrix, ILU(1) | 44.4 | 0.475 |

Under the native stopping rule the wall-time ratio is 0.46.
