/*---------------------------------------------------------------------------*\
    RESEARCH (land-schur phase 4, opt-in): probed-J_pp Schur preconditioning
    matrix for fieldsplit Schur.

    Enabled only when the environment variable S4F_SCHUR_JPP_GAMMAW is set
    (value = gamma * w, the weight of the compressibility-mass term). Then,
    once per run, in a KSP pre-solve hook at the first linear solve (MFFD base
    set, residual-evaluation state), the pressure-pressure block C_J of the matrix-free Newton
    operator is probed exactly by coloured pressure-only MFFD products:
      pattern P = pattern(A_pp^3) (A_pp = assembled a11; P equals the radius-3
      stencil of the m = 2 generalisedEvenOrderLaplacian), distance-2 greedy
      colouring of P, one J action per colour.
    The user Schur matrix is
        Sp = C_J + gammaW * diag(rowsum(A_pp))  ( = C_J - gamma w diag(m),
                                                  m = -A_pp 1 )
    and is passed with PCFieldSplitSetSchurPre(USER). C_J does not depend on
    the state (linear pressure equation), so Sp is built once per run and the
    pressure-split PC (e.g. -fieldsplit_1_pc_type ilu -pc_factor_levels 1)
    is set up once. The assembled A, the residual and PETSc are unchanged.
    Serial only. Options required:
        -pc_fieldsplit_schur_precondition user
    Env:
        S4F_SCHUR_JPP_GAMMAW  gamma*w (e.g. Land: 0.1*25714.2857 = 2571.43)
        S4F_SCHUR_JPP_BS      block size (default 4; pressure = last cmpt)
        S4F_SCHUR_JPP_VIEW    optional PETSc binary file for Sp (checks)
\*---------------------------------------------------------------------------*/

#ifndef s4fSchurJpp_H
#define s4fSchurJpp_H

#include <petscsnes.h>

extern "C" PetscErrorCode s4fSchurJppSetUp(SNES snes);   // registers a KSP pre-solve hook if the env is set

#endif
