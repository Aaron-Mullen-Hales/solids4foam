/*---------------------------------------------------------------------------*\
    RESEARCH (land-schur phase 4, opt-in). See s4fSchurJpp.H.
\*---------------------------------------------------------------------------*/

#include "s4fSchurJpp.H"
#include <petscksp.h>
#include <cstdlib>
#include <vector>

namespace
{
    Mat s4fJppSp = nullptr;      // persistent user Schur matrix (once per run)
    bool s4fJppTried = false;
}

// KSP pre-solve hook: runs inside KSPSolve before KSPSetUp, i.e. after SNES has set the MFFD base and while the
// solid model is in residual-evaluation state (probing from inside formJacobian returned stale F(U - h a)).
static PetscErrorCode s4fSchurJppPreSolve(KSP ksp, Vec, Vec, void* sctx)
{
    PetscFunctionBeginUser;
    const char* env = std::getenv("S4F_SCHUR_JPP_GAMMAW");
    if (!env) PetscFunctionReturn(PETSC_SUCCESS);

    Mat J, A;
    PC pc;
    PetscBool isFS = PETSC_FALSE;
    PetscCall(KSPGetOperators(ksp, &J, &A));
    PetscCall(KSPGetPC(ksp, &pc));
    PetscCall(PetscObjectTypeCompare((PetscObject)pc, PCFIELDSPLIT, &isFS));
    if (!isFS) PetscFunctionReturn(PETSC_SUCCESS);

    if (!s4fJppSp && !s4fJppTried)
    {
        s4fJppTried = true;
        PetscMPIInt size;
        PetscCallMPI(MPI_Comm_size(PetscObjectComm((PetscObject)A), &size));
        PetscCheck(size == 1, PETSC_COMM_SELF, PETSC_ERR_SUP, "S4F_SCHUR_JPP: serial only");

        PetscLogDouble t0, t1;
        PetscCall(PetscTime(&t0));
        const PetscReal gammaW = std::atof(env);
        PetscInt bs = 4;
        if (const char* b = std::getenv("S4F_SCHUR_JPP_BS")) bs = std::atoi(b);
        PetscInt N;
        PetscCall(MatGetSize(A, &N, NULL));
        const PetscInt np = N/bs;

        // a11 = A_pp and the probing pattern P = pattern(A_pp^3)
        IS isp;
        Mat App, A2, P3;
        PetscCall(ISCreateStride(PETSC_COMM_SELF, np, bs - 1, bs, &isp));
        PetscCall(MatCreateSubMatrix(A, isp, isp, MAT_INITIAL_MATRIX, &App));
        {
            // the solver's Pmat is MPIAIJ even in serial; factorisations (ILU/LU) of Sp need SEQAIJ
            PetscBool isSeq = PETSC_FALSE;
            PetscCall(PetscObjectTypeCompare((PetscObject)App, MATSEQAIJ, &isSeq));
            if (!isSeq) PetscCall(MatConvert(App, MATSEQAIJ, MAT_INPLACE_MATRIX, &App));
        }
        PetscCall(MatMatMult(App, App, MAT_INITIAL_MATRIX, PETSC_DETERMINE, &A2));
        PetscCall(MatMatMult(A2, App, MAT_INITIAL_MATRIX, PETSC_DETERMINE, &P3));
        PetscCall(MatDestroy(&A2));

        // distance-2 colouring of P (columns sharing a row get different colours)
        MatColoring mc;
        ISColoring isc;
        PetscCall(MatColoringCreate(P3, &mc));
        PetscCall(MatColoringSetDistance(mc, 2));
        PetscCall(MatColoringSetType(mc, MATCOLORINGGREEDY));
        PetscCall(MatColoringApply(mc, &isc));
        PetscCall(MatColoringDestroy(&mc));
        PetscInt nColors;
        IS* isCol;
        PetscCall(ISColoringGetIS(isc, PETSC_USE_POINTER, &nColors, &isCol));

        // Sp with the pattern of P; entries (r, i) = (J e_c)_p[r] for the colour c of column i
        Mat Sp;
        PetscCall(MatDuplicate(P3, MAT_DO_NOT_COPY_VALUES, &Sp));
        PetscCall(MatSetOption(Sp, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_TRUE));
        const char* loadFile = std::getenv("S4F_SCHUR_JPP_LOAD");   // fallback: C_J from a PETSc binary file
        if (loadFile)
        {
            PetscCall(MatDestroy(&Sp));
            PetscViewer lv;
            PetscCall(PetscViewerBinaryOpen(PETSC_COMM_SELF, loadFile, FILE_MODE_READ, &lv));
            PetscCall(MatCreate(PETSC_COMM_SELF, &Sp));
            PetscCall(MatSetType(Sp, MATSEQAIJ));
            PetscCall(MatLoad(Sp, lv));
            PetscCall(PetscViewerDestroy(&lv));
            nColors = 0;
        }
        else
        {
            const PetscInt *ia, *ja;
            PetscInt nrow;
            PetscBool done;
            PetscCall(MatGetRowIJ(P3, 0, PETSC_FALSE, PETSC_FALSE, &nrow, &ia, &ja, &done));
            PetscCheck(done, PETSC_COMM_SELF, PETSC_ERR_SUP, "MatGetRowIJ failed");

            Vec v, y;
            PetscCall(MatCreateVecs(J, &v, &y));
            // One-sided differences with explicit residual evaluations, as in the krylov exporter's (exact) dense J dump:
            // F0 = F(U) once, then one F(U + h v_c) per colour. (Probing through MatMult on the central-difference MFFD
            // returned (F(U+hv) - F(U))/(2h), i.e. 0.5 C_J plus corrupted entries; see reports/phase4/SCHUR.md 3.2.)
            SNES snes = (SNES)sctx;
            Vec U, Uw, F0;
            PetscCall(SNESGetSolution(snes, &U));
            PetscCall(VecDuplicate(U, &Uw));
            PetscCall(VecDuplicate(U, &F0));
            // Each residual is evaluated npass times and the last one is used (S4F_SCHUR_JPP_NPASS, default 2): a single
            // evaluation at a new argument was found to respond only on the compact stencil (an internal field lags one call).
            PetscInt npass = 2;
            if (const char* np_ = std::getenv("S4F_SCHUR_JPP_NPASS")) npass = std::atoi(np_);
            for (PetscInt k = 0; k < npass; ++k) PetscCall(SNESComputeFunction(snes, U, F0));
            PetscReal unorm;
            PetscCall(VecNorm(U, NORM_INFINITY, &unorm));
            PetscReal hfac = 1e-6;
            if (const char* hf = std::getenv("S4F_SCHUR_JPP_H")) hfac = std::atof(hf);
            const PetscReal h = hfac*PetscMax(1.0, unorm);
            for (PetscInt c = 0; c < nColors; ++c)
            {
                PetscInt nc;
                const PetscInt* cols;
                PetscCall(ISGetLocalSize(isCol[c], &nc));
                PetscCall(ISGetIndices(isCol[c], &cols));
                PetscCall(VecSet(v, 0.0));
                for (PetscInt k = 0; k < nc; ++k)
                {
                    PetscCall(VecSetValue(v, bs*cols[k] + bs - 1, 1.0, INSERT_VALUES));
                }
                PetscCall(VecAssemblyBegin(v));
                PetscCall(VecAssemblyEnd(v));
                // a fresh zero output vector for every product (as in the krylov exporter's dense J dump): with this
                // MFFD/residual pair a reused output vector carries stale entries that are amplified by 1/(2h)
                PetscCall(VecWAXPY(Uw, h, v, U));
                PetscCall(VecZeroEntries(y));
                for (PetscInt k = 0; k < npass; ++k) PetscCall(SNESComputeFunction(snes, Uw, y));
                PetscCall(VecAXPY(y, -1.0, F0));
                PetscCall(VecScale(y, 1.0/h));
                const PetscScalar* ya;
                PetscCall(VecGetArrayRead(y, &ya));
                for (PetscInt k = 0; k < nc; ++k)
                {
                    const PetscInt i = cols[k];
                    // P symmetric (face-adjacency powers): rows of column i = columns of row i
                    for (PetscInt q = ia[i]; q < ia[i + 1]; ++q)
                    {
                        const PetscInt r = ja[q];
                        PetscCall(MatSetValue(Sp, r, i, ya[bs*r + bs - 1], INSERT_VALUES));
                    }
                }
                PetscCall(VecRestoreArrayRead(y, &ya));
                PetscCall(ISRestoreIndices(isCol[c], &cols));
            }
            PetscCall(MatRestoreRowIJ(P3, 0, PETSC_FALSE, PETSC_FALSE, &nrow, &ia, &ja, &done));
            PetscCall(MatAssemblyBegin(Sp, MAT_FINAL_ASSEMBLY));
            PetscCall(MatAssemblyEnd(Sp, MAT_FINAL_ASSEMBLY));

            {
                PetscReal nrm;
                PetscCall(MatNorm(Sp, NORM_FROBENIUS, &nrm));
                PetscCheck(PetscIsNormalReal(nrm), PETSC_COMM_SELF, PETSC_ERR_FP, "S4F_SCHUR_JPP: probed C_J is not finite (%g)", (double)nrm);
            }
            // + gamma w diag(rowsum A_pp)   ( = - gamma w diag(m) )
            Vec d;
            PetscCall(MatCreateVecs(App, &d, NULL));
            PetscCall(MatGetRowSum(App, d));
            PetscCall(VecScale(d, gammaW));
            PetscCall(MatDiagonalSet(Sp, d, ADD_VALUES));

            PetscCall(VecDestroy(&d));
            PetscCall(VecDestroy(&v));
            PetscCall(VecDestroy(&y));
            // restore the model state to the base U (residual evaluations may leave fields at the last argument)
            for (PetscInt k = 0; k < npass; ++k) PetscCall(SNESComputeFunction(snes, U, F0));
            PetscCall(VecDestroy(&F0));
            PetscCall(VecDestroy(&Uw));
        }
        PetscCall(ISColoringRestoreIS(isc, PETSC_USE_POINTER, &isCol));
        PetscCall(ISColoringDestroy(&isc));
        PetscCall(MatDestroy(&P3));
        PetscCall(MatDestroy(&App));
        PetscCall(ISDestroy(&isp));

        if (const char* f = std::getenv("S4F_SCHUR_JPP_VIEW"))
        {
            PetscViewer vw;
            PetscCall(PetscViewerBinaryOpen(PETSC_COMM_SELF, f, FILE_MODE_WRITE, &vw));
            PetscCall(MatView(Sp, vw));
            PetscCall(PetscViewerDestroy(&vw));
        }
        PetscCall(PetscTime(&t1));
        MatInfo info;
        PetscCall(MatGetInfo(Sp, MAT_LOCAL, &info));
        PetscCall
        (
            PetscPrintf
            (
                PETSC_COMM_SELF,
                "S4F_SchurJpp: np %" PetscInt_FMT " colours %" PetscInt_FMT " (residual evals = npass x (colours + 2))"
                " nnz %.0f gammaW %g setup %.4f s\n",
                np, nColors, info.nz_used, (double)gammaW, (double)(t1 - t0)
            )
        );
        s4fJppSp = Sp;
    }

    if (s4fJppSp)
    {
        PetscCall(PCFieldSplitSetSchurPre(pc, PC_FIELDSPLIT_SCHUR_PRE_USER, s4fJppSp));
    }
    PetscFunctionReturn(PETSC_SUCCESS);
}

extern "C" PetscErrorCode s4fSchurJppSetUp(SNES snes)
{
    PetscFunctionBeginUser;
    if (std::getenv("S4F_SCHUR_JPP_GAMMAW"))
    {
        KSP ksp;
        PetscCall(SNESGetKSP(snes, &ksp));
        PetscCall(KSPSetPreSolve(ksp, s4fSchurJppPreSolve, (void*)snes));
    }
    PetscFunctionReturn(PETSC_SUCCESS);
}
