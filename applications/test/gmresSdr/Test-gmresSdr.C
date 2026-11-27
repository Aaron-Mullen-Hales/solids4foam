/*---------------------------------------------------------------------------*\
Description
    RESEARCH: standalone verification of GMRES-SDR (gmresSdrCore +
    s4f_gmres_sdr KSP glue) on a nonsymmetric reference problem with a
    known solution: upwind convection-diffusion on an n x n grid,
        -lap(u) + c (u_x + 0.5 u_y) = f,   x* known,  b = A x*.
    Built with Allwmake in this directory (plain PETSc program, no OpenFOAM).

    Usage: Test-gmresSdr [-n 48] [-conv 40] [-mode core|ksp] [-export dir]
           plus -ksp_* / -pc_* options (mode ksp) or -ksp_sdr_* (both).
    mode core: calls gmresSdr::Solver directly with A (or P^{-1}A via
               -pc_type) and records the true residual at every check.
    mode ksp:  KSPSolve with -ksp_type s4f_gmres_sdr (or any KSP).
    -export:   writes A (COO), b, x*, the explicit sketch S and the check
               history, for the independent reference (gmresSdrReference.py).
\*---------------------------------------------------------------------------*/

#include <petscksp.h>
#include <cstdio>
#include <cmath>
#include <string>
#include <vector>
#include "gmresSdrCore.H"
#include "s4fKspGmresSdr.H"

using namespace Foam::gmresSdr;

class MatPcOperator : public Operator
{
    Mat A_; PC pc_; Vec w_;
public:
    MatPcOperator(Mat A, PC pc, Vec w) : A_(A), pc_(pc), w_(w) {}
    PetscErrorCode apply(Vec x, Vec y) override
    {
        PetscFunctionBeginUser;
        if (pc_) { PetscCall(MatMult(A_, x, w_)); PetscCall(PCApply(pc_, w_, y)); }
        else { PetscCall(MatMult(A_, x, y)); }
        PetscFunctionReturn(PETSC_SUCCESS);
    }
};

int main(int argc, char** argv)
{
    PetscCall(PetscInitialize(&argc, &argv, nullptr, nullptr));
    PetscCall(s4fKspGmresSdrRegister());
    PetscInt n = 48;
    PetscReal conv = 40.0;
    char mode[64] = "ksp", exportDir[PETSC_MAX_PATH_LEN] = "";
    PetscCall(PetscOptionsGetInt(nullptr, nullptr, "-n", &n, nullptr));
    PetscCall(PetscOptionsGetReal(nullptr, nullptr, "-conv", &conv, nullptr));
    PetscCall(PetscOptionsGetString(nullptr, nullptr, "-mode", mode, sizeof(mode), nullptr));
    PetscCall(PetscOptionsGetString(nullptr, nullptr, "-export", exportDir, sizeof(exportDir), nullptr));
    const PetscInt N = n*n;
    const PetscReal h = 1.0/(n + 1);

    Mat A;
    PetscCall(MatCreateAIJ(PETSC_COMM_WORLD, PETSC_DECIDE, PETSC_DECIDE, N, N, 5, nullptr, 2, nullptr, &A));
    PetscInt rs, re;
    PetscCall(MatGetOwnershipRange(A, &rs, &re));
    for (PetscInt row = rs; row < re; ++row)
    {
        const PetscInt i = row % n, j = row / n;
        const PetscReal cx = conv, cy = 0.5*conv;
        // diffusion (5-point) + first-order upwind convection (cx, cy > 0)
        PetscReal diag = 4.0/(h*h) + cx/h + cy/h;
        PetscCall(MatSetValue(A, row, row, diag, INSERT_VALUES));
        if (i > 0) PetscCall(MatSetValue(A, row, row - 1, -1.0/(h*h) - cx/h, INSERT_VALUES));
        if (i < n - 1) PetscCall(MatSetValue(A, row, row + 1, -1.0/(h*h), INSERT_VALUES));
        if (j > 0) PetscCall(MatSetValue(A, row, row - n, -1.0/(h*h) - cy/h, INSERT_VALUES));
        if (j < n - 1) PetscCall(MatSetValue(A, row, row + n, -1.0/(h*h), INSERT_VALUES));
    }
    PetscCall(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY));
    PetscCall(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY));

    Vec xs, b, x;
    PetscCall(MatCreateVecs(A, &xs, &b));
    PetscCall(VecDuplicate(xs, &x));
    for (PetscInt row = rs; row < re; ++row)
    {
        const PetscReal X = (row % n + 1)*h, Y = (row / n + 1)*h;
        PetscCall(VecSetValue(xs, row, std::sin(3*M_PI*X)*std::cos(2*M_PI*Y) + X*Y, INSERT_VALUES));
    }
    PetscCall(VecAssemblyBegin(xs)); PetscCall(VecAssemblyEnd(xs));
    PetscCall(MatMult(A, xs, b));
    PetscReal nb;
    PetscCall(VecNorm(b, NORM_2, &nb));
    PetscCall(VecScale(b, 1.0/nb));     // unit rhs (as the reference scripts)
    PetscCall(VecScale(xs, 1.0/nb));
    PetscCall(VecSet(x, 0.0));

    PetscReal rtol = 1e-10;
    PetscCall(PetscOptionsGetReal(nullptr, nullptr, "-ksp_rtol", &rtol, nullptr));
    PetscInt its = 0;
    int reason = 0;
    std::vector<double> checkHist;

    if (std::string(mode) == "core")
    {
        Params p;
        PetscCall(PetscOptionsGetInt(nullptr, nullptr, "-ksp_sdr_m", &p.m, nullptr));
        PetscCall(PetscOptionsGetInt(nullptr, nullptr, "-ksp_sdr_k", &p.k, nullptr));
        PetscCall(PetscOptionsGetInt(nullptr, nullptr, "-ksp_sdr_t", &p.t, nullptr));
        PetscCall(PetscOptionsGetInt(nullptr, nullptr, "-ksp_sdr_s", &p.s, nullptr));
        PetscCall(PetscOptionsGetInt(nullptr, nullptr, "-ksp_sdr_zeta", &p.zeta, nullptr));
        PetscInt seed = 1;
        PetscCall(PetscOptionsGetInt(nullptr, nullptr, "-ksp_sdr_seed", &seed, nullptr));
        p.seed = (unsigned long long)seed;
        PetscCall(PetscOptionsGetBool(nullptr, nullptr, "-ksp_sdr_deflate", &p.deflate, nullptr));
        Solver S;
        PetscCall(S.setUp(b, p));
        Vec r, w;
        PetscCall(VecDuplicate(b, &r)); PetscCall(VecDuplicate(b, &w));
        PetscCall(VecCopy(b, r));
        MatPcOperator op(A, nullptr, w);
        const PetscReal tol = rtol;   // ||b|| = 1
        Solver::CheckFn check = [&](PetscInt, PetscReal rn, int& rsn) -> PetscErrorCode
        { checkHist.push_back(rn); rsn = (rn < tol) ? 2 : 0; return PETSC_SUCCESS; };
        Solver::MonitorFn mon = [&](PetscInt, PetscReal) -> PetscErrorCode { return PETSC_SUCCESS; };
        PetscCall(S.solve(op, r, x, tol, 100000, its, check, mon, reason));
        const Stats& st = S.stats();
        PetscCall(PetscPrintf(PETSC_COMM_WORLD,
            "core: its %d cycles %ld checks %ld failedChecks %ld checkApplies %ld deflatedRestarts %ld k %d maxSafety %.3g s %d\n",
            int(its), st.cycles, st.checks, st.failedChecks, st.checkApplies, st.restartsDeflated, int(st.lastK), double(st.maxSafety), int(S.sketchSize())));

        if (exportDir[0])
        {
            PetscMPIInt size;
            PetscCallMPI(MPI_Comm_size(PETSC_COMM_WORLD, &size));
            PetscCheck(size == 1, PETSC_COMM_WORLD, PETSC_ERR_SUP, "export in serial only");
            std::string d(exportDir);
            FILE* fp = std::fopen((d + "/A.txt").c_str(), "w");
            for (PetscInt row = 0; row < N; ++row)
            {
                PetscInt nc; const PetscInt* cols; const PetscScalar* vals;
                PetscCall(MatGetRow(A, row, &nc, &cols, &vals));
                for (PetscInt c = 0; c < nc; ++c) std::fprintf(fp, "%d %d %.17g\n", int(row), int(cols[c]), double(vals[c]));
                PetscCall(MatRestoreRow(A, row, &nc, &cols, &vals));
            }
            std::fclose(fp);
            const PetscScalar *bb, *xx;
            PetscCall(VecGetArrayRead(b, &bb)); PetscCall(VecGetArrayRead(xs, &xx));
            fp = std::fopen((d + "/b.txt").c_str(), "w");
            for (PetscInt i = 0; i < N; ++i) std::fprintf(fp, "%.17g %.17g\n", double(bb[i]), double(xx[i]));
            std::fclose(fp);
            PetscCall(VecRestoreArrayRead(b, &bb)); PetscCall(VecRestoreArrayRead(xs, &xx));
            std::vector<PetscInt> sr, sc; std::vector<double> sv;
            S.sketch().localEntries(sr, sc, sv);
            fp = std::fopen((d + "/S.txt").c_str(), "w");
            std::fprintf(fp, "%d %d\n", int(S.sketchSize()), int(N));
            for (size_t e = 0; e < sr.size(); ++e) std::fprintf(fp, "%d %d %.17g\n", int(sr[e]), int(sc[e]), sv[e]);
            std::fclose(fp);
            fp = std::fopen((d + "/checks_cpp.txt").c_str(), "w");
            for (double v : checkHist) std::fprintf(fp, "%.17g\n", v);
            std::fclose(fp);
            fp = std::fopen((d + "/params.txt").c_str(), "w");
            std::fprintf(fp, "m %d\nk %d\nt %d\ntol %.17g\ndeflate %d\nits %d\n", int(p.m), int(p.k), int(p.t), double(tol), int(p.deflate), int(its));
            std::fclose(fp);
        }
        PetscCall(VecDestroy(&r)); PetscCall(VecDestroy(&w));
    }
    else
    {
        KSP ksp;
        PetscCall(KSPCreate(PETSC_COMM_WORLD, &ksp));
        PetscCall(KSPSetOperators(ksp, A, A));
        PetscCall(KSPSetPCSide(ksp, PC_LEFT));
        PetscCall(KSPSetTolerances(ksp, rtol, 1e-50, PETSC_DEFAULT, 100000));
        PetscCall(KSPSetFromOptions(ksp));
        PetscCall(KSPSolve(ksp, b, x));
        KSPConvergedReason kr;
        PetscCall(KSPGetIterationNumber(ksp, &its));
        PetscCall(KSPGetConvergedReason(ksp, &kr));
        reason = int(kr);
        KSPType kt;
        PetscCall(KSPGetType(ksp, &kt));
        PetscCall(PetscPrintf(PETSC_COMM_WORLD, "ksp %s: its %d reason %s\n", kt, int(its), KSPConvergedReasons[kr]));
        PetscCall(KSPDestroy(&ksp));
    }

    // Verification against the known solution
    Vec r2;
    PetscCall(VecDuplicate(b, &r2));
    PetscCall(MatMult(A, x, r2));
    PetscCall(VecAYPX(r2, -1.0, b));
    PetscReal rn, en, xn;
    PetscCall(VecNorm(r2, NORM_2, &rn));
    PetscCall(VecAXPY(x, -1.0, xs));
    PetscCall(VecNorm(x, NORM_2, &en));
    PetscCall(VecNorm(xs, NORM_2, &xn));
    PetscCall(PetscPrintf(PETSC_COMM_WORLD,
        "N %d reason %d its %d  ||b-Ax||/||b|| %.3e  ||x-x*||/||x*|| %.3e\n",
        int(N), reason, int(its), double(rn), double(en/xn)));

    PetscCall(VecDestroy(&r2)); PetscCall(VecDestroy(&xs)); PetscCall(VecDestroy(&b)); PetscCall(VecDestroy(&x));
    PetscCall(MatDestroy(&A));
    PetscCall(PetscFinalize());
    return 0;
}
