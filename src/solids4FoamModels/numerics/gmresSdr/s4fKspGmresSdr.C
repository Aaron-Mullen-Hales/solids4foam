/*---------------------------------------------------------------------------*\
License
    This file is part of solids4foam (GPL v3 or later).

Description
    RESEARCH (opt-in): PETSc KSP glue for GMRES-SDR, registered as
        -ksp_type s4f_gmres_sdr
    Only this file uses PETSc private headers (petsc/private/kspimpl.h,
    checked against PETSc 3.22.3); the algorithm is in gmresSdrCore.

    Operator: left preconditioning only, A = P^{-1} J via KSP_PCApplyBAorAB,
    i.e. the same matrix-free Jv and the same P application as GMRES/LGMRES.
    Convergence: the KSP convergence test (ksp->converged, normally
    KSPConvergedDefault with the tolerances SNES set, including
    Eisenstat-Walker) is evaluated only with TRUE left-preconditioned
    residual norms; the sketched estimate only decides when to check and is
    reported to monitors. The recycling space is kept across restarts within
    one KSPSolve and reset at the next KSPSolve (next Newton linearisation).

    Options (prefix -ksp_sdr_): m (default: -ksp_gmres_restart or 100), k 20,
    t 2, s (0 = 4(m+k)), zeta 8, seed 1, safety 1.4, svd_tol 1e-15,
    window_cgs false, deflate true, stats_file <csv>.

\*---------------------------------------------------------------------------*/

#include "s4fKspGmresSdr.H"
#include "gmresSdrCore.H"
#include <petsc/private/kspimpl.h>
#include <cstdio>
#include <cstdlib>
#include <string>

using namespace Foam::gmresSdr;

namespace
{

struct KSP_S4FSDR
{
    Params params;
    Solver* solver = nullptr;
    char statsFile[PETSC_MAX_PATH_LEN] = "";
    long solveCount = 0;
};


class PcLeftOperator
:
    public Operator
{
    KSP ksp_;
    Vec work_;

public:

    PcLeftOperator(KSP ksp, Vec work) : ksp_(ksp), work_(work) {}

    PetscErrorCode apply(Vec x, Vec y) override
    {
        return KSP_PCApplyBAorAB(ksp_, x, y, work_);
    }
};


PetscErrorCode KSPSetUp_S4FSDR(KSP ksp)
{
    KSP_S4FSDR* d = static_cast<KSP_S4FSDR*>(ksp->data);
    PetscFunctionBegin;
    PetscCheck(ksp->pc_side == PC_LEFT, PetscObjectComm((PetscObject)ksp),
               PETSC_ERR_SUP, "s4f_gmres_sdr supports left preconditioning only");
    if (!d->solver) d->solver = new Solver();
    PetscCall(KSPSetWorkVecs(ksp, 4));
    Vec templ = ksp->work[0];
    PetscCall(d->solver->setUp(templ, d->params));
    PetscFunctionReturn(PETSC_SUCCESS);
}


PetscErrorCode KSPSolve_S4FSDR(KSP ksp)
{
    KSP_S4FSDR* d = static_cast<KSP_S4FSDR*>(ksp->data);
    PetscFunctionBegin;

    Vec r = ksp->work[0], t1 = ksp->work[1], t2 = ksp->work[2], pw = ksp->work[3];

    PetscCall(PetscObjectSAWsTakeAccess((PetscObject)ksp));
    ksp->its = 0;
    PetscCall(PetscObjectSAWsGrantAccess((PetscObject)ksp));
    ksp->reason = KSP_CONVERGED_ITERATING;

    // r = P^{-1}(b - J x0)
    PetscCall(KSPInitialResidual(ksp, ksp->vec_sol, t1, t2, r, ksp->vec_rhs));
    PetscReal rnorm0;
    PetscCall(VecNorm(r, NORM_2, &rnorm0));
    KSPCheckNorm(ksp, rnorm0);
    ksp->rnorm = rnorm0;
    PetscCall(KSPLogResidualHistory(ksp, rnorm0));
    PetscCall(KSPMonitor(ksp, 0, rnorm0));
    PetscCall((*ksp->converged)(ksp, 0, rnorm0, &ksp->reason, ksp->cnvP));
    if (ksp->reason) PetscFunctionReturn(PETSC_SUCCESS);

    // Absolute target set by the convergence test at iteration 0
    // (KSPConvergedDefault: max(rtol*||r0||, abstol)); fall back otherwise
    PetscReal ttol = ksp->ttol;
    if (!(ttol > 0)) ttol = PetscMax(ksp->rtol*rnorm0, ksp->abstol);

    Solver& S = *d->solver;
    S.resetRecycle();
    const Stats before = S.stats();

    PcLeftOperator A(ksp, pw);
    PetscInt its = 0;
    int reason = 0;

    Solver::CheckFn check = [ksp](PetscInt it, PetscReal rn, int& rs) -> PetscErrorCode
    {
        PetscFunctionBegin;
        ksp->its = it;
        ksp->rnorm = rn;
        KSPConvergedReason kr = KSP_CONVERGED_ITERATING;
        PetscCall((*ksp->converged)(ksp, it, rn, &kr, ksp->cnvP));
        rs = int(kr);
        PetscFunctionReturn(PETSC_SUCCESS);
    };
    Solver::MonitorFn monitor = [ksp](PetscInt it, PetscReal sres) -> PetscErrorCode
    {
        PetscFunctionBegin;
        ksp->its = it;
        PetscCall(KSPLogResidualHistory(ksp, sres));
        PetscCall(KSPMonitor(ksp, it, sres));
        PetscFunctionReturn(PETSC_SUCCESS);
    };

    PetscCall(S.solve(A, r, ksp->vec_sol, ttol, ksp->max_it, its, check, monitor, reason));

    ksp->its = its;
    ksp->reason = KSPConvergedReason(reason);
    if (!ksp->reason) ksp->reason = KSP_DIVERGED_ITS;

    if (d->statsFile[0])
    {
        PetscMPIInt rank;
        PetscCallMPI(MPI_Comm_rank(PetscObjectComm((PetscObject)ksp), &rank));
        if (rank == 0)
        {
            const Stats& st = S.stats();
            FILE* fp = std::fopen(d->statsFile, "a");
            if (fp)
            {
                if (d->solveCount == 0)
                {
                    std::fprintf(fp, "solve,its,reason,rnorm0,rnorm_true,ttol,cycles,checks,failedChecks,checkApplies,sketches,fusedReductions,orthReductions,restartsDeflated,lastK,maxSafety,m,k,t,s,zeta,seed\n");
                }
                std::fprintf(fp, "%ld,%d,%d,%.10e,%.10e,%.10e,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%d,%.4g,%d,%d,%d,%d,%d,%llu\n",
                    d->solveCount, int(its), int(ksp->reason), double(rnorm0), double(ksp->rnorm), double(ttol),
                    st.cycles - before.cycles, st.checks - before.checks, st.failedChecks - before.failedChecks,
                    st.checkApplies - before.checkApplies, st.sketches - before.sketches,
                    st.fusedReductions - before.fusedReductions, st.orthReductions - before.orthReductions,
                    st.restartsDeflated - before.restartsDeflated, int(st.lastK), double(st.maxSafety),
                    int(d->params.m), int(d->params.k), int(d->params.t), int(S.sketchSize()),
                    int(d->params.zeta), d->params.seed);
                std::fclose(fp);
            }
        }
    }
    d->solveCount++;
    PetscFunctionReturn(PETSC_SUCCESS);
}


PetscErrorCode KSPSetFromOptions_S4FSDR(KSP ksp, PetscOptionItems* PetscOptionsObject)
{
    KSP_S4FSDR* d = static_cast<KSP_S4FSDR*>(ksp->data);
    PetscFunctionBegin;
    PetscOptionsHeadBegin(PetscOptionsObject, "GMRES-SDR (solids4foam research) options");
    PetscInt restart = d->params.m;
    PetscBool flg = PETSC_FALSE;
    PetscCall(PetscOptionsInt("-ksp_gmres_restart", "Arnoldi steps per cycle (alias)", "", restart, &restart, &flg));
    if (flg) d->params.m = restart;
    PetscCall(PetscOptionsInt("-ksp_sdr_m", "Arnoldi steps per cycle", "", d->params.m, &d->params.m, nullptr));
    PetscCall(PetscOptionsInt("-ksp_sdr_k", "Recycling dimension", "", d->params.k, &d->params.k, nullptr));
    PetscCall(PetscOptionsInt("-ksp_sdr_t", "Truncation length", "", d->params.t, &d->params.t, nullptr));
    PetscCall(PetscOptionsInt("-ksp_sdr_s", "Sketch rows (0: 4(m+k))", "", d->params.s, &d->params.s, nullptr));
    PetscCall(PetscOptionsInt("-ksp_sdr_zeta", "Nonzeros per sketch column", "", d->params.zeta, &d->params.zeta, nullptr));
    PetscInt seed = PetscInt(d->params.seed);
    PetscCall(PetscOptionsInt("-ksp_sdr_seed", "Sketch seed", "", seed, &seed, nullptr));
    d->params.seed = (unsigned long long)seed;
    PetscCall(PetscOptionsReal("-ksp_sdr_safety", "Initial safety factor", "", d->params.safety0, &d->params.safety0, nullptr));
    PetscCall(PetscOptionsReal("-ksp_sdr_svd_tol", "Relative SVD truncation", "", d->params.svdTol, &d->params.svdTol, nullptr));
    PetscCall(PetscOptionsBool("-ksp_sdr_window_cgs", "Classical GS in the truncation window", "", d->params.windowCGS, &d->params.windowCGS, nullptr));
    PetscCall(PetscOptionsBool("-ksp_sdr_deflate", "Deflated restarting", "", d->params.deflate, &d->params.deflate, nullptr));
    PetscCall(PetscOptionsString("-ksp_sdr_stats_file", "Per-solve statistics CSV", "", d->statsFile, d->statsFile, sizeof(d->statsFile), nullptr));
    PetscOptionsHeadEnd();
    PetscFunctionReturn(PETSC_SUCCESS);
}


PetscErrorCode KSPView_S4FSDR(KSP ksp, PetscViewer viewer)
{
    KSP_S4FSDR* d = static_cast<KSP_S4FSDR*>(ksp->data);
    PetscBool isascii;
    PetscFunctionBegin;
    PetscCall(PetscObjectTypeCompare((PetscObject)viewer, PETSCVIEWERASCII, &isascii));
    if (isascii)
    {
        PetscCall(PetscViewerASCIIPrintf(viewer,
            "  GMRES-SDR (research): m=%d k=%d t=%d s=%d zeta=%d seed=%llu safety=%g deflate=%d windowCGS=%d\n",
            int(d->params.m), int(d->params.k), int(d->params.t),
            int(d->solver ? d->solver->sketchSize() : d->params.s), int(d->params.zeta),
            d->params.seed, double(d->params.safety0), int(d->params.deflate), int(d->params.windowCGS)));
    }
    PetscFunctionReturn(PETSC_SUCCESS);
}


PetscErrorCode KSPReset_S4FSDR(KSP ksp)
{
    KSP_S4FSDR* d = static_cast<KSP_S4FSDR*>(ksp->data);
    PetscFunctionBegin;
    delete d->solver;
    d->solver = nullptr;
    PetscFunctionReturn(PETSC_SUCCESS);
}


PetscErrorCode KSPDestroy_S4FSDR(KSP ksp)
{
    PetscFunctionBegin;
    PetscCall(KSPReset_S4FSDR(ksp));
    delete static_cast<KSP_S4FSDR*>(ksp->data);
    ksp->data = nullptr;
    PetscCall(KSPDestroyDefault(ksp));
    PetscFunctionReturn(PETSC_SUCCESS);
}


PetscErrorCode KSPCreate_S4FSDR(KSP ksp)
{
    PetscFunctionBegin;
    ksp->data = new KSP_S4FSDR();
    PetscCall(KSPSetSupportedNorm(ksp, KSP_NORM_PRECONDITIONED, PC_LEFT, 3));
    ksp->ops->setup = KSPSetUp_S4FSDR;
    ksp->ops->solve = KSPSolve_S4FSDR;
    ksp->ops->reset = KSPReset_S4FSDR;
    ksp->ops->destroy = KSPDestroy_S4FSDR;
    ksp->ops->view = KSPView_S4FSDR;
    ksp->ops->setfromoptions = KSPSetFromOptions_S4FSDR;
    ksp->ops->buildsolution = KSPBuildSolutionDefault;
    ksp->ops->buildresidual = KSPBuildResidualDefault;
    PetscFunctionReturn(PETSC_SUCCESS);
}

} // End anonymous namespace


extern "C" PetscErrorCode s4fKspGmresSdrRegister(void)
{
    static PetscBool registered = PETSC_FALSE;
    PetscFunctionBegin;
    if (!registered)
    {
        PetscCall(KSPRegister("s4f_gmres_sdr", KSPCreate_S4FSDR));
        registered = PETSC_TRUE;
    }
    PetscFunctionReturn(PETSC_SUCCESS);
}


// RESEARCH (opt-in): true-residual acceptance wrapper for any KSP (left PC)
namespace
{
struct S4FTrueAcceptCtx
{
    void* defCtx = nullptr;
    Vec t = nullptr, v = nullptr, z = nullptr;
    // S4F_KSP_TRUE_ACCEPT=unprec: PC-independent rule ||b - A x|| <= rtol ||b||
    bool unprec = false;
    PetscReal bnorm = 0, rnorm0 = 0, nativeTrue = -1, lastTn = -1;
    PetscInt nativeIt = -1, lastN = -1;
    // S4F_KSP_TRUE_EVERY=k (default 1): evaluate the true residual only when
    // n % k == 0 (and always at the native stop and at max_it)
    PetscInt every = 1;
};

PetscLogEvent evTrueChk_ = 0, evTrueRej_ = 0;

// Unpreconditioned true-residual stopping, checked at every iteration (one
// extra Amat product per iteration, logged as S4F_TrueChk). The default test
// still runs for divergence detection and to record where the native
// (left-preconditioned) test would have stopped.
// v2 (phase-3 audit): NaN/Inf true residual -> KSP_DIVERGED_NANORINF (was:
// ignored, iterating to max_it); a line S4F_TrueUnprecFail is printed when the
// solve ends unconverged at max_it or on NaN (was: silent); ||b|| = 0 defers to
// the native test (was: abstol only); the duplicate call at an LGMRES/GMRES
// restart (same n, same iterate) reuses the previous true residual instead of a
// second Amat product. Iterates and stopping decisions are otherwise unchanged.
PetscErrorCode S4FTrueUnprecTest
(
    KSP ksp, PetscInt n, PetscReal rnorm, KSPConvergedReason* reason,
    S4FTrueAcceptCtx* c
)
{
    PetscFunctionBegin;
    PetscCall(KSPConvergedDefault(ksp, n, rnorm, reason, c->defCtx));
    if (n == 0)
    {
        PetscCall(VecNorm(ksp->vec_rhs, NORM_2, &c->bnorm));
        c->rnorm0 = rnorm; c->nativeIt = -1; c->nativeTrue = -1;
        c->lastN = -1; c->lastTn = -1;
        if (*reason > 0 && c->bnorm > 0) *reason = KSP_CONVERGED_ITERATING;
        PetscFunctionReturn(PETSC_SUCCESS);
    }
    if (*reason < 0 || c->bnorm <= 0) PetscFunctionReturn(PETSC_SUCCESS);
    const bool nativeConv = (*reason > 0);
    *reason = KSP_CONVERGED_ITERATING;
    const bool atMax = (n >= ksp->max_it);
    if
    (
        n != c->lastN && !atMax && n % c->every != 0
     && !(nativeConv && c->nativeIt < 0)
    )
    {
        PetscFunctionReturn(PETSC_SUCCESS);   // not a check iteration
    }
    PetscReal tn = c->lastTn;
    if (n != c->lastN)
    {
        PetscCall(PetscLogEventBegin(evTrueChk_, ksp, 0, 0, 0));
        if (!c->t)
        {
            PetscCall(VecDuplicate(ksp->vec_rhs, &c->t));
            PetscCall(VecDuplicate(ksp->vec_rhs, &c->v));
        }
        Vec r;
        PetscCall(KSPBuildResidual(ksp, c->t, c->v, &r));   // b - A x (no PC)
        PetscCall(VecNorm(r, NORM_2, &tn));
        PetscCall(PetscLogEventEnd(evTrueChk_, ksp, 0, 0, 0));
        c->lastN = n; c->lastTn = tn;
    }
    if (nativeConv && c->nativeIt < 0)
    {
        c->nativeIt = n; c->nativeTrue = tn/c->bnorm;
    }
    if (PetscIsInfOrNanReal(tn))
    {
        *reason = KSP_DIVERGED_NANORINF;
    }
    else if (tn <= PetscMax(ksp->rtol*c->bnorm, ksp->abstol))
    {
        *reason = KSP_CONVERGED_RTOL;
        PetscCall(PetscPrintf(PetscObjectComm((PetscObject)ksp),
            "S4F_TrueUnprec its %d true %.6e native %.6e nativeStopIt %d nativeStopTrue %.6e\n",
            int(n), double(tn/c->bnorm), double(rnorm/c->rnorm0),
            int(c->nativeIt), double(c->nativeTrue)));
    }
    if (*reason < 0 || (atMax && *reason == KSP_CONVERGED_ITERATING))
    {
        PetscCall(PetscPrintf(PetscObjectComm((PetscObject)ksp),
            "S4F_TrueUnprecFail its %d true %.6e native %.6e nativeStopIt %d nativeStopTrue %.6e reason %s\n",
            int(n), double(tn/c->bnorm), double(rnorm/c->rnorm0),
            int(c->nativeIt), double(c->nativeTrue),
            *reason < 0 ? "DIVERGED_NANORINF" : "DIVERGED_ITS"));
    }
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode S4FTrueAcceptDestroy(void* ctx)
{
    PetscFunctionBegin;
    S4FTrueAcceptCtx* c = static_cast<S4FTrueAcceptCtx*>(ctx);
    if (c)
    {
        PetscCall(KSPConvergedDefaultDestroy(c->defCtx));
        PetscCall(VecDestroy(&c->t));
        PetscCall(VecDestroy(&c->v));
        PetscCall(VecDestroy(&c->z));
        delete c;
    }
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode S4FTrueAcceptTest
(
    KSP ksp, PetscInt n, PetscReal rnorm, KSPConvergedReason* reason, void* ctx
)
{
    PetscFunctionBegin;
    S4FTrueAcceptCtx* c = static_cast<S4FTrueAcceptCtx*>(ctx);
    if (c->unprec)
    {
        PetscCall(S4FTrueUnprecTest(ksp, n, rnorm, reason, c));
        PetscFunctionReturn(PETSC_SUCCESS);
    }
    PetscCall(KSPConvergedDefault(ksp, n, rnorm, reason, c->defCtx));
    if
    (
        n > 0
     && (*reason == KSP_CONVERGED_RTOL || *reason == KSP_CONVERGED_ATOL)
     && ksp->pc_side == PC_LEFT
    )
    {
        PetscCall(PetscLogEventBegin(evTrueChk_, ksp, 0, 0, 0));
        if (!c->t)
        {
            PetscCall(VecDuplicate(ksp->vec_rhs, &c->t));
            PetscCall(VecDuplicate(ksp->vec_rhs, &c->v));
            PetscCall(VecDuplicate(ksp->vec_rhs, &c->z));
        }
        // KSPBuildSolution returns x0 unless the KSP is still iterating
        const KSPConvergedReason accepted = *reason;
        *reason = KSP_CONVERGED_ITERATING;
        Vec r;
        PetscCall(KSPBuildResidual(ksp, c->t, c->v, &r));   // b - A x
        *reason = accepted;
        PetscCall(KSP_PCApply(ksp, r, c->z));
        PetscReal tn;
        PetscCall(VecNorm(c->z, NORM_2, &tn));
        PetscCall(PetscLogEventEnd(evTrueChk_, ksp, 0, 0, 0));
        if (std::getenv("S4F_KSP_TRUE_ACCEPT_VERBOSE"))
        {
            PetscCall(PetscPrintf(PetscObjectComm((PetscObject)ksp),
                "S4F_TrueChk n %d rnorm %.6e true %.6e ttol %.6e\n",
                int(n), double(rnorm), double(tn), double(ksp->ttol)));
        }
        if (tn > ksp->ttol)
        {
            PetscCall(PetscLogEventBegin(evTrueRej_, ksp, 0, 0, 0));
            PetscCall(PetscLogEventEnd(evTrueRej_, ksp, 0, 0, 0));
            *reason = KSP_CONVERGED_ITERATING;
        }
        else
        {
            ksp->rnorm = tn;
        }
    }
    PetscFunctionReturn(PETSC_SUCCESS);
}
} // End anonymous namespace


extern "C" PetscErrorCode s4fKspTrueAcceptSetUp(KSP ksp)
{
    PetscFunctionBegin;
    if (!evTrueChk_)
    {
        PetscClassId cid;
        PetscCall(PetscClassIdRegister("S4F true accept", &cid));
        PetscCall(PetscLogEventRegister("S4F_TrueChk", cid, &evTrueChk_));
        PetscCall(PetscLogEventRegister("S4F_TrueRej", cid, &evTrueRej_));
    }
    S4FTrueAcceptCtx* c = new S4FTrueAcceptCtx();
    PetscCall(KSPConvergedDefaultCreate(&c->defCtx));
    {
        const char* mode = std::getenv("S4F_KSP_TRUE_ACCEPT");
        c->unprec = mode && std::string(mode) == "unprec";
        const char* every = std::getenv("S4F_KSP_TRUE_EVERY");
        if (every && std::atoi(every) > 1) c->every = std::atoi(every);
    }
    PetscCall(KSPSetConvergenceTest(ksp, S4FTrueAcceptTest, c, S4FTrueAcceptDestroy));
    PetscFunctionReturn(PETSC_SUCCESS);
}
