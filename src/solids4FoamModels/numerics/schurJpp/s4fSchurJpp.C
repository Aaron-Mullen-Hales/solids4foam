/*---------------------------------------------------------------------------*\
    RESEARCH (land-schur phases 4-5, opt-in). See s4fSchurJpp.H and README.md.
\*---------------------------------------------------------------------------*/

#include "s4fSchurJpp.H"
#include "foamPetscSnesHelper.H"
#include "nonLinGeomTotalLagTotalDispSolid.H"
#include "boundBox.H"
#include <petscksp.h>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <sstream>
#include <algorithm>

namespace
{
    Mat s4fJppSp = nullptr;      // persistent user Schur matrix
    Mat s4fJppCJ = nullptr;      // assembled C_J (kept only for checks/dumps)
    Vec s4fJppShift = nullptr;   // gammaW*rowsum(A_pp) (assembled path)
    bool s4fJppTried = false;
    PetscInt s4fJppCalls = 0;    // number of pre-solve calls (= linear solves)
    std::vector<double> s4fJppInputs;   // reuse rule: the inputs C_J was built from
    PetscInt s4fJppRebuilds = 0;

    bool envOn(const char* name)
    {
        const char* e = std::getenv(name);
        return e && *e && std::strcmp(e, "0") != 0;
    }

    Foam::solidModels::nonLinGeomTotalLagTotalDispSolid* s4fJppModel(SNES snes)
    {
        void* ctx = nullptr;
        if (SNESGetApplicationContext(snes, &ctx) != PETSC_SUCCESS || !ctx)
        {
            return nullptr;
        }
        appCtxfoamPetscSnesHelper* user = static_cast<appCtxfoamPetscSnesHelper*>(ctx);
        return dynamic_cast<Foam::solidModels::nonLinGeomTotalLagTotalDispSolid*>(&user->solMod_);
    }

    bool s4fJppCheckNow(PetscInt call)
    {
        const char* at = std::getenv("S4F_SCHUR_JPP_CHECK_AT");
        if (!at) return call == 0;
        std::stringstream ss(at);
        std::string tok;
        while (std::getline(ss, tok, ','))
        {
            if (!tok.empty() && std::atol(tok.c_str()) == call) return true;
        }
        return false;
    }

    // Assembled path: Sp = C_J + gammaW*diag(rowsum(A_pp)) = C_J - gamma*w*diag(m), m = -A_pp*1
    PetscErrorCode s4fJppAssemble
    (
        Foam::solidModels::nonLinGeomTotalLagTotalDispSolid& mdl, Mat A, PetscInt bs, PetscReal gammaW,
        Mat* Sp, Mat* CJkeep, Vec* shift, Vec* mass, Vec* m
    )
    {
        PetscFunctionBeginUser;
        Mat CJ;
        Vec dm;
        mdl.assemblePressureJacobianBlock(&CJ, &dm);

        // m = -A_pp*1 from the assembled Pmat (the phase-5 definition of W)
        IS isp;
        Mat App;
        {
            PetscInt rs, re;
            PetscCall(MatGetOwnershipRange(A, &rs, &re));
            PetscCall(ISCreateStride(PetscObjectComm((PetscObject)A), (re - rs)/bs, rs + bs - 1, bs, &isp));
        }
        PetscCall(MatCreateSubMatrix(A, isp, isp, MAT_INITIAL_MATRIX, &App));
        Vec rsum;
        PetscCall(MatCreateVecs(CJ, &rsum, NULL));
        {
            Vec t;
            PetscCall(MatCreateVecs(App, NULL, &t));
            PetscCall(MatGetRowSum(App, t));
            const PetscScalar* ta;
            PetscScalar* ra;
            PetscInt nl, nl2;
            PetscCall(VecGetLocalSize(t, &nl));
            PetscCall(VecGetLocalSize(rsum, &nl2));
            PetscCheck(nl == nl2, PETSC_COMM_SELF, PETSC_ERR_PLIB, "S4F_SCHUR_JPP: pressure layout mismatch");
            PetscCall(VecGetArrayRead(t, &ta));
            PetscCall(VecGetArray(rsum, &ra));
            for (PetscInt i = 0; i < nl; ++i) ra[i] = ta[i];
            PetscCall(VecRestoreArray(rsum, &ra));
            PetscCall(VecRestoreArrayRead(t, &ta));
            PetscCall(VecDestroy(&t));
        }
        PetscCall(MatDestroy(&App));
        PetscCall(ISDestroy(&isp));

        if (CJkeep) PetscCall(MatDuplicate(CJ, MAT_COPY_VALUES, CJkeep));
        if (m)
        {
            PetscCall(VecDuplicate(rsum, m));
            PetscCall(VecCopy(rsum, *m));
            PetscCall(VecScale(*m, -1.0));
        }
        PetscCall(VecScale(rsum, gammaW));
        PetscCall(MatDiagonalSet(CJ, rsum, ADD_VALUES));
        *Sp = CJ;
        *shift = rsum;
        if (mass) *mass = dm;
        else PetscCall(VecDestroy(&dm));
        PetscFunctionReturn(PETSC_SUCCESS);
    }

    PetscErrorCode s4fJppViewMat(Mat M, const std::string& f)
    {
        PetscFunctionBeginUser;
        PetscViewer vw;
        PetscCall(PetscViewerBinaryOpen(PetscObjectComm((PetscObject)M), f.c_str(), FILE_MODE_WRITE, &vw));
        PetscCall(MatView(M, vw));
        PetscCall(PetscViewerDestroy(&vw));
        PetscFunctionReturn(PETSC_SUCCESS);
    }

    PetscErrorCode s4fJppViewVecs(const std::vector<Vec>& vs, const std::string& f)
    {
        PetscFunctionBeginUser;
        if (vs.empty()) PetscFunctionReturn(PETSC_SUCCESS);
        PetscViewer vw;
        PetscCall(PetscViewerBinaryOpen(PetscObjectComm((PetscObject)vs[0]), f.c_str(), FILE_MODE_WRITE, &vw));
        for (Vec v : vs) PetscCall(VecView(v, vw));
        PetscCall(PetscViewerDestroy(&vw));
        PetscFunctionReturn(PETSC_SUCCESS);
    }

    PetscReal s4fRel(Vec a, Vec ref, NormType t)
    {
        Vec d;
        PetscReal nd = 0, nr = 0;
        VecDuplicate(a, &d);
        VecWAXPY(d, -1.0, ref, a);
        VecNorm(d, t, &nd);
        VecNorm(ref, t, &nr);
        VecDestroy(&d);
        return nr > 0 ? nd/nr : nd;
    }

    // pressure components (bs*i + bs - 1) of a full-space vector into a pressure-space vector
    PetscErrorCode s4fJppPressurePart(Vec full, PetscInt bs, Vec p)
    {
        PetscFunctionBeginUser;
        const PetscScalar* f;
        PetscScalar* a;
        PetscInt n;
        PetscCall(VecGetLocalSize(p, &n));
        PetscCall(VecGetArrayRead(full, &f));
        PetscCall(VecGetArray(p, &a));
        for (PetscInt i = 0; i < n; ++i) a[i] = f[bs*i + bs - 1];
        PetscCall(VecRestoreArray(p, &a));
        PetscCall(VecRestoreArrayRead(full, &f));
        PetscFunctionReturn(PETSC_SUCCESS);
    }

    // Checks of C_J (S4F_SCHUR_JPP_CHECK=<prefix>|1) at the linear solves listed in S4F_SCHUR_JPP_CHECK_AT
    // (default 0). For every test vector v (pressure space):
    //   y_asm = C_J v (assembled matrix);
    //   y_op  = the residual code path's linear pressure action (stabilisation model + kappa), no differencing;
    //   y_fd  = (F(U + h v) - F(U))_p / h with SNES-layout (block size 4) vectors, for two h;
    // and, for the first vector, the phase-4 probe's vectors (MatCreateVecs on the MFFD J, block size 1):
    //   y_bs1 = one-sided difference into a bs-1 output vector minus F(U) (= phase-4 build 5),
    //   MatMult(J) with bs-1 vectors (= phase-4 builds 3-4) and with bs-4 vectors (the KSP's own layout).
    PetscErrorCode s4fJppCheck
    (
        SNES snes, KSP ksp, Foam::solidModels::nonLinGeomTotalLagTotalDispSolid& mdl, Mat CJ, PetscInt call
    )
    {
        PetscFunctionBeginUser;
        const char* prefix = std::getenv("S4F_SCHUR_JPP_CHECK");
        MPI_Comm comm = PetscObjectComm((PetscObject)CJ);
        PetscMPIInt size;
        PetscCallMPI(MPI_Comm_size(comm, &size));

        Mat J, A;
        PetscCall(KSPGetOperators(ksp, &J, &A));
        Vec U;
        PetscCall(SNESGetSolution(snes, &U));
        PetscInt bsU, nlocP, NP;
        PetscCall(VecGetBlockSize(U, &bsU));
        PetscCall(MatGetLocalSize(CJ, &nlocP, NULL));
        PetscCall(MatGetSize(CJ, &NP, NULL));

        // ---- test vectors: in-code families (decomposition independent) + optional file (serial ordering)
        const Foam::fvMesh& mesh = mdl.mesh();
        const Foam::vectorField& C = mesh.C().primitiveField();
        const Foam::boundBox bb(mesh.points(), true);
        const Foam::vector span = bb.span();
        std::vector<std::pair<std::string, Foam::scalarField>> tv;
        tv.emplace_back("constant", Foam::scalarField(nlocP, 1.0));
        {
            Foam::scalarField s(nlocP);
            forAll(s, i)
            {
                const Foam::vector x = Foam::cmptDivide(C[i] - bb.min(), span);
                s[i] = std::cos(M_PI*x.x())*std::cos(M_PI*x.y())*std::cos(M_PI*x.z()) + 0.3*x.z();
            }
            tv.emplace_back("smooth-analytic", s);
        }
        {
            // boundary-localised: smooth function on the cells adjacent to a non-coupled patch, zero elsewhere
            Foam::scalarField s(nlocP, 0.0);
            forAll(mesh.boundary(), patchI)
            {
                const Foam::fvPatch& fp = mesh.boundary()[patchI];
                if (fp.coupled()) continue;
                for (const Foam::label c : fp.faceCells())
                {
                    const Foam::vector x = Foam::cmptDivide(C[c] - bb.min(), span);
                    s[c] = 1.0 + 0.5*std::sin(2*M_PI*x.z())*std::cos(2*M_PI*x.x());
                }
            }
            tv.emplace_back("boundary-layer", s);
        }
        {
            // mesh-scale / random: hash of the rounded normalised cell centre (decomposition independent)
            Foam::scalarField s(nlocP), r(nlocP);
            forAll(s, i)
            {
                const Foam::vector x = Foam::cmptDivide(C[i] - bb.min(), span);
                unsigned long long hsh = 1469598103934665603ULL;
                for (int d = 0; d < 3; ++d)
                {
                    const long long q = (long long)std::llround(x[d]*1e7);
                    hsh = (hsh ^ (unsigned long long)q)*1099511628211ULL;
                    hsh ^= hsh >> 29;
                }
                r[i] = double(hsh % 2000001ULL)/1000000.0 - 1.0;
                s[i] = ((hsh >> 32) & 1ULL) ? 1.0 : -1.0;
            }
            tv.emplace_back("random-sign-hash", s);
            tv.emplace_back("random-uniform-hash", r);
        }
        if (const char* vf = std::getenv("S4F_SCHUR_JPP_CHECK_VECS"))
        {
            const char* nvs = std::getenv("S4F_SCHUR_JPP_CHECK_NV");
            const PetscInt nv = nvs ? std::atoi(nvs) : 0;
            PetscViewer lv;
            PetscCall(PetscViewerBinaryOpen(comm, vf, FILE_MODE_READ, &lv));
            for (PetscInt k = 0; k < nv; ++k)
            {
                Vec t;
                PetscCall(MatCreateVecs(CJ, &t, NULL));
                PetscCall(VecLoad(t, lv));
                Foam::scalarField s(nlocP);
                const PetscScalar* ta;
                PetscCall(VecGetArrayRead(t, &ta));
                forAll(s, i) s[i] = ta[i];
                PetscCall(VecRestoreArrayRead(t, &ta));
                PetscCall(VecDestroy(&t));
                tv.emplace_back("file-" + std::to_string((long)k), s);
            }
            PetscCall(PetscViewerDestroy(&lv));
        }

        // ---- base residual with SNES-layout vectors
        Vec F0, Uw, Fw;
        PetscCall(VecDuplicate(U, &F0));
        PetscCall(VecDuplicate(U, &Uw));
        PetscCall(VecDuplicate(U, &Fw));
        PetscCall(SNESComputeFunction(snes, U, F0));
        PetscReal unorm, f0p;
        PetscCall(VecNorm(U, NORM_INFINITY, &unorm));
        {
            Vec t;
            PetscCall(MatCreateVecs(CJ, &t, NULL));
            PetscCall(s4fJppPressurePart(F0, bsU, t));
            PetscCall(VecNorm(t, NORM_INFINITY, &f0p));
            PetscCall(VecDestroy(&t));
        }
        PetscReal hf[2] = {1e-3, 1.0};
        if (const char* h = std::getenv("S4F_SCHUR_JPP_CHECK_H")) hf[1] = std::atof(h);
        PetscInt bsJ = -1;
        Vec ybs1 = nullptr, vbs1 = nullptr;
        if (size == 1)
        {
            PetscCall(MatCreateVecs(J, &vbs1, &ybs1));
            PetscCall(VecGetBlockSize(ybs1, &bsJ));
        }
        PetscCall
        (
            PetscPrintf
            (
                comm, "S4F_SchurJppCheck: call %" PetscInt_FMT " np %" PetscInt_FMT " blockSize(U) %" PetscInt_FMT
                " blockSize(MatCreateVecs(J)) %" PetscInt_FMT " |U|inf %.6e |F_p(U)|inf %.6e nvec %d\n",
                call, NP, bsU, bsJ, (double)unorm, (double)f0p, (int)tv.size()
            )
        );

        std::vector<Vec> out;
        for (size_t k = 0; k < tv.size(); ++k)
        {
            const Foam::scalarField& s = tv[k].second;
            Vec v, yA, yO, yF[2];
            PetscCall(MatCreateVecs(CJ, &v, &yA));
            PetscCall(VecDuplicate(yA, &yO));
            PetscCall(VecDuplicate(yA, &yF[0]));
            PetscCall(VecDuplicate(yA, &yF[1]));
            {
                PetscScalar* a;
                PetscCall(VecGetArray(v, &a));
                forAll(s, i) a[i] = s[i];
                PetscCall(VecRestoreArray(v, &a));
            }
            PetscReal vinf;
            PetscCall(VecNorm(v, NORM_INFINITY, &vinf));
            if (vinf == 0) vinf = 1;
            PetscCall(MatMult(CJ, v, yA));

            // residual code path, no differencing
            {
                Foam::scalarField y(nlocP);
                mdl.pressureBlockActionByResidualCode(s, y);
                PetscScalar* a;
                PetscCall(VecGetArray(yO, &a));
                forAll(y, i) a[i] = y[i];
                PetscCall(VecRestoreArray(yO, &a));
            }

            // one-sided finite differences of the full residual (pressure-only perturbation)
            for (int j = 0; j < 2; ++j)
            {
                const PetscReal h = hf[j]*PetscMax(1.0, unorm)/vinf;
                PetscCall(VecCopy(U, Uw));
                {
                    PetscScalar* a;
                    PetscCall(VecGetArray(Uw, &a));
                    forAll(s, i) a[bsU*i + bsU - 1] += h*s[i];
                    PetscCall(VecRestoreArray(Uw, &a));
                }
                PetscCall(VecZeroEntries(Fw));
                PetscCall(SNESComputeFunction(snes, Uw, Fw));
                PetscCall(VecAXPY(Fw, -1.0, F0));
                PetscCall(VecScale(Fw, 1.0/h));
                PetscCall(s4fJppPressurePart(Fw, bsU, yF[j]));

                if (ybs1 && j == 0 && k == 0)
                {
                    // (a) phase-4 build 5: output vector from MatCreateVecs(J), minus F(U) (bs 4)
                    PetscCall(VecZeroEntries(ybs1));
                    PetscCall(SNESComputeFunction(snes, Uw, ybs1));
                    PetscCall(VecAXPY(ybs1, -1.0, F0));
                    PetscCall(VecScale(ybs1, 1.0/h));
                    const PetscScalar *b, *ya;
                    PetscCall(VecGetArrayRead(ybs1, &b));
                    PetscCall(VecGetArrayRead(yA, &ya));
                    PetscInt nZeroHigh = 0, nHigh = 0, nZero = 0;
                    PetscReal dMax = 0, refMax = 0;
                    for (PetscInt i = 0; i < nlocP; ++i)
                    {
                        const PetscInt idx = bsU*i + bsU - 1;
                        if (idx > nlocP + 2) { nHigh++; if (b[idx] == 0.0) nZeroHigh++; }
                        if (b[idx] == 0.0) nZero++;
                        dMax = PetscMax(dMax, PetscAbsScalar(b[idx] - ya[i]));
                        refMax = PetscMax(refMax, PetscAbsScalar(ya[i]));
                    }
                    PetscCall(VecRestoreArrayRead(yA, &ya));
                    PetscCall(VecRestoreArrayRead(ybs1, &b));
                    PetscCall
                    (
                        PetscPrintf
                        (
                            comm, "S4F_SchurJppCheck: [phase-4 build-5 probe, bs-1 output] pressure rows exactly 0:"
                            " %" PetscInt_FMT " of %" PetscInt_FMT " (rows with index > nc+2: %" PetscInt_FMT
                            ", of which 0: %" PetscInt_FMT "); max|y - C_J v|/max|C_J v| = %.3e\n",
                            nZero, nlocP, nHigh, nZeroHigh, (double)(dMax/PetscMax(refMax, 1e-300))
                        )
                    );
                }
            }

            if (ybs1 && k == 0)
            {
                // (b) MatMult on the MFFD operator (central differences in this PETSc build), with the phase-4
                // probe's bs-1 vectors and with SNES-layout bs-4 vectors
                Vec v4, y4, p1, p4;
                PetscCall(VecDuplicate(U, &v4));
                PetscCall(VecDuplicate(U, &y4));
                PetscCall(VecDuplicate(yA, &p1));
                PetscCall(VecDuplicate(yA, &p4));
                PetscCall(VecZeroEntries(v4));
                {
                    PetscScalar* a;
                    PetscCall(VecGetArray(v4, &a));
                    forAll(s, i) a[bsU*i + bsU - 1] = s[i];
                    PetscCall(VecRestoreArray(v4, &a));
                }
                PetscCall(VecCopy(v4, vbs1));
                PetscCall(VecZeroEntries(ybs1));
                PetscCall(MatMult(J, vbs1, ybs1));
                PetscCall(VecZeroEntries(y4));
                PetscCall(MatMult(J, v4, y4));
                PetscCall(s4fJppPressurePart(ybs1, bsU, p1));
                PetscCall(s4fJppPressurePart(y4, bsU, p4));
                std::vector<double> ratio;
                {
                    const PetscScalar *a1, *ya;
                    PetscCall(VecGetArrayRead(p1, &a1));
                    PetscCall(VecGetArrayRead(yA, &ya));
                    for (PetscInt i = 0; i < nlocP; ++i)
                    {
                        if (bsU*i + bsU - 1 > nlocP + 2 && PetscAbsScalar(ya[i]) > 0) ratio.push_back(a1[i]/ya[i]);
                    }
                    PetscCall(VecRestoreArrayRead(yA, &ya));
                    PetscCall(VecRestoreArrayRead(p1, &a1));
                }
                double med = 0;
                if (!ratio.empty())
                {
                    std::nth_element(ratio.begin(), ratio.begin() + ratio.size()/2, ratio.end());
                    med = ratio[ratio.size()/2];
                }
                PetscCall
                (
                    PetscPrintf
                    (
                        comm, "S4F_SchurJppCheck: [MFFD MatMult] bs-4 vectors: rel2 %.3e relInf %.3e;"
                        " bs-1 vectors (phase-4 builds 3-4): median (J v)_p/(C_J v) on rows > nc+2 = %.6f,"
                        " rel2 overall %.3e\n",
                        (double)s4fRel(p4, yA, NORM_2), (double)s4fRel(p4, yA, NORM_INFINITY), med,
                        (double)s4fRel(p1, yA, NORM_2)
                    )
                );
                out.push_back(p4);
                out.push_back(p1);
                PetscCall(VecDestroy(&v4));
                PetscCall(VecDestroy(&y4));
            }

            PetscReal nA;
            PetscCall(VecNorm(yA, NORM_2, &nA));
            PetscCall
            (
                PetscPrintf
                (
                    comm, "S4F_SchurJppCheck: call %" PetscInt_FMT " vec %-20s |C_J v| %.6e  rel2/relInf:"
                    " op %.3e/%.3e  fd(h=%g) %.3e/%.3e  fd(h=%g) %.3e/%.3e\n",
                    call, tv[k].first.c_str(), (double)nA,
                    (double)s4fRel(yO, yA, NORM_2), (double)s4fRel(yO, yA, NORM_INFINITY),
                    (double)hf[0], (double)s4fRel(yF[0], yA, NORM_2), (double)s4fRel(yF[0], yA, NORM_INFINITY),
                    (double)hf[1], (double)s4fRel(yF[1], yA, NORM_2), (double)s4fRel(yF[1], yA, NORM_INFINITY)
                )
            );
            out.push_back(v);
            out.push_back(yA);
            out.push_back(yO);
            out.push_back(yF[0]);
            out.push_back(yF[1]);
        }

        // restore the model state to the base iterate U
        PetscCall(SNESComputeFunction(snes, U, F0));

        if (prefix && *prefix && std::strcmp(prefix, "1") != 0)
        {
            PetscCall(s4fJppViewVecs(out, std::string(prefix) + "_call" + std::to_string((long)call) + "_vecs.bin"));
        }
        for (Vec& v : out) PetscCall(VecDestroy(&v));
        PetscCall(VecDestroy(&F0));
        PetscCall(VecDestroy(&Uw));
        PetscCall(VecDestroy(&Fw));
        if (ybs1) PetscCall(VecDestroy(&ybs1));
        if (vbs1) PetscCall(VecDestroy(&vbs1));
        PetscFunctionReturn(PETSC_SUCCESS);
    }

    // PCApply check (S4F_SCHUR_JPP_PCCHECK=<prefix>, first linear solve only): set up the outer PC now and apply it
    // to fixed inputs (file S4F_SCHUR_JPP_PCCHECK_VECS with _NV vectors, or 4 seeded random vectors)
    PetscErrorCode s4fJppPCCheck(KSP ksp, const char* prefix)
    {
        PetscFunctionBeginUser;
        PC pc;
        Mat J, A;
        PetscCall(KSPGetPC(ksp, &pc));
        PetscCall(KSPGetOperators(ksp, &J, &A));
        PetscCall(KSPSetUp(ksp));
        std::vector<Vec> ins, outs;
        if (const char* vf = std::getenv("S4F_SCHUR_JPP_PCCHECK_VECS"))
        {
            const char* nvs = std::getenv("S4F_SCHUR_JPP_PCCHECK_NV");
            const PetscInt nv = nvs ? std::atoi(nvs) : 0;
            PetscViewer lv;
            PetscCall(PetscViewerBinaryOpen(PetscObjectComm((PetscObject)A), vf, FILE_MODE_READ, &lv));
            for (PetscInt k = 0; k < nv; ++k)
            {
                Vec t;
                PetscCall(MatCreateVecs(A, &t, NULL));
                PetscCall(VecLoad(t, lv));
                ins.push_back(t);
            }
            PetscCall(PetscViewerDestroy(&lv));
        }
        else
        {
            PetscRandom rnd;
            PetscCall(PetscRandomCreate(PetscObjectComm((PetscObject)A), &rnd));
            PetscCall(PetscRandomSetSeed(rnd, 12345));
            PetscCall(PetscRandomSeed(rnd));
            for (int k = 0; k < 4; ++k)
            {
                Vec t;
                PetscCall(MatCreateVecs(A, &t, NULL));
                PetscCall(VecSetRandom(t, rnd));
                ins.push_back(t);
            }
            PetscCall(PetscRandomDestroy(&rnd));
        }
        PetscLogDouble t0, t1;
        PetscCall(PetscTime(&t0));
        for (Vec t : ins)
        {
            Vec y;
            PetscCall(VecDuplicate(t, &y));
            PetscCall(PCApply(pc, t, y));
            outs.push_back(y);
        }
        PetscCall(PetscTime(&t1));
        PetscCall(s4fJppViewVecs(outs, std::string(prefix) + "_pcapply.bin"));
        PetscCall
        (
            PetscPrintf
            (
                PetscObjectComm((PetscObject)A), "S4F_SchurJppPCCheck: %d PCApply outputs written (%.4f s)\n",
                (int)outs.size(), (double)(t1 - t0)
            )
        );
        for (Vec& v : ins) PetscCall(VecDestroy(&v));
        for (Vec& v : outs) PetscCall(VecDestroy(&v));
        PetscFunctionReturn(PETSC_SUCCESS);
    }
}

// KSP pre-solve hook: runs inside KSPSolve before KSPSetUp, i.e. after SNES has set the MFFD base and while the
// solid model is in residual-evaluation state.
static PetscErrorCode s4fSchurJppPreSolve(KSP ksp, Vec, Vec, void* sctx)
{
    PetscFunctionBeginUser;
    const bool assemble = envOn("S4F_SCHUR_JPP_ASSEMBLE");
    const char* env = std::getenv("S4F_SCHUR_JPP_GAMMAW");
    if (!env && !assemble) PetscFunctionReturn(PETSC_SUCCESS);

    Mat J, A;
    PC pc;
    PetscBool isFS = PETSC_FALSE;
    PetscCall(KSPGetOperators(ksp, &J, &A));
    PetscCall(KSPGetPC(ksp, &pc));
    PetscCall(PetscObjectTypeCompare((PetscObject)pc, PCFIELDSPLIT, &isFS));
    if (!isFS) PetscFunctionReturn(PETSC_SUCCESS);

    SNES snes = (SNES)sctx;
    const PetscInt call = s4fJppCalls++;
    PetscInt bs = 4;
    if (const char* b = std::getenv("S4F_SCHUR_JPP_BS")) bs = std::atoi(b);

    // ---- phase 5: direct assembly (S4F_SCHUR_JPP_ASSEMBLE=1)
    if (assemble)
    {
        Foam::solidModels::nonLinGeomTotalLagTotalDispSolid* mdl = s4fJppModel(snes);
        PetscCheck
        (
            mdl, PETSC_COMM_SELF, PETSC_ERR_SUP,
            "S4F_SCHUR_JPP_ASSEMBLE: the solid model is not nonLinearGeometryTotalLagrangianTotalDisplacement"
        );
        const bool check = std::getenv("S4F_SCHUR_JPP_CHECK") != nullptr;
        const char* dump = std::getenv("S4F_SCHUR_JPP_DUMP");

        if (!s4fJppSp)
        {
            PetscLogDouble t0, t1;
            PetscCall(PetscTime(&t0));
            // gamma*w: S4F_SCHUR_JPP_GAMMAW (= gamma*w, the phase-4 convention) if set; otherwise
            // S4F_SCHUR_JPP_GAMMA (dimensionless, default 0.1 = the frozen CAND-J value) times
            // w = 3K/(4 mu_ref) from the solid model
            const PetscReal w = mdl->pressureMassWeight();
            PetscReal gamma = 0.1;
            if (const char* g = std::getenv("S4F_SCHUR_JPP_GAMMA")) gamma = std::atof(g);
            const PetscReal gammaW = env ? std::atof(env) : gamma*w;

            Vec mass = nullptr, m = nullptr;
            PetscCall
            (
                s4fJppAssemble
                (
                    *mdl, A, bs, gammaW, &s4fJppSp, (check || dump) ? &s4fJppCJ : nullptr, &s4fJppShift,
                    &mass, &m
                )
            );
            {
                const Foam::tmp<Foam::scalarField> in = mdl->pressureJacobianInputs();
                s4fJppInputs.assign(in().begin(), in().end());
            }
            PetscCall(PetscTime(&t1));

            // m from the Pmat against the compressibility diagonal of C_J (equal up to rounding for zeroGradient p)
            PetscReal dmRel;
            {
                Vec mm;
                PetscCall(VecDuplicate(mass, &mm));
                PetscCall(VecCopy(mass, mm));
                PetscCall(VecScale(mm, -1.0));
                dmRel = s4fRel(m, mm, NORM_INFINITY);
                PetscCall(VecDestroy(&mm));
            }
            if (dump)
            {
                PetscCall(s4fJppViewMat(s4fJppCJ, std::string(dump) + "_CJ.bin"));
                PetscCall(s4fJppViewMat(s4fJppSp, std::string(dump) + "_Sp.bin"));
                PetscCall(s4fJppViewVecs({mass, m}, std::string(dump) + "_mass_m.bin"));
            }
            if (const char* f = std::getenv("S4F_SCHUR_JPP_VIEW")) PetscCall(s4fJppViewMat(s4fJppSp, f));
            MatInfo info;
            PetscCall(MatGetInfo(s4fJppSp, MAT_GLOBAL_SUM, &info));
            PetscInt N;
            PetscCall(MatGetSize(s4fJppSp, &N, NULL));
            PetscCall
            (
                PetscPrintf
                (
                    PetscObjectComm((PetscObject)A),
                    "S4F_SchurJpp: assembled np %" PetscInt_FMT " nnz %.0f w %.8g gammaW %.8g"
                    " |m(Pmat) - s_eq*s_u*V/K|inf/|.|inf %.3e setup %.4f s\n",
                    N, info.nz_used, (double)w, (double)gammaW, (double)dmRel, (double)(t1 - t0)
                )
            );
            PetscCall(VecDestroy(&mass));
            PetscCall(VecDestroy(&m));
            if (!check && s4fJppCJ) PetscCall(MatDestroy(&s4fJppCJ));
        }
        else
        {
            // Reuse rule: C_J depends only on pressureJacobianInputs(); rebuild iff any of them changed
            const Foam::tmp<Foam::scalarField> in = mdl->pressureJacobianInputs();
            const Foam::scalarField& v = in();
            bool same = (std::size_t(v.size()) == s4fJppInputs.size());
            for (Foam::label i = 0; same && i < v.size(); ++i) same = (v[i] == s4fJppInputs[i]);
            PetscMPIInt sameLocal = same ? 1 : 0, sameAll = 1;
            PetscCallMPI
            (
                MPI_Allreduce(&sameLocal, &sameAll, 1, MPI_INT, MPI_MIN, PetscObjectComm((PetscObject)A))
            );
            if (!sameAll || envOn("S4F_SCHUR_JPP_FORCE_REBUILD"))
            {
                PetscLogDouble t0, t1;
                PetscCall(PetscTime(&t0));
                Mat CJ;
                Vec dm;
                mdl->assemblePressureJacobianBlock(&CJ, &dm);
                if (s4fJppCJ) PetscCall(MatCopy(CJ, s4fJppCJ, DIFFERENT_NONZERO_PATTERN));
                PetscCall(MatDiagonalSet(CJ, s4fJppShift, ADD_VALUES));
                PetscCall(MatCopy(CJ, s4fJppSp, DIFFERENT_NONZERO_PATTERN));
                PetscCall(MatDestroy(&CJ));
                PetscCall(VecDestroy(&dm));
                s4fJppInputs.assign(v.begin(), v.end());
                s4fJppRebuilds++;
                PetscCall(PetscTime(&t1));
                PetscCall
                (
                    PetscPrintf
                    (
                        PetscObjectComm((PetscObject)A),
                        "S4F_SchurJpp: C_J inputs changed at linear solve %" PetscInt_FMT
                        "; Sp rebuilt in place (%" PetscInt_FMT " rebuilds, %.4f s)\n",
                        call, s4fJppRebuilds, (double)(t1 - t0)
                    )
                );
            }
        }

        PetscCall(PCFieldSplitSetSchurPre(pc, PC_FIELDSPLIT_SCHUR_PRE_USER, s4fJppSp));

        if (check && s4fJppCJ && s4fJppCheckNow(call))
        {
            PetscCall(s4fJppCheck(snes, ksp, *mdl, s4fJppCJ, call));
        }
        if (const char* pcc = std::getenv("S4F_SCHUR_JPP_PCCHECK"))
        {
            if (call == 0) PetscCall(s4fJppPCCheck(ksp, pcc));
        }
        PetscFunctionReturn(PETSC_SUCCESS);
    }

    // ---- phase-4 paths: S4F_SCHUR_JPP_GAMMAW with _LOAD (file) or the residual probe
    if (!s4fJppSp && !s4fJppTried)
    {
        s4fJppTried = true;
        PetscMPIInt size;
        PetscCallMPI(MPI_Comm_size(PetscObjectComm((PetscObject)A), &size));
        PetscCheck(size == 1, PETSC_COMM_SELF, PETSC_ERR_SUP, "S4F_SCHUR_JPP: the LOAD/probe paths are serial only");

        PetscLogDouble t0, t1;
        PetscCall(PetscTime(&t0));
        const PetscReal gammaW = std::atof(env);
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
        const char* loadFile = std::getenv("S4F_SCHUR_JPP_LOAD");   // C_J (or Sp) from a PETSc binary file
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

            // One-sided differences with explicit residual evaluations, one per colour. Every work vector is a
            // duplicate of the SNES solution (block size bs): the solid model inserts the residual with the
            // OUTPUT vector's block size, and MatCreateVecs on the MFFD operator returns block-size-1 vectors,
            // which scrambled the phase-4 probe (reports/phase5/IMPL.md section 1.4).
            Vec U, Uw, F0, y;
            PetscCall(SNESGetSolution(snes, &U));
            PetscCall(VecDuplicate(U, &Uw));
            PetscCall(VecDuplicate(U, &F0));
            PetscCall(VecDuplicate(U, &y));
            PetscInt npass = 1;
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
                PetscCall(VecCopy(U, Uw));
                for (PetscInt k = 0; k < nc; ++k)
                {
                    PetscCall(VecSetValue(Uw, bs*cols[k] + bs - 1, h, ADD_VALUES));
                }
                PetscCall(VecAssemblyBegin(Uw));
                PetscCall(VecAssemblyEnd(Uw));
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
                PetscCheck
                (
                    PetscIsNormalReal(nrm), PETSC_COMM_SELF, PETSC_ERR_FP,
                    "S4F_SCHUR_JPP: probed C_J is not finite (%g)", (double)nrm
                );
            }
            // restore the model state to the base U
            PetscCall(SNESComputeFunction(snes, U, F0));
            PetscCall(VecDestroy(&F0));
            PetscCall(VecDestroy(&Uw));
            PetscCall(VecDestroy(&y));
        }
        // + gamma w diag(rowsum A_pp) ( = - gamma w diag(m) ) for the loaded and the probed matrix alike. Phase 4
        // skipped this for _LOAD; with gammaW = 0 (the file-backed CAND-J setting) nothing is added, as before.
        if (gammaW != 0.0)
        {
            Vec d;
            PetscCall(MatCreateVecs(App, &d, NULL));
            PetscCall(MatGetRowSum(App, d));
            PetscCall(VecScale(d, gammaW));
            PetscCall(MatDiagonalSet(Sp, d, ADD_VALUES));
            PetscCall(VecDestroy(&d));
        }
        PetscCall(ISColoringRestoreIS(isc, PETSC_USE_POINTER, &isCol));
        PetscCall(ISColoringDestroy(&isc));
        PetscCall(MatDestroy(&P3));
        PetscCall(MatDestroy(&App));
        PetscCall(ISDestroy(&isp));

        if (const char* f = std::getenv("S4F_SCHUR_JPP_VIEW")) PetscCall(s4fJppViewMat(Sp, f));
        PetscCall(PetscTime(&t1));
        MatInfo info;
        PetscCall(MatGetInfo(Sp, MAT_LOCAL, &info));
        PetscCall
        (
            PetscPrintf
            (
                PETSC_COMM_SELF,
                "S4F_SchurJpp: np %" PetscInt_FMT " colours %" PetscInt_FMT " (residual evals = npass x (colours + 1) + 1)"
                " nnz %.0f gammaW %g setup %.4f s\n",
                np, nColors, info.nz_used, (double)gammaW, (double)(t1 - t0)
            )
        );
        s4fJppSp = Sp;
    }

    if (s4fJppSp)
    {
        PetscCall(PCFieldSplitSetSchurPre(pc, PC_FIELDSPLIT_SCHUR_PRE_USER, s4fJppSp));
        if (const char* pcc = std::getenv("S4F_SCHUR_JPP_PCCHECK"))
        {
            if (call == 0) PetscCall(s4fJppPCCheck(ksp, pcc));
        }
    }
    PetscFunctionReturn(PETSC_SUCCESS);
}

extern "C" PetscErrorCode s4fSchurJppSetUp(SNES snes)
{
    PetscFunctionBeginUser;
    if (std::getenv("S4F_SCHUR_JPP_GAMMAW") || envOn("S4F_SCHUR_JPP_ASSEMBLE"))
    {
        KSP ksp;
        PetscCall(SNESGetKSP(snes, &ksp));
        PetscCall(KSPSetPreSolve(ksp, s4fSchurJppPreSolve, (void*)snes));
    }
    PetscFunctionReturn(PETSC_SUCCESS);
}
