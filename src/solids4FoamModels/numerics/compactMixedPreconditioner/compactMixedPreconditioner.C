/*---------------------------------------------------------------------------*\
License
    This file is part of solids4foam.

    solids4foam is free software: you can redistribute it and/or modify it
    under the terms of the GNU General Public License as published by the
    Free Software Foundation, either version 3 of the License, or (at your
    option) any later version.

    solids4foam is distributed in the hope that it will be useful, but
    WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
    General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with solids4foam.  If not, see <http://www.gnu.org/licenses/>.

\*---------------------------------------------------------------------------*/

#ifdef USE_PETSC

#include "compactMixedPreconditioner.H"
#include "error.H"
#include "Ostream.H"
#include "IOstreams.H"
#include "petscErrorHandling.H"
#include "compactCoefficientSolver.H"
#include <petsctime.h>

// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * //

Foam::compactMixedPreconditioner::compactMixedPreconditioner
(
    const label blockSize,
    const labelList& physicalFields,
    const labelList& coefficientFields,
    const word& variant
)
:
    blockSize_(blockSize),
    physicalFields_(physicalFields),
    coefficientFields_(coefficientFields),
    variant_(variant),
    isU_(nullptr),
    isC_(nullptr),
    Puu_(nullptr),
    Pcc_(nullptr),
    kspU_(nullptr),
    kspC_(nullptr),
    Ascalar_(nullptr),
    nComponents_(0),
    coeffScale_(1),
    scalarSolver_(nullptr),
    sr_(nullptr),
    sy_(nullptr),
    ru_(nullptr),
    rc_(nullptr),
    yu_(nullptr),
    yc_(nullptr),
    zc_(nullptr),
    tu_(nullptr),
    tc_(nullptr),
    wFull_(nullptr),
    jwFull_(nullptr),
    nSetUp_(0),
    nApply_(0),
    nOperatorProducts_(0),
    setUpTime_(0),
    applyTime_(0),
    uSolveTime_(0),
    cSolveTime_(0),
    productTime_(0)
{
    if (!validVariant(variant_))
    {
        FatalErrorInFunction
            << "Unknown compactPreconditioner variant " << variant_
            << ". Valid variants: diag, lower, upper, full"
            << abort(FatalError);
    }

    if
    (
        physicalFields_.size() + coefficientFields_.size() != blockSize_
     || coefficientFields_.empty()
    )
    {
        FatalErrorInFunction
            << "Inconsistent field split: " << physicalFields_.size()
            << " physical + " << coefficientFields_.size()
            << " coefficient fields for block size " << blockSize_
            << abort(FatalError);
    }
}


// * * * * * * * * * * * * * * * * Destructor  * * * * * * * * * * * * * * * //

Foam::compactMixedPreconditioner::~compactMixedPreconditioner()
{
    // Not finalising PETSc objects explicitly would leak them only at exit;
    // destroy what was created (all calls accept null handles)
    ISDestroy(&isU_);
    ISDestroy(&isC_);
    MatDestroy(&Puu_);
    MatDestroy(&Pcc_);
    KSPDestroy(&kspU_);
    KSPDestroy(&kspC_);
    VecDestroy(&ru_);
    VecDestroy(&rc_);
    VecDestroy(&yu_);
    VecDestroy(&yc_);
    VecDestroy(&zc_);
    VecDestroy(&tu_);
    VecDestroy(&tc_);
    VecDestroy(&wFull_);
    VecDestroy(&jwFull_);
    VecDestroy(&sr_);
    VecDestroy(&sy_);
}


// * * * * * * * * * * * * * Private Member Functions  * * * * * * * * * * * //

void Foam::compactMixedPreconditioner::makeIndexSets(Mat P)
{
    PetscInt rStart = 0, rEnd = 0;
    AssertPETSc(MatGetOwnershipRange(P, &rStart, &rEnd));
    const PetscInt nBlocks = (rEnd - rStart)/blockSize_;

    if (nBlocks*blockSize_ != rEnd - rStart)
    {
        FatalErrorInFunction
            << "Local size " << rEnd - rStart << " is not a multiple of the "
            << "block size " << blockSize_ << abort(FatalError);
    }

    auto build = [&](const labelList& fields, IS& is)
    {
        PetscInt* idx = nullptr;
        const PetscInt n = nBlocks*fields.size();
        AssertPETSc(PetscMalloc1(n, &idx));
        PetscInt k = 0;
        for (PetscInt b = 0; b < nBlocks; ++b)
        {
            forAll(fields, fI)
            {
                idx[k++] = rStart + b*blockSize_ + fields[fI];
            }
        }
        AssertPETSc
        (
            ISCreateGeneral(PETSC_COMM_WORLD, n, idx, PETSC_OWN_POINTER, &is)
        );
        AssertPETSc(ISSetBlockSize(is, fields.size()));
    };

    build(physicalFields_, isU_);
    build(coefficientFields_, isC_);
}


void Foam::compactMixedPreconditioner::applyOperator
(
    Mat A,
    Vec part,
    IS isIn,
    IS isOut,
    Vec result
)
{
    PetscLogDouble t0 = 0, t1 = 0;
    PetscTime(&t0);

    AssertPETSc(VecSet(wFull_, 0.0));
    Vec sub;
    AssertPETSc(VecGetSubVector(wFull_, isIn, &sub));
    AssertPETSc(VecCopy(part, sub));
    AssertPETSc(VecRestoreSubVector(wFull_, isIn, &sub));

    AssertPETSc(MatMult(A, wFull_, jwFull_));
    ++nOperatorProducts_;

    Vec out;
    AssertPETSc(VecGetSubVector(jwFull_, isOut, &out));
    AssertPETSc(VecCopy(out, result));
    AssertPETSc(VecRestoreSubVector(jwFull_, isOut, &out));

    PetscTime(&t1);
    productTime_ += t1 - t0;
}


// * * * * * * * * * * * * * * * Member Functions  * * * * * * * * * * * * * //

bool Foam::compactMixedPreconditioner::validVariant(const word& variant)
{
    return
    (
        variant == "diag" || variant == "lower"
     || variant == "upper" || variant == "full"
    );
}


void Foam::compactMixedPreconditioner::setScalarCoefficientMatrix
(
    Mat A,
    const label nComponents,
    const scalar scale,
    const compactCoefficientSolver* solver
)
{
    if (kspC_)
    {
        FatalErrorInFunction
            << "setScalarCoefficientMatrix after the first setUp"
            << abort(FatalError);
    }

    PetscInt rows = 0, bs = 0;
    AssertPETSc(MatGetLocalSize(A, &rows, nullptr));
    AssertPETSc(MatGetBlockSize(A, &bs));

    if
    (
        nComponents < 1
     || label(bs)*nComponents != coefficientFields_.size()
     || scale <= 0
    )
    {
        FatalErrorInFunction
            << "Scalar coefficient block of block size " << bs << " for "
            << nComponents << " components does not match the "
            << coefficientFields_.size() << " coefficient fields per cell"
            << " (scale " << scale << ")" << abort(FatalError);
    }

    Ascalar_ = A;
    nComponents_ = nComponents;
    coeffScale_ = scale;
    scalarSolver_ =
        (solver && solver->symmetricStorage()) ? solver : nullptr;
}


Foam::label Foam::compactMixedPreconditioner::setUp(PC pc)
{
    PetscLogDouble t0 = 0, t1 = 0;
    PetscTime(&t0);

    Mat A, P;
    AssertPETSc(PCGetOperators(pc, &A, &P));

    if (!isU_)
    {
        makeIndexSets(P);
    }

    const MatReuse reuse = Puu_ ? MAT_REUSE_MATRIX : MAT_INITIAL_MATRIX;
    AssertPETSc(MatCreateSubMatrix(P, isU_, isU_, reuse, &Puu_));
    if (!Ascalar_)
    {
        AssertPETSc(MatCreateSubMatrix(P, isC_, isC_, reuse, &Pcc_));
    }

    // The coefficient block: extracted from P, or the scalar block A
    Mat Mc = Ascalar_ ? Ascalar_ : Pcc_;

    if (!kspU_)
    {
        auto makeKsp = [](Mat M, KSP& ksp, const char* prefix)
        {
            AssertPETSc
            (
                KSPCreate(PetscObjectComm(PetscObject(M)), &ksp)
            );
            AssertPETSc(KSPSetOptionsPrefix(ksp, prefix));
            AssertPETSc(KSPSetOperators(ksp, M, M));
            AssertPETSc(KSPSetType(ksp, KSPPREONLY));
            PC innerPc;
            AssertPETSc(KSPGetPC(ksp, &innerPc));
            AssertPETSc(PCSetType(innerPc, PCLU));
            AssertPETSc(KSPSetFromOptions(ksp));
        };

        makeKsp(Puu_, kspU_, "compact_uu_");
        makeKsp(Mc, kspC_, "compact_cc_");
        if (Ascalar_ && scalarSolver_)
        {
            // A stored symmetric (SBAIJ): pbjacobi is not available for it;
            // the same cell-block Jacobi as a shell
            scalarSolver_->setBlockJacobiPC(kspC_);
        }

        AssertPETSc(MatCreateVecs(Puu_, &ru_, &yu_));
        AssertPETSc(VecDuplicate(ru_, &tu_));
        AssertPETSc(MatCreateVecs(P, &wFull_, &jwFull_));
        if (Ascalar_)
        {
            // Coefficient-space vectors with the layout of the c part of
            // the full vector; scalar vectors for the per-component solves
            Vec sub;
            AssertPETSc(VecGetSubVector(wFull_, isC_, &sub));
            AssertPETSc(VecDuplicate(sub, &rc_));
            AssertPETSc(VecRestoreSubVector(wFull_, isC_, &sub));
            AssertPETSc(MatCreateVecs(Ascalar_, &sr_, &sy_));

            PetscInt nc = 0, ns = 0;
            AssertPETSc(VecGetLocalSize(rc_, &nc));
            AssertPETSc(VecGetLocalSize(sr_, &ns));
            if (nc != ns*nComponents_)
            {
                FatalErrorInFunction
                    << "Coefficient unknowns " << nc << " != " << nComponents_
                    << " x " << ns << " of the scalar coefficient block"
                    << abort(FatalError);
            }
        }
        else
        {
            AssertPETSc(MatCreateVecs(Pcc_, &rc_, nullptr));
        }
        AssertPETSc(VecDuplicate(rc_, &yc_));
        AssertPETSc(VecDuplicate(rc_, &zc_));
        AssertPETSc(VecDuplicate(rc_, &tc_));
    }
    else
    {
        AssertPETSc(KSPSetOperators(kspU_, Puu_, Puu_));
        AssertPETSc(KSPSetOperators(kspC_, Mc, Mc));
    }

    AssertPETSc(KSPSetUp(kspU_));
    AssertPETSc(KSPSetUp(kspC_));

    ++nSetUp_;
    PetscTime(&t1);
    setUpTime_ += t1 - t0;

    if (nSetUp_ == 1)
    {
        PetscInt nu = 0, nc = 0;
        AssertPETSc(ISGetSize(isU_, &nu));
        AssertPETSc(ISGetSize(isC_, &nc));
        Info<< "compactMixedPreconditioner: variant " << variant_
            << ", physical unknowns " << nu << " (fields "
            << physicalFields_ << "), coefficient unknowns " << nc
            << " (fields " << coefficientFields_ << "), coefficient block "
            << (Ascalar_ ? "scalar (one solve per component)" : "assembled")
            << endl;
    }

    return 0;
}


Foam::label Foam::compactMixedPreconditioner::apply
(
    PC pc,
    const Vec x,
    Vec y
)
{
    PetscLogDouble t0 = 0, t1 = 0, s0 = 0, s1 = 0;
    PetscTime(&t0);

    if (!kspU_)
    {
        setUp(pc);
    }

    Mat A, P;
    AssertPETSc(PCGetOperators(pc, &A, &P));

    // Split the input
    {
        Vec sub;
        AssertPETSc(VecGetSubVector(x, isU_, &sub));
        AssertPETSc(VecCopy(sub, ru_));
        AssertPETSc(VecRestoreSubVector(x, isU_, &sub));
        AssertPETSc(VecGetSubVector(x, isC_, &sub));
        AssertPETSc(VecCopy(sub, rc_));
        AssertPETSc(VecRestoreSubVector(x, isC_, &sub));
    }

    auto solveU = [&](Vec rhs, Vec sol)
    {
        PetscTime(&s0);
        AssertPETSc(KSPSolve(kspU_, rhs, sol));
        PetscTime(&s1);
        uSolveTime_ += s1 - s0;
    };
    auto solveC = [&](Vec rhs, Vec sol)
    {
        PetscTime(&s0);
        if (!Ascalar_)
        {
            AssertPETSc(KSPSolve(kspC_, rhs, sol));
        }
        else
        {
            // H = scale*(A (x) I): per component, gather the strided
            // entries, solve with A, scatter back; then divide by scale
            PetscInt ns = 0;
            AssertPETSc(VecGetLocalSize(sr_, &ns));
            const label nc = nComponents_;
            for (label cmpt = 0; cmpt < nc; ++cmpt)
            {
                {
                    const PetscScalar* r = nullptr;
                    PetscScalar* s = nullptr;
                    AssertPETSc(VecGetArrayRead(rhs, &r));
                    AssertPETSc(VecGetArray(sr_, &s));
                    for (PetscInt i = 0; i < ns; ++i)
                    {
                        s[i] = r[i*nc + cmpt];
                    }
                    AssertPETSc(VecRestoreArray(sr_, &s));
                    AssertPETSc(VecRestoreArrayRead(rhs, &r));
                }

                AssertPETSc(KSPSolve(kspC_, sr_, sy_));

                {
                    const PetscScalar* s = nullptr;
                    PetscScalar* y = nullptr;
                    AssertPETSc(VecGetArrayRead(sy_, &s));
                    AssertPETSc(VecGetArray(sol, &y));
                    for (PetscInt i = 0; i < ns; ++i)
                    {
                        y[i*nc + cmpt] = s[i]/coeffScale_;
                    }
                    AssertPETSc(VecRestoreArray(sol, &y));
                    AssertPETSc(VecRestoreArrayRead(sy_, &s));
                }
            }
        }
        PetscTime(&s1);
        cSolveTime_ += s1 - s0;
    };

    if (variant_ == "diag")
    {
        solveU(ru_, yu_);
        solveC(rc_, yc_);
    }
    else if (variant_ == "upper")
    {
        // y_u = P_uu^-1 r_u; y_c = H^-1 (r_c - J_cu y_u)
        solveU(ru_, yu_);
        applyOperator(A, yu_, isU_, isC_, tc_);
        AssertPETSc(VecAYPX(tc_, -1.0, rc_));
        solveC(tc_, yc_);
    }
    else
    {
        // lower/full: z_c = H^-1 r_c; y_u = P_uu^-1 (r_u - J_uc z_c)
        solveC(rc_, zc_);
        applyOperator(A, zc_, isC_, isU_, tu_);
        AssertPETSc(VecAYPX(tu_, -1.0, ru_));
        solveU(tu_, yu_);

        if (variant_ == "lower")
        {
            AssertPETSc(VecCopy(zc_, yc_));
        }
        else
        {
            // full: y_c = z_c - H^-1 J_cu y_u
            applyOperator(A, yu_, isU_, isC_, tc_);
            solveC(tc_, yc_);
            AssertPETSc(VecAYPX(yc_, -1.0, zc_));
        }
    }

    // Assemble the output
    {
        Vec sub;
        AssertPETSc(VecGetSubVector(y, isU_, &sub));
        AssertPETSc(VecCopy(yu_, sub));
        AssertPETSc(VecRestoreSubVector(y, isU_, &sub));
        AssertPETSc(VecGetSubVector(y, isC_, &sub));
        AssertPETSc(VecCopy(yc_, sub));
        AssertPETSc(VecRestoreSubVector(y, isC_, &sub));
    }

    ++nApply_;
    PetscTime(&t1);
    applyTime_ += t1 - t0;

    return 0;
}


void Foam::compactMixedPreconditioner::report() const
{
    Info<< "compactMixedPreconditioner " << variant_ << ": setUps "
        << nSetUp_ << " (" << setUpTime_ << " s), applications " << nApply_
        << " (" << applyTime_ << " s; physical solves " << uSolveTime_
        << " s, coefficient solves " << cSolveTime_ << " s, operator "
        << "products " << nOperatorProducts_ << " in " << productTime_
        << " s)" << endl;
}


#endif // USE_PETSC

// ************************************************************************* //
