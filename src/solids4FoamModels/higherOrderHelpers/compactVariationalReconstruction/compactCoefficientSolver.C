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

#include "compactCoefficientSolver.H"
#include "emptyFvPatch.H"
#include "IFstream.H"
#include "OFstream.H"
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <chrono>
#include <cstdlib>
#include <cstdint>
#include "compactBlockKernels.H"
#ifdef USE_PETSC
// PETSc private layout of SeqBAIJ (and of its ILU factor), for the fused
// solve: needs -I$(PETSC_DIR) (Make/options)
#include "src/mat/impls/baij/seq/baij.h"
#endif
#include <vector>

#ifdef USE_PETSC
    #include <petscksp.h>
    #include "petscErrorHandling.H"
    #include "petscUtils.H"
#endif

// * * * * * * * * * * * * * * * Private types * * * * * * * * * * * * * * * //

struct Foam::compactCoefficientSolver::linearSystem
{
    typedef Eigen::SparseMatrix<double> matrixType;

    //- Matrix entries collected during assembly (duplicates are summed)
    std::vector<Eigen::Triplet<double>> triplets;

    //- The assembled matrix A
    matrixType A;

    //- Sparse LDL^T factorisation of A, approximate-minimum-degree ordering
    Eigen::SimplicialLDLT<matrixType, Eigen::Lower, Eigen::AMDOrdering<int>>
        ldlt;

    bool factorised = false;

    // Iterative method (compactCoefficientSolver { method iterative; }):
    // blocks of nCoeff x nCoeff scalars, row-major, and no global matrix

    //- Diagonal block of every cell
    std::vector<double> diag;

    //- Owner-neighbour block of every internal face (rows: owner
    //  coefficients, columns: neighbour coefficients); the
    //  neighbour-owner block is its transpose
    std::vector<double> off;

    //- Cholesky factor (lower triangle) of every diagonal block
    std::vector<double> diagChol;

    //- Face addressing
    labelList owner;
    labelList neighbour;

#ifdef USE_PETSC
    // PETSc method (compactCoefficientSolver { method petsc; })

    //- The matrix A (SeqBAIJ, block size nCoeff)
    Mat pA = nullptr;

    //- Conjugate gradients with point-block Jacobi (by default)
    KSP ksp = nullptr;

    //- Options database of the KSP (prefix compact_<name>_coeff_)
    PetscOptions options = nullptr;

    //- Work vectors: right-hand side, solution, residual, correction
    Vec b = nullptr;
    Vec x = nullptr;
    Vec r = nullptr;
    Vec dx = nullptr;

    //- Previous solution of each component (warmStart)
    std::vector<Vec> warm;

    //- Fused solve (fused): A and the ILU factor in padded block layout,
    //  block CSR indices, work vectors [cell][rhs][BP]
    std::vector<std::int64_t> ai, aj, fi, fj, fd;
    std::vector<double> aVal, fValD;
    std::vector<float> fValF;
    std::vector<double> X, B, R, Z, P, AP;

    //- Batched solve (batched): one column per component
    Mat Xb = nullptr, Bb = nullptr, Rb = nullptr, Zb = nullptr, Pb = nullptr,
        APb = nullptr;
    PetscInt nBatch = 0;

    ~linearSystem()
    {
        PetscBool finalised = PETSC_FALSE;
        PetscFinalized(&finalised);
        if (!finalised)
        {
            if (ksp) KSPDestroy(&ksp);
            if (pA) MatDestroy(&pA);
            if (b) VecDestroy(&b);
            if (x) VecDestroy(&x);
            if (r) VecDestroy(&r);
            if (dx) VecDestroy(&dx);
            for (Vec& w : warm)
            {
                if (w) VecDestroy(&w);
            }
            for (Mat* m : {&Xb, &Bb, &Rb, &Zb, &Pb, &APb})
            {
                if (*m) MatDestroy(m);
            }
            if (options) PetscOptionsDestroy(&options);
        }
    }
#endif
};


namespace
{
    // Wall-clock seconds since start
    double secondsSince(const std::chrono::steady_clock::time_point& start)
    {
        return std::chrono::duration<double>
        (
            std::chrono::steady_clock::now() - start
        ).count();
    }

    // method direct | iterative | petsc of the compactCoefficientSolver
    // controls
    Foam::word readMethod(const Foam::dictionary& controls)
    {
        const Foam::word method =
            controls.lookupOrDefault<Foam::word>("method", "direct");

        if (method != "direct" && method != "iterative" && method != "petsc")
        {
            FatalErrorInFunction
                << "compactCoefficientSolver method " << method
                << " unknown. Valid methods are direct, iterative and petsc"
                << Foam::abort(Foam::FatalError);
        }

#ifndef USE_PETSC
        if (method == "petsc")
        {
            FatalErrorInFunction
                << "compactCoefficientSolver method petsc: solids4foam was "
                << "built without PETSc" << Foam::abort(Foam::FatalError);
        }
#endif

        return method;
    }

    double vectorDot(const std::vector<double>& a, const std::vector<double>& b)
    {
        double s = 0;
        for (size_t i = 0; i < a.size(); ++i)
        {
            s += a[i]*b[i];
        }
        return s;
    }
}


// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * //

Foam::compactCoefficientSolver::compactCoefficientSolver
(
    const compactVariationalReconstruction& reconstruction,
    const boolList& prescribedPatches,
    const word& name,
    const dictionary& controls
)
:
    reconstruction_(reconstruction),
    nCoeff_(reconstruction.nCoefficients()),
    nCells_(reconstruction.mesh().nCells()),
    name_(name),
    systemPtr_(new linearSystem()),
    setupSeconds_(0),
    nSolves_(0),
    solveSeconds_(0),
    maxRelativeResidual_(0),
    controls_(controls),
    method_(readMethod(controls)),
    iterative_(method_ == "iterative"),
    petsc_(method_ == "petsc"),
    symmetricStorage_
    (
        petsc_
     && controls.lookupOrDefault<word>("storage", "full") == "symmetric"
    ),
    tolerance_(controls.lookupOrDefault<scalar>("tolerance", 1e-14)),
    maxIter_(controls.lookupOrDefault<label>("maxIter", 1000)),
    warmStart_(petsc_ && controls.lookupOrDefault<Switch>("warmStart", true)),
    batched_
    (
        petsc_ && !symmetricStorage_
     && controls.lookupOrDefault<Switch>("batched", true)
    ),
    fusedRequested_(controls.found("fused")),
    fused_
    (
        petsc_ && !symmetricStorage_
     && controls.lookupOrDefault<Switch>("fused", true)
    ),
    fusedSingle_
    (
        controls.lookupOrDefault<word>("factorPrecision", "double") == "single"
    ),
    relaxPerturbed_
    (
        petsc_ && controls.lookupOrDefault<Switch>("relaxPerturbed", true)
    ),
    relaxTheta_(controls.lookupOrDefault<scalar>("relaxTheta", 1)),
    relaxMax_(controls.lookupOrDefault<scalar>("relaxMax", 1e4)),
    fusedSpmmSeconds_(0),
    fusedPcSeconds_(0),
    fusedVectorSeconds_(0),
    currentComponent_(0),
    nIterations_(0),
    maxIterations_(0),
    nNotConverged_(0)
{
    const auto start = std::chrono::steady_clock::now();

    // The Hessian of the face-jump functional. This mirrors
    // compactVariationalState::insertCoefficientHessian (the preconditioning
    // matrix of the coupled formulation) term by term; the constructor of
    // the caller verifies it against the residual implementation
    const fvMesh& mesh = reconstruction.mesh();
    const CompactListList<point>& points =
        reconstruction.variationalQuadrature().faceQuadPoints();
    const CompactListList<scalar>& weights =
        reconstruction.variationalQuadrature().faceQuadWeights();
    const labelUList& owner = mesh.owner();
    const labelUList& neighbour = mesh.neighbour();
    const vectorField& centres = mesh.C();
    const vectorField& faceCentres = mesh.faceCentres();
    const vectorField& faceAreas = mesh.faceAreas();
    const label nRows = reconstruction.polynomialOrder() + 1;
    const label n = nCoeff_;

    std::vector<Eigen::Triplet<double>>& triplets = systemPtr_->triplets;

    if (petsc_)
    {
#ifdef USE_PETSC
        // Blocks go straight into a preallocated SeqBAIJ matrix: one block
        // per cell plus one per internal face of the cell
        PetscBool initialised = PETSC_FALSE;
        PetscInitialized(&initialised);
        if (!initialised)
        {
            AssertPETSc(PetscInitialize(NULL, NULL, NULL, NULL));
        }

        if (Pstream::parRun())
        {
            FatalErrorInFunction
                << "compactCoefficientSolver method petsc is serial only"
                << abort(FatalError);
        }

        const word storage =
            controls.lookupOrDefault<word>("storage", "full");
        if (storage != "full" && storage != "symmetric")
        {
            FatalErrorInFunction
                << "compactCoefficientSolver storage " << storage
                << ": use full or symmetric" << abort(FatalError);
        }

        std::vector<PetscInt> nnz(nCells_, 1);
        for (label faceI = 0; faceI < mesh.nInternalFaces(); ++faceI)
        {
            if (symmetricStorage_)
            {
                // upper triangle: the face block in the row of the lower
                // cell index
                ++nnz[min(owner[faceI], neighbour[faceI])];
            }
            else
            {
                ++nnz[owner[faceI]];
                ++nnz[neighbour[faceI]];
            }
        }

        if (symmetricStorage_)
        {
            AssertPETSc
            (
                MatCreateSeqSBAIJ
                (
                    PETSC_COMM_SELF, n, size(), size(), 0, nnz.data(),
                    &systemPtr_->pA
                )
            );
            AssertPETSc
            (
                MatSetOption
                (
                    systemPtr_->pA, MAT_IGNORE_LOWER_TRIANGULAR, PETSC_TRUE
                )
            );
            // the diagonal blocks also go here, for the block-Jacobi
            // preconditioner (Cholesky factors, in place, in setUpPetsc)
            systemPtr_->diagChol.assign(size_t(nCells_)*size_t(n*n), 0.0);
        }
        else
        {
            AssertPETSc
            (
                MatCreateSeqBAIJ
                (
                    PETSC_COMM_SELF, n, size(), size(), 0, nnz.data(),
                    &systemPtr_->pA
                )
            );
        }
        AssertPETSc
        (
            MatSetOption
            (
                systemPtr_->pA, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_TRUE
            )
        );
#endif
    }
    else if (iterative_)
    {
        // Block storage only: no triplets, no global matrix
        const size_t nn = size_t(n)*size_t(n);
        systemPtr_->diag.assign(size_t(nCells_)*nn, 0.0);
        systemPtr_->off.assign(size_t(mesh.nInternalFaces())*nn, 0.0);
        systemPtr_->owner = labelList(owner);
        systemPtr_->neighbour = labelList(neighbour);
    }
    else
    {
        triplets.reserve
        (
            size_t(nCells_ + 2*mesh.nInternalFaces())*size_t(n*n)
        );
    }

    // Iterative and PETSc methods: largest |A_NP - A_PN^T|, relative to the
    // largest entry (both store or insert A_PN^T as A_NP)
    scalar asymmetry = 0;
    scalar largest = 0;

    // Add one n x n block (row-major in block) at cell pair (rowCell, colCell)
    auto addBlock =
        [&triplets, n, this]
        (const label rowCell, const label colCell, const List<scalar>& block)
    {
        for (label i = 0; i < n; ++i)
        {
            for (label j = 0; j < n; ++j)
            {
                triplets.emplace_back
                (
                    index(rowCell, i),
                    index(colCell, j),
                    block[i*n + j]
                );
            }
        }
    };

    // Internal faces: value and weighted normal-derivative jumps. A face
    // couples its owner P and neighbour N through the blocks PP, PN, NP, NN
    List<scalar> APP(n*n), APN(n*n), ANP(n*n), ANN(n*n);

    for (label faceI = 0; faceI < mesh.nInternalFaces(); ++faceI)
    {
        const label cellP = owner[faceI];
        const label cellN = neighbour[faceI];
        const scalar d = mag(centres[cellN] - centres[cellP]);
        const vector nf = faceAreas[faceI]/mag(faceAreas[faceI]);
        APP = 0.0;
        APN = 0.0;
        ANP = 0.0;
        ANN = 0.0;

        forAll(points[faceI], qI)
        {
            const compactVariationalReconstruction::BasisRows rowsP =
                reconstruction.basisRows(cellP, points[faceI][qI], d, nf);
            const compactVariationalReconstruction::BasisRows rowsN =
                reconstruction.basisRows(cellN, points[faceI][qI], d, nf);
            const scalar scale =
                reconstruction.functionalFaceScale(weights[faceI][qI], d);

            for (label i = 0; i < n; ++i)
            {
                for (label j = 0; j < n; ++j)
                {
                    scalar pp = 0.0;
                    scalar pn = 0.0;
                    scalar np = 0.0;
                    scalar nn = 0.0;

                    for (label r = 0; r < nRows; ++r)
                    {
                        pp += rowsP.row[r][i]*rowsP.row[r][j];
                        pn += rowsP.row[r][i]*rowsN.row[r][j];
                        np += rowsN.row[r][i]*rowsP.row[r][j];
                        nn += rowsN.row[r][i]*rowsN.row[r][j];
                    }

                    APP[i*n + j] += scale*pp;
                    APN[i*n + j] -= scale*pn;
                    ANP[i*n + j] -= scale*np;
                    ANN[i*n + j] += scale*nn;
                }
            }
        }

        if (petsc_)
        {
            // A_NP = A_PN^T (checked below), so the matrix is exactly
            // symmetric, as conjugate gradients assume
            List<scalar> APNT(n*n);
            for (label i = 0; i < n; ++i)
            {
                for (label j = 0; j < n; ++j)
                {
                    APNT[j*n + i] = APN[i*n + j];
                    asymmetry =
                        max(asymmetry, mag(ANP[j*n + i] - APN[i*n + j]));
                    largest = max(largest, mag(APN[i*n + j]));
                }
            }
            addPetscBlock(cellP, cellP, APP.cdata());
            addPetscBlock(cellP, cellN, APN.cdata());
            addPetscBlock(cellN, cellP, APNT.cdata());
            addPetscBlock(cellN, cellN, ANN.cdata());
        }
        else if (iterative_)
        {
            addDiagonalBlock(cellP, APP);
            addDiagonalBlock(cellN, ANN);

            double* O = systemPtr_->off.data() + size_t(faceI)*size_t(n*n);
            for (label i = 0; i < n; ++i)
            {
                for (label j = 0; j < n; ++j)
                {
                    O[i*n + j] = APN[i*n + j];
                    asymmetry =
                        max(asymmetry, mag(ANP[j*n + i] - APN[i*n + j]));
                    largest = max(largest, mag(APN[i*n + j]));
                }
            }
        }
        else
        {
            addBlock(cellP, cellP, APP);
            addBlock(cellP, cellN, APN);
            addBlock(cellN, cellP, ANP);
            addBlock(cellN, cellN, ANN);
        }
    }

    if ((iterative_ || petsc_) && asymmetry > 1e-12*max(largest, VSMALL))
    {
        FatalErrorInFunction
            << "The " << name_ << " coefficient matrix is not symmetric "
            << "(largest |A_NP - A_PN^T| = " << asymmetry << ", largest "
            << "entry " << largest << "): the " << method_ << " method "
            << "needs symmetry" << abort(FatalError);
    }

    // Boundary faces of prescribed-value patches: jump between the cell
    // polynomial and the boundary value (value only)
    forAll(mesh.boundary(), patchI)
    {
        const fvPatch& patch = mesh.boundary()[patchI];

        if (isA<emptyFvPatch>(patch) || !prescribedPatches[patchI])
        {
            continue;
        }

        const labelUList& faceCells = patch.faceCells();

        forAll(faceCells, patchFaceI)
        {
            const label faceI = patch.start() + patchFaceI;
            const label cellP = faceCells[patchFaceI];
            const scalar d = mag(faceCentres[faceI] - centres[cellP]);
            APP = 0.0;

            forAll(points[faceI], qI)
            {
                const compactVariationalReconstruction::basisList phi =
                    reconstruction.basisValues(cellP, points[faceI][qI]);
                const scalar scale =
                    reconstruction.functionalFaceScale(weights[faceI][qI], d);

                for (label i = 0; i < n; ++i)
                {
                    for (label j = 0; j < n; ++j)
                    {
                        APP[i*n + j] += scale*phi[i]*phi[j];
                    }
                }
            }

            if (petsc_)
            {
                addPetscBlock(cellP, cellP, APP.cdata());
            }
            else if (iterative_)
            {
                addDiagonalBlock(cellP, APP);
            }
            else
            {
                addBlock(cellP, cellP, APP);
            }
        }
    }

    setupSeconds_ += secondsSince(start);
}


// * * * * * * * * * * * * * * * * Destructor  * * * * * * * * * * * * * * * //

Foam::compactCoefficientSolver::~compactCoefficientSolver()
{}


// * * * * * * * * * * * * * Private Member Functions  * * * * * * * * * * * //

Foam::scalar Foam::compactCoefficientSolver::solveComponent
(
    const List<scalarField>& r,
    List<scalarField>& c
) const
{
    const linearSystem& sys = *systemPtr_;

#ifdef USE_PETSC
    if (petsc_)
    {
        // b = -r, cell by cell (the block rows of the BAIJ matrix)
        PetscScalar* bv = nullptr;
        AssertPETSc(VecGetArray(sys.b, &bv));
        for (label coeffI = 0; coeffI < nCoeff_; ++coeffI)
        {
            const scalarField& rc = r[coeffI];
            for (label cellI = 0; cellI < nCells_; ++cellI)
            {
                bv[index(cellI, coeffI)] = -rc[cellI];
            }
        }
        AssertPETSc(VecRestoreArray(sys.b, &bv));

        const scalar relative = solvePetsc(nSolves_);

        const PetscScalar* xv = nullptr;
        AssertPETSc(VecGetArrayRead(sys.x, &xv));
        c.setSize(nCoeff_);
        for (label coeffI = 0; coeffI < nCoeff_; ++coeffI)
        {
            scalarField& cc = c[coeffI];
            cc.setSize(nCells_);
            for (label cellI = 0; cellI < nCells_; ++cellI)
            {
                cc[cellI] = xv[index(cellI, coeffI)];
            }
        }
        AssertPETSc(VecRestoreArrayRead(sys.x, &xv));

        return relative;
    }
#endif

    Eigen::VectorXd rhs(size());
    for (label coeffI = 0; coeffI < nCoeff_; ++coeffI)
    {
        const scalarField& rc = r[coeffI];
        for (label cellI = 0; cellI < nCells_; ++cellI)
        {
            rhs(index(cellI, coeffI)) = -rc[cellI];
        }
    }

    Eigen::VectorXd x;
    scalar relative = 0;

    if (iterative_)
    {
        // Conjugate gradients from zero. If the recursively updated
        // residual reached the tolerance but the true one did not, restart
        // from the true residual (at most twice)
        const label N = size();
        x = Eigen::VectorXd::Zero(N);
        Eigen::VectorXd dx(N), Ax(N);
        Eigen::VectorXd r = rhs;
        const double bNorm = rhs.norm();
        label iterations = 0;

        for (label round = 0; round < 3; ++round)
        {
            if (r.norm() <= tolerance_*bNorm || iterations >= maxIter_)
            {
                break;
            }

            iterations += conjugateGradient(r.data(), dx.data(), bNorm);
            x += dx;
            blockMultiply(x.data(), Ax.data());
            r = rhs - Ax;
        }

        // Relative residual of this solve, |A x - (-r)|/|r|
        const double residual = r.norm();
        relative = bNorm > 0 ? residual/bNorm : residual;
        nIterations_ += iterations;
        maxIterations_ = max(maxIterations_, iterations);
        if (relative > tolerance_)
        {
            ++nNotConverged_;
        }
    }
    else
    {
        x = sys.ldlt.solve(rhs);

        // Relative residual of this solve, |A x - (-r)|/|r|
        const double rNorm = rhs.norm();
        const double residual = (sys.A*x - rhs).norm();
        relative = rNorm > 0 ? residual/rNorm : residual;
    }

    c.setSize(nCoeff_);
    for (label coeffI = 0; coeffI < nCoeff_; ++coeffI)
    {
        scalarField& cc = c[coeffI];
        cc.setSize(nCells_);
        for (label cellI = 0; cellI < nCells_; ++cellI)
        {
            cc[cellI] = x(index(cellI, coeffI));
        }
    }

    return relative;
}


// * * * * * * * * * * * * * * * Member Functions  * * * * * * * * * * * * * //

void Foam::compactCoefficientSolver::addCellOuterProduct
(
    const label cellI,
    const compactVariationalReconstruction::basisList& phi,
    const scalar factor
)
{
    if (systemPtr_->factorised)
    {
        FatalErrorInFunction
            << "Cannot add terms after factorise()" << abort(FatalError);
    }

    const auto start = std::chrono::steady_clock::now();

    if (petsc_)
    {
        List<scalar> block(nCoeff_*nCoeff_);
        for (label i = 0; i < nCoeff_; ++i)
        {
            for (label j = 0; j < nCoeff_; ++j)
            {
                block[i*nCoeff_ + j] = factor*phi[i]*phi[j];
            }
        }
        addPetscBlock(cellI, cellI, block.cdata());
        setupSeconds_ += secondsSince(start);
        return;
    }

    for (label i = 0; i < nCoeff_; ++i)
    {
        for (label j = 0; j < nCoeff_; ++j)
        {
            if (iterative_)
            {
                systemPtr_->diag
                [
                    size_t(cellI)*size_t(nCoeff_*nCoeff_) + i*nCoeff_ + j
                ] += factor*phi[i]*phi[j];
            }
            else
            {
                systemPtr_->triplets.emplace_back
                (
                    index(cellI, i),
                    index(cellI, j),
                    factor*phi[i]*phi[j]
                );
            }
        }
    }

    setupSeconds_ += secondsSince(start);
}


#ifdef USE_PETSC
Mat Foam::compactCoefficientSolver::petscMatrix() const
{
    if (!petsc_ || !systemPtr_->pA || !systemPtr_->ksp)
    {
        FatalErrorInFunction
            << "petscMatrix() needs method petsc and factorise()"
            << abort(FatalError);
    }

    return systemPtr_->pA;
}


void Foam::compactCoefficientSolver::setBlockJacobiPC(KSP ksp) const
{
    if (!symmetricStorage_)
    {
        FatalErrorInFunction
            << "setBlockJacobiPC needs compactCoefficientSolver "
            << "{ method petsc; storage symmetric; }" << abort(FatalError);
    }

    PC pc;
    AssertPETSc(KSPGetPC(ksp, &pc));
    AssertPETSc(PCSetType(pc, PCSHELL));
    AssertPETSc
    (
        PCShellSetContext(pc, const_cast<compactCoefficientSolver*>(this))
    );
    AssertPETSc
    (
        PCShellSetName(pc, "cell-block Jacobi (Cholesky of diagonal blocks)")
    );
    AssertPETSc
    (
        PCShellSetApply
        (
            pc,
            [](PC p, Vec x, Vec y) -> PetscErrorCode
            {
                void* ctx = nullptr;
                PetscCall(PCShellGetContext(p, &ctx));
                const compactCoefficientSolver& s =
                    *static_cast<const compactCoefficientSolver*>(ctx);
                const PetscScalar* xa = nullptr;
                PetscScalar* ya = nullptr;
                PetscCall(VecGetArrayRead(x, &xa));
                PetscCall(VecGetArray(y, &ya));
                s.blockJacobi(xa, ya);
                PetscCall(VecRestoreArray(y, &ya));
                PetscCall(VecRestoreArrayRead(x, &xa));
                return PETSC_SUCCESS;
            }
        )
    );
}
#endif


void Foam::compactCoefficientSolver::factorise()
{
    linearSystem& sys = *systemPtr_;

    if (sys.factorised)
    {
        return;
    }

    const auto start = std::chrono::steady_clock::now();

    if (petsc_)
    {
        setUpPetsc();
        sys.factorised = true;
        setupSeconds_ += secondsSince(start);

        Info<< "    " << name_ << " coefficient matrix: " << size()
            << " unknowns (" << nCells_ << " cells x " << nCoeff_
            << "), " << matrixNonZeros() << " non-zeros, PETSc solve "
            << "(" << (symmetricStorage_ ? "SeqSBAIJ" : "SeqBAIJ")
            << " block size " << nCoeff_ << ", matrix + "
            << "preconditioner + work vectors " << storageBytes()/1048576.0
            << " MB; KSP options prefix compact_" << name_ << "_coeff_, "
            << "tolerance " << tolerance_ << " on the true unpreconditioned "
            << "residual, maxIter " << maxIter_ << "), assembly + setup "
            << setupSeconds_ << " s" << endl;

        return;
    }

    if (iterative_)
    {
        // Block-Jacobi preconditioner: Cholesky factor of every diagonal
        // block (each is SPD, being a diagonal block of an SPD matrix)
        const label n = nCoeff_;
        sys.diagChol = sys.diag;
        double minPivot = GREAT;
        double maxPivot = 0;

        for (label cellI = 0; cellI < nCells_; ++cellI)
        {
            double* L = sys.diagChol.data() + size_t(cellI)*size_t(n*n);

            for (label j = 0; j < n; ++j)
            {
                double d = L[j*n + j];
                for (label k = 0; k < j; ++k)
                {
                    d -= L[j*n + k]*L[j*n + k];
                }

                if (!(d > 0))
                {
                    FatalErrorInFunction
                        << "Diagonal block of cell " << cellI << " of the "
                        << name_ << " coefficient matrix is not positive "
                        << "definite" << abort(FatalError);
                }

                minPivot = min(minPivot, d);
                maxPivot = max(maxPivot, d);
                L[j*n + j] = std::sqrt(d);

                for (label i = j + 1; i < n; ++i)
                {
                    double v = L[i*n + j];
                    for (label k = 0; k < j; ++k)
                    {
                        v -= L[i*n + k]*L[j*n + k];
                    }
                    L[i*n + j] = v/L[j*n + j];
                }
            }

            // Zero the upper triangle (never read)
            for (label i = 0; i < n; ++i)
            {
                for (label j = i + 1; j < n; ++j)
                {
                    L[i*n + j] = 0;
                }
            }
        }

        sys.factorised = true;
        setupSeconds_ += secondsSince(start);

        Info<< "    " << name_ << " coefficient matrix: " << size()
            << " unknowns (" << nCells_ << " cells x " << nCoeff_
            << "), " << matrixNonZeros() << " non-zeros, iterative solve "
            << "(block storage " << storageBytes()/1048576.0 << " MB; "
            << "conjugate gradients with block-Jacobi preconditioner, "
            << "tolerance " << tolerance_ << ", maxIter " << maxIter_
            << "), diagonal-block pivot ratio " << maxPivot/minPivot
            << ", assembly + setup " << setupSeconds_ << " s" << endl;

        return;
    }

    sys.A.resize(size(), size());
    sys.A.setFromTriplets(sys.triplets.begin(), sys.triplets.end());
    sys.A.makeCompressed();
    std::vector<Eigen::Triplet<double>>().swap(sys.triplets);

    sys.ldlt.compute(sys.A);

    if (sys.ldlt.info() != Eigen::Success)
    {
        FatalErrorInFunction
            << "The " << name_ << " coefficient matrix of the compact "
            << "variational reconstruction could not be factorised. The "
            << "coefficients are not uniquely determined by the cell "
            << "averages (too few cells for the polynomial degree?)"
            << abort(FatalError);
    }

    const Eigen::VectorXd& D = sys.ldlt.vectorD();
    const double minPivot = D.minCoeff();
    const double maxPivot = D.maxCoeff();

    if (minPivot <= 0)
    {
        FatalErrorInFunction
            << "The " << name_ << " coefficient matrix is not positive "
            << "definite (smallest LDL^T pivot " << minPivot << ")"
            << abort(FatalError);
    }

    sys.factorised = true;
    setupSeconds_ += secondsSince(start);

    Info<< "    " << name_ << " coefficient matrix: " << size()
        << " unknowns (" << nCells_ << " cells x " << nCoeff_
        << "), " << matrixNonZeros() << " non-zeros, LDL^T factor "
        << factorNonZeros() << " non-zeros, pivot ratio "
        << maxPivot/minPivot << ", assembly + factorisation "
        << setupSeconds_ << " s" << endl;
}


void Foam::compactCoefficientSolver::apply
(
    const List<scalarField>& c,
    List<scalarField>& result
) const
{
    const linearSystem& sys = *systemPtr_;

#ifdef USE_PETSC
    if (petsc_)
    {
        if (!sys.factorised)
        {
            FatalErrorInFunction
                << "apply() before factorise() with method petsc"
                << abort(FatalError);
        }

        PetscScalar* v = nullptr;
        AssertPETSc(VecGetArray(sys.dx, &v));
        for (label coeffI = 0; coeffI < nCoeff_; ++coeffI)
        {
            for (label cellI = 0; cellI < nCells_; ++cellI)
            {
                v[index(cellI, coeffI)] = c[coeffI][cellI];
            }
        }
        AssertPETSc(VecRestoreArray(sys.dx, &v));
        AssertPETSc(MatMult(sys.pA, sys.dx, sys.r));

        const PetscScalar* y = nullptr;
        AssertPETSc(VecGetArrayRead(sys.r, &y));
        result.setSize(nCoeff_);
        for (label coeffI = 0; coeffI < nCoeff_; ++coeffI)
        {
            result[coeffI].setSize(nCells_);
            for (label cellI = 0; cellI < nCells_; ++cellI)
            {
                result[coeffI][cellI] = y[index(cellI, coeffI)];
            }
        }
        AssertPETSc(VecRestoreArrayRead(sys.r, &y));
        return;
    }
#endif

    Eigen::VectorXd x(size());
    for (label coeffI = 0; coeffI < nCoeff_; ++coeffI)
    {
        for (label cellI = 0; cellI < nCells_; ++cellI)
        {
            x(index(cellI, coeffI)) = c[coeffI][cellI];
        }
    }

    Eigen::VectorXd y(size());
    if (iterative_)
    {
        blockMultiply(x.data(), y.data());
    }
    else
    {
        y = sys.A*x;
    }

    result.setSize(nCoeff_);
    for (label coeffI = 0; coeffI < nCoeff_; ++coeffI)
    {
        result[coeffI].setSize(nCells_);
        for (label cellI = 0; cellI < nCells_; ++cellI)
        {
            result[coeffI][cellI] = y(index(cellI, coeffI));
        }
    }
}


void Foam::compactCoefficientSolver::solve
(
    const List<scalarField>& r,
    List<scalarField>& c
) const
{
    const auto start = std::chrono::steady_clock::now();

    currentComponent_ = 0;
    const scalar relative = solveComponent(r, c);
    maxRelativeResidual_ = max(maxRelativeResidual_, relative);

    ++nSolves_;
    solveSeconds_ += secondsSince(start);
}


void Foam::compactCoefficientSolver::solve
(
    const List<vectorField>& r,
    List<vectorField>& c,
    const labelList& components
) const
{
    const auto start = std::chrono::steady_clock::now();

    List<scalarField> rc(nCoeff_);
    List<scalarField> cc;

    c.setSize(nCoeff_);
    forAll(c, coeffI)
    {
        c[coeffI].setSize(nCells_);
        c[coeffI] = vector::zero;
    }

#ifdef USE_PETSC
    if (fused_ && components.size() > 1 && components.size() <= 3)
    {
        solveFused(r, c, components);
        solveSeconds_ += secondsSince(start);
        return;
    }
    if (batched_ && components.size() > 1)
    {
        solvePetscBatched(r, c, components);
        solveSeconds_ += secondsSince(start);
        return;
    }
#endif

    forAll(components, i)
    {
        const direction cmpt = components[i];

        forAll(rc, coeffI)
        {
            rc[coeffI] = r[coeffI].component(cmpt);
        }

        currentComponent_ = cmpt;
        const scalar relative = solveComponent(rc, cc);
        maxRelativeResidual_ = max(maxRelativeResidual_, relative);

        forAll(c, coeffI)
        {
            c[coeffI].replace(cmpt, cc[coeffI]);
        }

        ++nSolves_;
    }

    solveSeconds_ += secondsSince(start);

    // Optional dump of the coefficients, for comparing the methods
    static const char* dumpFile = std::getenv("S4F_COMPACT_COEFF_DUMP");
    if (dumpFile && name_ == "displacement")
    {
        std::vector<double> out;
        out.reserve(size_t(size())*components.size());
        for (label cellI = 0; cellI < nCells_; ++cellI)
        {
            for (label coeffI = 0; coeffI < nCoeff_; ++coeffI)
            {
                forAll(components, i)
                {
                    out.push_back(c[coeffI][cellI][components[i]]);
                }
            }
        }
        FILE* f = std::fopen(dumpFile, "wb");
        if (f)
        {
            std::fwrite(out.data(), sizeof(double), out.size(), f);
            std::fclose(f);
        }
    }
}


Foam::scalar Foam::compactCoefficientSolver::checkAgainst
(
    const List<scalarField>& c,
    const List<scalarField>& Rc,
    const List<scalarField>& R0
) const
{
    List<scalarField> Ac;
    apply(c, Ac);

    scalar diff2 = 0;
    scalar ref2 = 0;
    forAll(Ac, coeffI)
    {
        const scalarField dR(Rc[coeffI] - R0[coeffI]);
        diff2 += sumSqr(Ac[coeffI] - dR);
        ref2 += sumSqr(dR);
    }

    return sqrt(diff2/max(ref2, VSMALL));
}


Foam::label Foam::compactCoefficientSolver::matrixNonZeros() const
{
#ifdef USE_PETSC
    if (petsc_)
    {
        MatInfo info;
        AssertPETSc(MatGetInfo(systemPtr_->pA, MAT_LOCAL, &info));
        return label(info.nz_used);
    }
#endif

    if (iterative_)
    {
        return
            label
            (
                (nCells_ + 2*systemPtr_->owner.size())*nCoeff_*nCoeff_
            );
    }

    return systemPtr_->A.nonZeros();
}


Foam::label Foam::compactCoefficientSolver::factorNonZeros() const
{
    if (iterative_ || petsc_)
    {
        return 0;
    }

    return
        systemPtr_->factorised
      ? label(systemPtr_->ldlt.matrixL().nestedExpression().nonZeros())
      : 0;
}


double Foam::compactCoefficientSolver::storageBytes() const
{
    const linearSystem& sys = *systemPtr_;

#ifdef USE_PETSC
    if (petsc_)
    {
        // SeqBAIJ: values and one column index per block, row pointers;
        // pbjacobi: the inverse of every diagonal block (kept by the
        // matrix); four work vectors
        MatInfo info;
        AssertPETSc(MatGetInfo(sys.pA, MAT_LOCAL, &info));
        const double nn = double(nCoeff_)*nCoeff_;
        return
            sizeof(PetscScalar)*info.nz_allocated
          + sizeof(PetscInt)*(info.nz_allocated/nn + 2.0*(nCells_ + 1))
          + (sys.factorised ? sizeof(PetscScalar)*nn*nCells_ : 0.0)
          + 4.0*sizeof(PetscScalar)*size();
    }
#endif

    if (iterative_)
    {
        return
            8.0*(sys.diag.size() + sys.off.size() + sys.diagChol.size())
          + 2.0*sizeof(label)*sys.owner.size();
    }

    // Compressed column storage of A and of the factor (value and row
    // index per non-zero, column pointers), plus the pivots D
    const double nA = sys.A.nonZeros();
    const double nL = factorNonZeros();
    return 12.0*(nA + nL) + 8.0*(size() + 1) + 8.0*size();
}


void Foam::compactCoefficientSolver::addDiagonalBlock
(
    const label cellI,
    const List<scalar>& block
)
{
    const label nn = nCoeff_*nCoeff_;
    double* Dc = systemPtr_->diag.data() + size_t(cellI)*size_t(nn);
    for (label k = 0; k < nn; ++k)
    {
        Dc[k] += block[k];
    }
}


void Foam::compactCoefficientSolver::blockMultiply
(
    const double* x,
    double* y
) const
{
    const linearSystem& sys = *systemPtr_;
    const label n = nCoeff_;
    const size_t nn = size_t(n)*size_t(n);

    for (label cellI = 0; cellI < nCells_; ++cellI)
    {
        const double* Dc = sys.diag.data() + size_t(cellI)*nn;
        const double* xc = x + size_t(cellI)*n;
        double* yc = y + size_t(cellI)*n;

        for (label i = 0; i < n; ++i)
        {
            double s = 0;
            for (label j = 0; j < n; ++j)
            {
                s += Dc[i*n + j]*xc[j];
            }
            yc[i] = s;
        }
    }

    forAll(sys.owner, faceI)
    {
        const double* O = sys.off.data() + size_t(faceI)*nn;
        const double* xP = x + size_t(sys.owner[faceI])*n;
        const double* xN = x + size_t(sys.neighbour[faceI])*n;
        double* yP = y + size_t(sys.owner[faceI])*n;
        double* yN = y + size_t(sys.neighbour[faceI])*n;

        for (label i = 0; i < n; ++i)
        {
            double s = 0;
            const double xPi = xP[i];
            for (label j = 0; j < n; ++j)
            {
                s += O[i*n + j]*xN[j];
                yN[j] += O[i*n + j]*xPi;
            }
            yP[i] += s;
        }
    }
}


void Foam::compactCoefficientSolver::blockJacobi
(
    const double* x,
    double* y
) const
{
    const linearSystem& sys = *systemPtr_;
    const label n = nCoeff_;
    const size_t nn = size_t(n)*size_t(n);

    for (label cellI = 0; cellI < nCells_; ++cellI)
    {
        const double* L = sys.diagChol.data() + size_t(cellI)*nn;
        const double* xc = x + size_t(cellI)*n;
        double* yc = y + size_t(cellI)*n;

        // L z = x
        for (label i = 0; i < n; ++i)
        {
            double s = xc[i];
            for (label k = 0; k < i; ++k)
            {
                s -= L[i*n + k]*yc[k];
            }
            yc[i] = s/L[i*n + i];
        }

        // L^T y = z
        for (label i = n - 1; i >= 0; --i)
        {
            double s = yc[i];
            for (label k = i + 1; k < n; ++k)
            {
                s -= L[k*n + i]*yc[k];
            }
            yc[i] = s/L[i*n + i];
        }
    }
}


Foam::label Foam::compactCoefficientSolver::conjugateGradient
(
    const double* b,
    double* x,
    const double bRef
) const
{
    const size_t N = size();
    std::vector<double> r(b, b + N), z(N), p(N), q(N);
    std::fill(x, x + N, 0.0);

    if (std::sqrt(vectorDot(r, r)) <= tolerance_*bRef)
    {
        return 0;
    }

    blockJacobi(r.data(), z.data());
    p = z;
    double rz = vectorDot(r, z);
    label iter = 0;

    while (iter < maxIter_)
    {
        blockMultiply(p.data(), q.data());
        const double alpha = rz/vectorDot(p, q);

        for (size_t i = 0; i < N; ++i)
        {
            x[i] += alpha*p[i];
            r[i] -= alpha*q[i];
        }
        ++iter;

        if (std::sqrt(vectorDot(r, r)) <= tolerance_*bRef)
        {
            break;
        }

        blockJacobi(r.data(), z.data());
        const double rzNew = vectorDot(r, z);
        const double beta = rzNew/rz;
        rz = rzNew;

        for (size_t i = 0; i < N; ++i)
        {
            p[i] = z[i] + beta*p[i];
        }
    }

    return iter;
}


void Foam::compactCoefficientSolver::addPetscBlock
(
    const label rowCell,
    const label colCell,
    const double* block
)
{
#ifdef USE_PETSC
    if (symmetricStorage_)
    {
        if (rowCell > colCell)
        {
            // lower triangle: not stored (its transpose is)
            return;
        }
        if (rowCell == colCell)
        {
            const size_t nn = size_t(nCoeff_)*size_t(nCoeff_);
            double* D = systemPtr_->diagChol.data() + size_t(rowCell)*nn;
            for (size_t k = 0; k < nn; ++k)
            {
                D[k] += block[k];
            }
        }
    }

    const PetscInt row = rowCell;
    const PetscInt col = colCell;
    AssertPETSc
    (
        MatSetValuesBlocked(systemPtr_->pA, 1, &row, 1, &col, block, ADD_VALUES)
    );
#endif
}


void Foam::compactCoefficientSolver::setUpPetsc()
{
#ifdef USE_PETSC
    linearSystem& sys = *systemPtr_;

    AssertPETSc(MatAssemblyBegin(sys.pA, MAT_FINAL_ASSEMBLY));
    AssertPETSc(MatAssemblyEnd(sys.pA, MAT_FINAL_ASSEMBLY));
    AssertPETSc(MatSetOption(sys.pA, MAT_SYMMETRIC, PETSC_TRUE));
    AssertPETSc(MatSetOption(sys.pA, MAT_SYMMETRY_ETERNAL, PETSC_TRUE));

    // Optional dump of the coefficient matrix (PETSc binary), for offline
    // preconditioner studies: COMPACT_COEFF_DUMP=<file>
    if (const char* dump = std::getenv("COMPACT_COEFF_DUMP"))
    {
        PetscViewer viewer;
        AssertPETSc
        (
            PetscViewerBinaryOpen(PETSC_COMM_SELF, dump, FILE_MODE_WRITE, &viewer)
        );
        AssertPETSc(MatView(sys.pA, viewer));
        AssertPETSc(PetscViewerDestroy(&viewer));
        Info<< "    " << name_ << " coefficient matrix written to " << dump
            << endl;
    }

    // Options of this KSP: its own database, filled from the options of
    // the outer solve (fvSolution solvers/D options when solver petsc, else
    // the optionsFile) and from compactCoefficientSolver/petscOptions. Only
    // keys with the prefix compact_<name>_coeff_ are read by this KSP
    const word prefix = "compact_" + name_ + "_coeff_";
    AssertPETSc(PetscOptionsCreate(&sys.options));

    const fvMesh& mesh = reconstruction_.mesh();
    bool outerFromDict = false;
#ifdef OPENFOAM_COM
    if (mesh.solversDict().found("D"))
    {
        const dictionary& d = mesh.solverDict("D");
        if (d.lookupOrDefault<word>("solver", "none") == "petsc")
        {
            AssertPETSc(PetscOptionsPush(sys.options));
            PetscUtils::setFlags("", d.subOrEmptyDict("options"));
            AssertPETSc(PetscOptionsPop());
            outerFromDict = true;
        }
    }
#endif
    if (!outerFromDict)
    {
        fileName optionsFile =
            controls_.lookupOrDefault<fileName>("optionsFile", "petscOptions");
        optionsFile.expand();
        if (IFstream(optionsFile).good())
        {
            AssertPETSc
            (
                PetscOptionsInsertFile
                (
                    PETSC_COMM_SELF, sys.options, optionsFile.c_str(),
                    PETSC_FALSE
                )
            );
        }
    }
    if (controls_.found("petscOptions"))
    {
        AssertPETSc(PetscOptionsPush(sys.options));
        PetscUtils::setFlags(prefix, controls_.subDict("petscOptions"));
        AssertPETSc(PetscOptionsPop());
    }

    AssertPETSc(KSPCreate(PETSC_COMM_SELF, &sys.ksp));
    AssertPETSc(PetscObjectSetOptions((PetscObject)sys.ksp, sys.options));
    AssertPETSc(KSPSetOptionsPrefix(sys.ksp, prefix.c_str()));
    AssertPETSc(KSPSetOperators(sys.ksp, sys.pA, sys.pA));
    AssertPETSc(KSPSetType(sys.ksp, KSPCG));
    PC pc;
    AssertPETSc(KSPGetPC(sys.ksp, &pc));
    AssertPETSc(PetscObjectSetOptions((PetscObject)pc, sys.options));
    // Default PC (the options may change it): block ILU(1) on full
    // storage, point-block Jacobi on symmetric storage
    if (symmetricStorage_)
    {
        AssertPETSc(PCSetType(pc, PCPBJACOBI));
    }
    else
    {
        AssertPETSc(PCSetType(pc, PCILU));
        AssertPETSc(PCFactorSetLevels(pc, 1));
    }
    AssertPETSc(KSPSetNormType(sys.ksp, KSP_NORM_UNPRECONDITIONED));
    AssertPETSc(KSPSetInitialGuessNonzero(sys.ksp, PETSC_FALSE));
    AssertPETSc(KSPSetFromOptions(sys.ksp));

    // With symmetric storage the default point-block Jacobi is replaced by
    // the shell below (pbjacobi does not support SBAIJ); a PC chosen in the
    // options (e.g. -compact_<name>_coeff_pc_type cholesky) is kept
    PCType optionsPcType;
    AssertPETSc(PCGetType(pc, &optionsPcType));
    const bool shellBlockJacobi =
        symmetricStorage_
     && std::string(optionsPcType) == std::string(PCPBJACOBI);

    if (shellBlockJacobi)
    {
        // Cholesky factor of every diagonal block, in place (each is SPD,
        // being a diagonal block of an SPD matrix), then the shell PC
        const label n = nCoeff_;
        for (label cellI = 0; cellI < nCells_; ++cellI)
        {
            double* L = sys.diagChol.data() + size_t(cellI)*size_t(n*n);
            for (label j = 0; j < n; ++j)
            {
                double d = L[j*n + j];
                for (label k = 0; k < j; ++k)
                {
                    d -= L[j*n + k]*L[j*n + k];
                }
                if (!(d > 0))
                {
                    FatalErrorInFunction
                        << "Diagonal block of cell " << cellI << " of the "
                        << name_ << " coefficient matrix is not positive "
                        << "definite" << abort(FatalError);
                }
                L[j*n + j] = std::sqrt(d);
                for (label i = j + 1; i < n; ++i)
                {
                    double v = L[i*n + j];
                    for (label k = 0; k < j; ++k)
                    {
                        v -= L[i*n + k]*L[j*n + k];
                    }
                    L[i*n + j] = v/L[j*n + j];
                }
            }
            for (label i = 0; i < n; ++i)
            {
                for (label j = i + 1; j < n; ++j)
                {
                    L[i*n + j] = 0;
                }
            }
        }
        setBlockJacobiPC(sys.ksp);
    }

    // tolerance and maxIter are those of compactCoefficientSolver (set per
    // solve, solvePetsc); the residual norm must be the unpreconditioned one
    KSPNormType normType;
    AssertPETSc(KSPGetNormType(sys.ksp, &normType));
    if (normType != KSP_NORM_UNPRECONDITIONED)
    {
        FatalErrorInFunction
            << "compactCoefficientSolver method petsc: the KSP options give "
            << "a residual norm other than unpreconditioned ("
            << KSPNormTypes[normType] << "); the tolerance is defined on the "
            << "unpreconditioned residual" << abort(FatalError);
    }

    AssertPETSc(MatCreateVecs(sys.pA, &sys.x, &sys.b));
    AssertPETSc(VecDuplicate(sys.b, &sys.r));
    AssertPETSc(VecDuplicate(sys.b, &sys.dx));

    // Preconditioner set-up once (ILU(k) factorises, pbjacobi inverts the
    // diagonal blocks)
    AssertPETSc(KSPSetUp(sys.ksp));

    // The fused solve needs the ILU factor in the natural ordering and
    // kernels for the block size. Requested in the dictionary: an error if
    // not possible; by default: the batched solve instead. The copy of the
    // factor is made at the first fused solve (setUpFused)
    if (fused_)
    {
        std::string why;
        PCType fusedPcType;
        AssertPETSc(PCGetType(pc, &fusedPcType));
        if (std::string(fusedPcType) != std::string(PCILU))
        {
            why =
                "needs the ILU preconditioner (compact_" + name_
              + "_coeff_pc_type ilu); the options give " + fusedPcType;
        }
        else if
        (
            !compactBlockKernels::hasKernels(nCoeff_)
        )
        {
            why =
                "has no kernels for block size " + std::to_string(nCoeff_)
              + " (3-D orders 1 to 4 only)";
        }
        else
        {
            Mat F;
            AssertPETSc(PCFactorGetMatrix(pc, &F));
            const Mat_SeqBAIJ* fa = static_cast<const Mat_SeqBAIJ*>(F->data);
            PetscBool rowId = PETSC_FALSE, colId = PETSC_FALSE;
            AssertPETSc(ISIdentity(fa->row, &rowId));
            AssertPETSc(ISIdentity(fa->col, &colId));
            if (!rowId || !colId || F->rmap->bs != nCoeff_)
            {
                why =
                    "needs the natural ordering (compact_" + name_
                  + "_coeff_pc_factor_mat_ordering_type natural)";
            }
        }
        if (!why.empty())
        {
            if (fusedRequested_)
            {
                FatalErrorInFunction
                    << "compactCoefficientSolver fused yes: the fused solve "
                    << why.c_str() << abort(FatalError);
            }
            Info<< "    " << name_ << " coefficient solve: no fused kernels "
                << "(the fused solve " << why.c_str() << ")" << endl;
            fused_ = false;
        }
    }

    KSPType kspType;
    PCType pcType;
    AssertPETSc(KSPGetType(sys.ksp, &kspType));
    AssertPETSc(PCGetType(pc, &pcType));
    Info<< "    " << name_ << " coefficient solve: PETSc KSP " << kspType
        << ", PC " << pcType << ", norm " << KSPNormTypes[normType]
        << ", prefix " << prefix
        << (warmStart_ ? ", warm start (previous solution)" : ", from zero")
        << (batched_ ? ", components batched (one matrix-matrix product per iteration)" : "")
        << (fused_ ? (fusedSingle_ ? ", fused kernels (factor in single precision)" : ", fused kernels") : "")
        << (
               relaxPerturbed()
             ? ", tolerance relaxed inside the outer Krylov solve (relaxTheta "
             + std::to_string(relaxTheta_) + ")"
             : std::string()
           ).c_str()
        << endl;
#endif
}


bool Foam::compactCoefficientSolver::outerKrylovActive = false;
double Foam::compactCoefficientSolver::outerKrylovRelative = 1.0;

#ifdef USE_PETSC
namespace
{
    double outerKrylovInitial = 0;

    PetscErrorCode outerPreSolve(KSP, Vec, Vec, void*)
    {
        Foam::compactCoefficientSolver::outerKrylovActive = true;
        Foam::compactCoefficientSolver::outerKrylovRelative = 1.0;
        outerKrylovInitial = 0;
        return PETSC_SUCCESS;
    }

    PetscErrorCode outerPostSolve(KSP, Vec, Vec, void*)
    {
        Foam::compactCoefficientSolver::outerKrylovActive = false;
        Foam::compactCoefficientSolver::outerKrylovRelative = 1.0;
        return PETSC_SUCCESS;
    }

    PetscErrorCode outerMonitor(KSP, PetscInt it, PetscReal rnorm, void*)
    {
        if (it == 0 || outerKrylovInitial <= 0)
        {
            outerKrylovInitial = rnorm;
        }
        Foam::compactCoefficientSolver::outerKrylovRelative =
            outerKrylovInitial > 0 ? rnorm/outerKrylovInitial : 1.0;
        return PETSC_SUCCESS;
    }
}
#endif


void Foam::compactCoefficientSolver::installOuterKrylovHooks(void* outerKsp)
{
#ifdef USE_PETSC
    static KSP installed = nullptr;
    KSP ksp = static_cast<KSP>(outerKsp);
    if (ksp && ksp != installed)
    {
        AssertPETSc(KSPSetPreSolve(ksp, outerPreSolve, nullptr));
        AssertPETSc(KSPSetPostSolve(ksp, outerPostSolve, nullptr));
        AssertPETSc(KSPMonitorSet(ksp, outerMonitor, nullptr, nullptr));
        installed = ksp;
        Info<< "    compact coefficient solve: relaxed tolerance inside "
            << "the outer Krylov solve (hooks on the outer KSP)" << endl;
    }
#endif
}


void Foam::compactCoefficientSolver::setUpFused() const
{
#ifdef USE_PETSC
    // Copy A and the ILU(k) factor computed by the PC into the padded block
    // layout of compactBlockKernels, then release the PC's factor (it is
    // rebuilt by PETSc only if a single-component solve ever needs it)
    linearSystem& sys = *systemPtr_;
    const int bs = nCoeff_;
    const int bp = compactBlockKernels::padded(bs);
    const std::size_t bb = std::size_t(bp)*bs;

    PC pc;
    AssertPETSc(KSPGetPC(sys.ksp, &pc));
    Mat F;
    AssertPETSc(PCFactorGetMatrix(pc, &F));
    const Mat_SeqBAIJ* fa = static_cast<const Mat_SeqBAIJ*>(F->data);

    auto copyBlocks = [&](const MatScalar* src, std::size_t nBlocks, auto& dst)
    {
        dst.assign(nBlocks*bb, 0);
        for (std::size_t k = 0; k < nBlocks; ++k)
        {
            for (int q = 0; q < bs; ++q)
            {
                for (int r = 0; r < bs; ++r)
                {
                    dst[k*bb + q*bp + r] = src[(k*bs + q)*bs + r];
                }
            }
        }
    };

    const PetscInt n = fa->mbs;
    const std::size_t nF = std::size_t(fa->diag[0]) + 1;
    sys.fi.assign(fa->i, fa->i + n + 1);
    sys.fj.assign(fa->j, fa->j + nF);
    sys.fd.assign(fa->diag, fa->diag + n + 1);
    if (fusedSingle_)
    {
        copyBlocks(fa->a, nF, sys.fValF);
    }
    else
    {
        copyBlocks(fa->a, nF, sys.fValD);
    }

    const Mat_SeqBAIJ* aa = static_cast<const Mat_SeqBAIJ*>(sys.pA->data);
    const std::size_t nA = std::size_t(aa->i[n]);
    sys.ai.assign(aa->i, aa->i + n + 1);
    sys.aj.assign(aa->j, aa->j + nA);
    copyBlocks(aa->a, nA, sys.aVal);

    const std::size_t nv = std::size_t(n)*3*bp;
    for (auto* v : {&sys.X, &sys.B, &sys.R, &sys.Z, &sys.P, &sys.AP})
    {
        v->assign(nv, 0.0);
    }

    AssertPETSc(PCReset(pc));

    Info<< "    " << name_ << " coefficient solve, fused kernels: blocks "
        << bs << " (padded " << bp << "), A " << nA << " blocks, ILU factor "
        << nF << " blocks (" << scalar(nF)/nA << " x A) in "
        << (fusedSingle_ ? "single" : "double") << " precision, "
        << (nA*bb*8.0 + nF*bb*(fusedSingle_ ? 4.0 : 8.0) + 6.0*nv*8)/1048576.0
        << " MB" << endl;
#endif
}


namespace
{

// Dispatch of the fused kernels on the block size
template<class T>
void fusedMultiply
(
    int bs, std::int64_t n, const std::int64_t* ai, const std::int64_t* aj,
    const T* a, const double* x, double* y
)
{
    using namespace Foam::compactBlockKernels;
    switch (bs)
    {
        case 3: multiply<3, T>(n, ai, aj, a, x, y); break;
        case 9: multiply<9, T>(n, ai, aj, a, x, y); break;
        case 19: multiply<19, T>(n, ai, aj, a, x, y); break;
        case 34: multiply<34, T>(n, ai, aj, a, x, y); break;
        default:
            FatalErrorInFunction
                << "fused kernels: no instance for block size " << bs
                << Foam::abort(Foam::FatalError);
    }
}

template<class T>
void fusedLuSolve
(
    int bs, std::int64_t n, const std::int64_t* fi, const std::int64_t* fj,
    const std::int64_t* fd, const T* f, double* x
)
{
    using namespace Foam::compactBlockKernels;
    switch (bs)
    {
        case 3: luSolve<3, T>(n, fi, fj, fd, f, x); break;
        case 9: luSolve<9, T>(n, fi, fj, fd, f, x); break;
        case 19: luSolve<19, T>(n, fi, fj, fd, f, x); break;
        case 34: luSolve<34, T>(n, fi, fj, fd, f, x); break;
        default:
            FatalErrorInFunction
                << "fused kernels: no instance for block size " << bs
                << Foam::abort(Foam::FatalError);
    }
}

} // End anonymous namespace


void Foam::compactCoefficientSolver::solveFused
(
    const List<vectorField>& r,
    List<vectorField>& c,
    const labelList& components
) const
{
#ifdef USE_PETSC
    // Preconditioned conjugate gradients for the components at once, as in
    // solvePetscBatched (absolute tolerance tolerance*|b| on the
    // unpreconditioned residual, true residual recomputed at the end of
    // each round, at most three rounds), with own kernels: one product with
    // A and one ILU solve per iteration for all components

    // Copy of A and of the ILU factor at the first fused solve
    if (systemPtr_->aVal.empty())
    {
        setUpFused();
    }

    linearSystem& sys = *systemPtr_;
    const int nc = components.size();
    const int bs = nCoeff_;
    const int bp = compactBlockKernels::padded(bs);
    const int w = 3*bp;
    const std::int64_t n = nCells_;
    const std::size_t nv = std::size_t(n)*w;

    double* X = sys.X.data();
    double* B = sys.B.data();
    double* R = sys.R.data();
    double* Z = sys.Z.data();
    double* P = sys.P.data();
    double* AP = sys.AP.data();

    auto now = []() { return std::chrono::steady_clock::now(); };
    auto since = [](const std::chrono::steady_clock::time_point& t0)
    {
        return std::chrono::duration<double>
        (
            std::chrono::steady_clock::now() - t0
        ).count();
    };

    auto spmm = [&](const double* x, double* y)
    {
        const auto t0 = now();
        fusedMultiply<double>
        (
            bs, n, sys.ai.data(), sys.aj.data(), sys.aVal.data(), x, y
        );
        fusedSpmmSeconds_ += since(t0);
    };
    auto precondition = [&](const double* rr, double* zz)
    {
        const auto t0 = now();
        std::copy(rr, rr + nv, zz);
        if (fusedSingle_)
        {
            fusedLuSolve<float>
            (
                bs, n, sys.fi.data(), sys.fj.data(), sys.fd.data(),
                sys.fValF.data(), zz
            );
        }
        else
        {
            fusedLuSolve<double>
            (
                bs, n, sys.fi.data(), sys.fj.data(), sys.fd.data(),
                sys.fValD.data(), zz
            );
        }
        fusedPcSeconds_ += since(t0);
    };

    // Right-hand sides b = -r and initial guesses (warm start or zero)
    {
        const auto t0 = now();
        std::fill(B, B + nv, 0.0);
        std::fill(X, X + nv, 0.0);
        for (int j = 0; j < nc; ++j)
        {
            const direction cmpt = components[j];
            for (label coeffI = 0; coeffI < nCoeff_; ++coeffI)
            {
                const vectorField& rc = r[coeffI];
                for (label cellI = 0; cellI < nCells_; ++cellI)
                {
                    B[cellI*w + j*bp + coeffI] = -rc[cellI][cmpt];
                }
            }
            if (warmStart_)
            {
                if (label(sys.warm.size()) <= label(cmpt))
                {
                    sys.warm.resize(cmpt + 1, nullptr);
                }
                if (sys.warm[cmpt])
                {
                    const PetscScalar* wv = nullptr;
                    AssertPETSc(VecGetArrayRead(sys.warm[cmpt], &wv));
                    for (label cellI = 0; cellI < nCells_; ++cellI)
                    {
                        for (label coeffI = 0; coeffI < nCoeff_; ++coeffI)
                        {
                            X[cellI*w + j*bp + coeffI] =
                                wv[index(cellI, coeffI)];
                        }
                    }
                    AssertPETSc(VecRestoreArrayRead(sys.warm[cmpt], &wv));
                }
            }
        }
        fusedVectorSeconds_ += since(t0);
    }

    // Column-wise reductions over the [cell][rhs][bp] layout
    auto dots = [&](const double* u, const double* v, double out[3])
    {
        out[0] = out[1] = out[2] = 0;
        for (std::int64_t i = 0; i < n; ++i)
        {
            const double* ui = u + i*w;
            const double* vi = v + i*w;
            for (int j = 0; j < 3; ++j)
            {
                double s = 0;
                for (int k = 0; k < bp; ++k)
                {
                    s += ui[j*bp + k]*vi[j*bp + k];
                }
                out[j] += s;
            }
        }
    };

    double bNorm[3], target[3], rNorm[3], rz[3], tmp[3];
    label its[3] = {0, 0, 0};
    bool active[3] = {false, false, false};

    // Relaxation inside the outer Krylov solve (relaxPerturbed)
    scalar relax = 1;
    if (relaxPerturbed_ && outerKrylovActive)
    {
        relax = min
        (
            relaxMax_,
            max(scalar(1), relaxTheta_/max(outerKrylovRelative, 1e-300))
        );
    }

    dots(B, B, tmp);
    for (int j = 0; j < 3; ++j)
    {
        bNorm[j] = std::sqrt(tmp[j]);
        target[j] = relax*tolerance_*bNorm[j];
    }

    auto trueResidual = [&]()
    {
        spmm(X, AP);
        const auto t0 = now();
        for (std::size_t k = 0; k < nv; ++k)
        {
            R[k] = B[k] - AP[k];
        }
        dots(R, R, tmp);
        for (int j = 0; j < 3; ++j)
        {
            rNorm[j] = std::sqrt(tmp[j]);
        }
        fusedVectorSeconds_ += since(t0);
    };

    trueResidual();

    for (label round = 0; round < 3; ++round)
    {
        bool any = false;
        for (int j = 0; j < nc; ++j)
        {
            active[j] =
                bNorm[j] > 0 && rNorm[j] > target[j] && its[j] < maxIter_;
            any = any || active[j];
        }
        if (!any)
        {
            break;
        }

        precondition(R, Z);
        {
            const auto t0 = now();
            dots(R, Z, rz);
            for (std::int64_t i = 0; i < n; ++i)
            {
                for (int j = 0; j < 3; ++j)
                {
                    double* pi = P + i*w + j*bp;
                    const double* zi = Z + i*w + j*bp;
                    for (int k = 0; k < bp; ++k)
                    {
                        pi[k] = active[j] ? zi[k] : 0.0;
                    }
                }
            }
            fusedVectorSeconds_ += since(t0);
        }

        while (any)
        {
            spmm(P, AP);

            const auto t0 = now();
            double pAp[3], alpha[3] = {0, 0, 0};
            dots(P, AP, pAp);
            for (int j = 0; j < nc; ++j)
            {
                if (active[j])
                {
                    alpha[j] = rz[j]/pAp[j];
                }
            }
            for (std::int64_t i = 0; i < n; ++i)
            {
                for (int j = 0; j < nc; ++j)
                {
                    if (!active[j])
                    {
                        continue;
                    }
                    const std::size_t o = i*w + j*bp;
                    for (int k = 0; k < bp; ++k)
                    {
                        X[o + k] += alpha[j]*P[o + k];
                        R[o + k] -= alpha[j]*AP[o + k];
                    }
                }
            }
            dots(R, R, tmp);
            fusedVectorSeconds_ += since(t0);

            any = false;
            bool stillActive[3] = {false, false, false};
            for (int j = 0; j < nc; ++j)
            {
                if (!active[j])
                {
                    continue;
                }
                rNorm[j] = std::sqrt(tmp[j]);
                ++its[j];
                stillActive[j] = rNorm[j] > target[j] && its[j] < maxIter_;
                any = any || stillActive[j];
            }
            if (!any)
            {
                break;
            }

            precondition(R, Z);

            const auto t1 = now();
            double rzNew[3];
            dots(R, Z, rzNew);
            for (std::int64_t i = 0; i < n; ++i)
            {
                for (int j = 0; j < 3; ++j)
                {
                    double* pi = P + i*w + j*bp;
                    const double* zi = Z + i*w + j*bp;
                    if (j < nc && stillActive[j])
                    {
                        const double beta = rzNew[j]/rz[j];
                        for (int k = 0; k < bp; ++k)
                        {
                            pi[k] = zi[k] + beta*pi[k];
                        }
                    }
                    else
                    {
                        for (int k = 0; k < bp; ++k)
                        {
                            pi[k] = 0;
                        }
                    }
                }
            }
            for (int j = 0; j < nc; ++j)
            {
                if (stillActive[j])
                {
                    rz[j] = rzNew[j];
                }
                active[j] = stillActive[j];
            }
            fusedVectorSeconds_ += since(t1);
        }

        trueResidual();
    }

    // Solutions, warm-start copies and statistics
    c.setSize(nCoeff_);
    forAll(c, coeffI)
    {
        c[coeffI].setSize(nCells_);
        c[coeffI] = vector::zero;
    }
    for (int j = 0; j < nc; ++j)
    {
        const direction cmpt = components[j];
        for (label coeffI = 0; coeffI < nCoeff_; ++coeffI)
        {
            vectorField& cc = c[coeffI];
            for (label cellI = 0; cellI < nCells_; ++cellI)
            {
                cc[cellI][cmpt] = X[cellI*w + j*bp + coeffI];
            }
        }
        if (warmStart_)
        {
            if (!sys.warm[cmpt])
            {
                AssertPETSc(VecDuplicate(sys.b, &sys.warm[cmpt]));
            }
            PetscScalar* wv = nullptr;
            AssertPETSc(VecGetArray(sys.warm[cmpt], &wv));
            for (label cellI = 0; cellI < nCells_; ++cellI)
            {
                for (label coeffI = 0; coeffI < nCoeff_; ++coeffI)
                {
                    wv[index(cellI, coeffI)] = X[cellI*w + j*bp + coeffI];
                }
            }
            AssertPETSc(VecRestoreArray(sys.warm[cmpt], &wv));
        }

        nIterations_ += its[j];
        maxIterations_ = max(maxIterations_, its[j]);
        const scalar relative = bNorm[j] > 0 ? rNorm[j]/bNorm[j] : 0;
        maxRelativeResidual_ = max(maxRelativeResidual_, relative);
        if (bNorm[j] > 0 && rNorm[j] > target[j])
        {
            ++nNotConverged_;
        }
        ++nSolves_;
    }
#endif
}


void Foam::compactCoefficientSolver::solvePetscBatched
(
    const List<vectorField>& r,
    List<vectorField>& c,
    const labelList& components
) const
{
#ifdef USE_PETSC
    // Preconditioned conjugate gradients for every component at once: the
    // same iteration and stopping test as solvePetsc (absolute tolerance
    // tolerance*|b| on the unpreconditioned residual, then the true
    // residual, recomputed, with at most two restarts from it), but the
    // products with the shared matrix A are one matrix-matrix product over
    // the components (A is read once per iteration instead of once per
    // component). The preconditioner is the KSP's, applied column by column
    linearSystem& sys = *systemPtr_;
    const PetscInt nc = components.size();
    const PetscInt n = size();

    if (sys.nBatch != nc)
    {
        for (Mat* m : {&sys.Xb, &sys.Bb, &sys.Rb, &sys.Zb, &sys.Pb, &sys.APb})
        {
            if (*m) AssertPETSc(MatDestroy(m));
        }
        for (Mat* m : {&sys.Xb, &sys.Bb, &sys.Rb, &sys.Zb, &sys.Pb})
        {
            AssertPETSc(MatCreateSeqDense(PETSC_COMM_SELF, n, nc, nullptr, m));
        }
        AssertPETSc
        (
            MatMatMult(sys.pA, sys.Pb, MAT_INITIAL_MATRIX, PETSC_DEFAULT, &sys.APb)
        );
        sys.nBatch = nc;
    }

    PC pc = nullptr;
    AssertPETSc(KSPGetPC(sys.ksp, &pc));

    // Right-hand sides b = -r and initial guesses (warm start or zero)
    {
        PetscScalar* bv = nullptr;
        PetscScalar* xv = nullptr;
        PetscInt ldb = 0, ldx = 0;
        AssertPETSc(MatDenseGetArray(sys.Bb, &bv));
        AssertPETSc(MatDenseGetLDA(sys.Bb, &ldb));
        AssertPETSc(MatDenseGetArray(sys.Xb, &xv));
        AssertPETSc(MatDenseGetLDA(sys.Xb, &ldx));
        for (PetscInt j = 0; j < nc; ++j)
        {
            const direction cmpt = components[j];
            for (label coeffI = 0; coeffI < nCoeff_; ++coeffI)
            {
                const vectorField& rc = r[coeffI];
                for (label cellI = 0; cellI < nCells_; ++cellI)
                {
                    bv[j*ldb + index(cellI, coeffI)] = -rc[cellI][cmpt];
                }
            }
            for (PetscInt i = 0; i < n; ++i)
            {
                xv[j*ldx + i] = 0;
            }
            if (warmStart_)
            {
                if (label(sys.warm.size()) <= label(cmpt))
                {
                    sys.warm.resize(cmpt + 1, nullptr);
                }
                if (sys.warm[cmpt])
                {
                    const PetscScalar* wv = nullptr;
                    AssertPETSc(VecGetArrayRead(sys.warm[cmpt], &wv));
                    for (PetscInt i = 0; i < n; ++i)
                    {
                        xv[j*ldx + i] = wv[i];
                    }
                    AssertPETSc(VecRestoreArrayRead(sys.warm[cmpt], &wv));
                }
            }
        }
        AssertPETSc(MatDenseRestoreArray(sys.Xb, &xv));
        AssertPETSc(MatDenseRestoreArray(sys.Bb, &bv));
    }

    std::vector<PetscReal> bNorm(nc), target(nc), rNorm(nc), rz(nc);
    std::vector<label> its(nc, 0);
    std::vector<bool> active(nc);
    {
        Vec bj;
        for (PetscInt j = 0; j < nc; ++j)
        {
            AssertPETSc(MatDenseGetColumnVecRead(sys.Bb, j, &bj));
            AssertPETSc(VecNorm(bj, NORM_2, &bNorm[j]));
            AssertPETSc(MatDenseRestoreColumnVecRead(sys.Bb, j, &bj));
            target[j] = tolerance_*bNorm[j];
        }
    }

    // True residual R = B - A X and its column norms
    auto trueResidual = [&]()
    {
        AssertPETSc(MatMatMult(sys.pA, sys.Xb, MAT_REUSE_MATRIX, PETSC_DEFAULT, &sys.APb));
        AssertPETSc(MatCopy(sys.Bb, sys.Rb, SAME_NONZERO_PATTERN));
        AssertPETSc(MatAXPY(sys.Rb, -1.0, sys.APb, SAME_NONZERO_PATTERN));
        Vec rj;
        for (PetscInt j = 0; j < nc; ++j)
        {
            AssertPETSc(MatDenseGetColumnVecRead(sys.Rb, j, &rj));
            AssertPETSc(VecNorm(rj, NORM_2, &rNorm[j]));
            AssertPETSc(MatDenseRestoreColumnVecRead(sys.Rb, j, &rj));
        }
    };

    trueResidual();

    for (label round = 0; round < 3; ++round)
    {
        // Start (or restart) every unconverged column from its residual
        bool any = false;
        for (PetscInt j = 0; j < nc; ++j)
        {
            active[j] = bNorm[j] > 0 && rNorm[j] > target[j] && its[j] < maxIter_;
            any = any || active[j];

            Vec rj, zj, pj;
            AssertPETSc(MatDenseGetColumnVec(sys.Pb, j, &pj));
            if (active[j])
            {
                AssertPETSc(MatDenseGetColumnVecRead(sys.Rb, j, &rj));
                AssertPETSc(MatDenseGetColumnVec(sys.Zb, j, &zj));
                AssertPETSc(PCApply(pc, rj, zj));
                AssertPETSc(VecDot(rj, zj, &rz[j]));
                AssertPETSc(VecCopy(zj, pj));
                AssertPETSc(MatDenseRestoreColumnVec(sys.Zb, j, &zj));
                AssertPETSc(MatDenseRestoreColumnVecRead(sys.Rb, j, &rj));
            }
            else
            {
                AssertPETSc(VecSet(pj, 0.0));
            }
            AssertPETSc(MatDenseRestoreColumnVec(sys.Pb, j, &pj));
        }
        if (!any)
        {
            break;
        }

        while (any)
        {
            AssertPETSc(MatMatMult(sys.pA, sys.Pb, MAT_REUSE_MATRIX, PETSC_DEFAULT, &sys.APb));

            any = false;
            for (PetscInt j = 0; j < nc; ++j)
            {
                if (!active[j])
                {
                    continue;
                }
                Vec xj, rj, zj, pj, apj;
                AssertPETSc(MatDenseGetColumnVec(sys.Xb, j, &xj));
                AssertPETSc(MatDenseGetColumnVec(sys.Rb, j, &rj));
                AssertPETSc(MatDenseGetColumnVec(sys.Zb, j, &zj));
                AssertPETSc(MatDenseGetColumnVec(sys.Pb, j, &pj));
                AssertPETSc(MatDenseGetColumnVecRead(sys.APb, j, &apj));

                PetscScalar pAp = 0;
                AssertPETSc(VecDot(pj, apj, &pAp));
                const PetscScalar alpha = rz[j]/pAp;
                AssertPETSc(VecAXPY(xj, alpha, pj));
                AssertPETSc(VecAXPY(rj, -alpha, apj));
                AssertPETSc(VecNorm(rj, NORM_2, &rNorm[j]));
                ++its[j];

                if (rNorm[j] <= target[j] || its[j] >= maxIter_)
                {
                    active[j] = false;
                    AssertPETSc(VecSet(pj, 0.0));
                }
                else
                {
                    AssertPETSc(PCApply(pc, rj, zj));
                    PetscScalar rzNew = 0;
                    AssertPETSc(VecDot(rj, zj, &rzNew));
                    AssertPETSc(VecAYPX(pj, rzNew/rz[j], zj));
                    rz[j] = rzNew;
                    any = true;
                }

                AssertPETSc(MatDenseRestoreColumnVecRead(sys.APb, j, &apj));
                AssertPETSc(MatDenseRestoreColumnVec(sys.Pb, j, &pj));
                AssertPETSc(MatDenseRestoreColumnVec(sys.Zb, j, &zj));
                AssertPETSc(MatDenseRestoreColumnVec(sys.Rb, j, &rj));
                AssertPETSc(MatDenseRestoreColumnVec(sys.Xb, j, &xj));
            }
        }

        trueResidual();
    }

    // Solutions, warm-start copies and statistics
    c.setSize(nCoeff_);
    forAll(c, coeffI)
    {
        c[coeffI].setSize(nCells_);
        c[coeffI] = vector::zero;
    }
    const PetscScalar* xv = nullptr;
    PetscInt ldx = 0;
    AssertPETSc(MatDenseGetArrayRead(sys.Xb, &xv));
    AssertPETSc(MatDenseGetLDA(sys.Xb, &ldx));
    for (PetscInt j = 0; j < nc; ++j)
    {
        const direction cmpt = components[j];
        for (label coeffI = 0; coeffI < nCoeff_; ++coeffI)
        {
            vectorField& cc = c[coeffI];
            for (label cellI = 0; cellI < nCells_; ++cellI)
            {
                cc[cellI][cmpt] = xv[j*ldx + index(cellI, coeffI)];
            }
        }
        if (warmStart_)
        {
            if (!sys.warm[cmpt])
            {
                AssertPETSc(VecDuplicate(sys.b, &sys.warm[cmpt]));
            }
            PetscScalar* wv = nullptr;
            AssertPETSc(VecGetArray(sys.warm[cmpt], &wv));
            for (PetscInt i = 0; i < n; ++i)
            {
                wv[i] = xv[j*ldx + i];
            }
            AssertPETSc(VecRestoreArray(sys.warm[cmpt], &wv));
        }

        nIterations_ += its[j];
        maxIterations_ = max(maxIterations_, its[j]);
        const scalar relative = bNorm[j] > 0 ? rNorm[j]/bNorm[j] : 0;
        maxRelativeResidual_ = max(maxRelativeResidual_, relative);
        if (bNorm[j] > 0 && rNorm[j] > target[j])
        {
            ++nNotConverged_;
        }
        ++nSolves_;
    }
    AssertPETSc(MatDenseRestoreArrayRead(sys.Xb, &xv));
#endif
}


Foam::scalar Foam::compactCoefficientSolver::solvePetsc
(
    const label component
) const
{
#ifdef USE_PETSC
    const linearSystem& sys = *systemPtr_;

    PetscReal bNorm = 0;
    AssertPETSc(VecNorm(sys.b, NORM_2, &bNorm));
    AssertPETSc(VecSet(sys.x, 0.0));
    if (bNorm == 0)
    {
        return 0;
    }

    // Warm start: the previous solution of this component as the initial
    // guess (the stopping test below is absolute, tolerance*|b|, so it is
    // the same test as from zero)
    Vec warmVec = nullptr;
    if (warmStart_)
    {
        linearSystem& wsys = *systemPtr_;
        if (label(wsys.warm.size()) <= currentComponent_)
        {
            wsys.warm.resize(currentComponent_ + 1, nullptr);
        }
        if (!wsys.warm[currentComponent_])
        {
            AssertPETSc(VecDuplicate(sys.b, &wsys.warm[currentComponent_]));
            AssertPETSc(VecSet(wsys.warm[currentComponent_], 0.0));
        }
        warmVec = wsys.warm[currentComponent_];
        AssertPETSc(VecCopy(warmVec, sys.x));
    }
    AssertPETSc(KSPSetInitialGuessNonzero(sys.ksp, warmVec ? PETSC_TRUE : PETSC_FALSE));

    // From zero: |b - A x| <= tolerance |b| on the unpreconditioned
    // residual (absolute tolerance tolerance*|b|, so the same test applies
    // to the correction solves). Then the true residual, recomputed; a
    // correction solve on it if needed (at most twice)
    const PetscReal target = tolerance_*bNorm;
    PetscReal rNorm = bNorm;
    label iterations = 0;
    KSPConvergedReason reason = KSP_CONVERGED_ITERATING;
    label round = 0;

    for (; round < 3 && rNorm > target && iterations < maxIter_; ++round)
    {
        AssertPETSc
        (
            KSPSetTolerances
            (
                sys.ksp, 0.0, target, PETSC_DEFAULT, maxIter_ - iterations
            )
        );

        if (round == 0)
        {
            AssertPETSc(KSPSolve(sys.ksp, sys.b, sys.x));
        }
        else
        {
            AssertPETSc(KSPSetInitialGuessNonzero(sys.ksp, PETSC_FALSE));
            AssertPETSc(KSPSolve(sys.ksp, sys.r, sys.dx));
            AssertPETSc(VecAXPY(sys.x, 1.0, sys.dx));
        }

        PetscInt its = 0;
        AssertPETSc(KSPGetIterationNumber(sys.ksp, &its));
        AssertPETSc(KSPGetConvergedReason(sys.ksp, &reason));
        iterations += its;

        if (reason < 0 && reason != KSP_DIVERGED_ITS)
        {
            FatalErrorInFunction
                << "The PETSc solve of the " << name_ << " coefficients "
                << "(solve " << component << ") failed: "
                << KSPConvergedReasons[reason] << " after " << its
                << " iterations" << abort(FatalError);
        }

        // True residual r = b - A x
        AssertPETSc(MatMult(sys.pA, sys.x, sys.r));
        AssertPETSc(VecAYPX(sys.r, -1.0, sys.b));
        AssertPETSc(VecNorm(sys.r, NORM_2, &rNorm));
    }

    nIterations_ += iterations;
    maxIterations_ = max(maxIterations_, iterations);

    if (warmVec)
    {
        AssertPETSc(VecCopy(sys.x, warmVec));
    }

    const scalar relative = rNorm/bNorm;
    if (rNorm > target)
    {
        ++nNotConverged_;
        FatalErrorInFunction
            << "The PETSc solve of the " << name_ << " coefficients (solve "
            << component << ") did not reach the tolerance: true relative "
            << "residual " << relative << " > " << tolerance_ << " after "
            << iterations << " iterations in " << round << " rounds (last "
            << "KSP reason " << KSPConvergedReasons[reason] << "). Raise "
            << "maxIter or change the solver (options prefix compact_"
            << name_ << "_coeff_)" << abort(FatalError);
    }

    return relative;
#else
    return 0;
#endif
}


// ************************************************************************* //
