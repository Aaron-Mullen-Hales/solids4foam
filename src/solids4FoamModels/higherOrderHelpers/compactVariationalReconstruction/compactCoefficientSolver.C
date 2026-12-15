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
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <chrono>
#include <vector>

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

    // method direct | iterative of the compactCoefficientSolver controls
    bool readIterative(const Foam::dictionary& controls)
    {
        const Foam::word method =
            controls.lookupOrDefault<Foam::word>("method", "direct");

        if (method != "direct" && method != "iterative")
        {
            FatalErrorInFunction
                << "compactCoefficientSolver method " << method
                << " unknown. Valid methods are direct and iterative"
                << Foam::abort(Foam::FatalError);
        }

        return method == "iterative";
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
    iterative_(readIterative(controls)),
    tolerance_(controls.lookupOrDefault<scalar>("tolerance", 1e-14)),
    maxIter_(controls.lookupOrDefault<label>("maxIter", 1000)),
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

    if (iterative_)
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

    // Iterative method: largest |A_NP - A_PN^T|, relative to the largest
    // entry (the block storage relies on the symmetry of A)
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

        if (iterative_)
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

    if (iterative_ && asymmetry > 1e-12*max(largest, VSMALL))
    {
        FatalErrorInFunction
            << "The " << name_ << " coefficient matrix is not symmetric "
            << "(largest |A_NP - A_PN^T| = " << asymmetry << ", largest "
            << "entry " << largest << "): the iterative method needs "
            << "symmetry" << abort(FatalError);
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

            if (iterative_)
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


void Foam::compactCoefficientSolver::factorise()
{
    linearSystem& sys = *systemPtr_;

    if (sys.factorised)
    {
        return;
    }

    const auto start = std::chrono::steady_clock::now();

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

    forAll(components, i)
    {
        const direction cmpt = components[i];

        forAll(rc, coeffI)
        {
            rc[coeffI] = r[coeffI].component(cmpt);
        }

        const scalar relative = solveComponent(rc, cc);
        maxRelativeResidual_ = max(maxRelativeResidual_, relative);

        forAll(c, coeffI)
        {
            c[coeffI].replace(cmpt, cc[coeffI]);
        }

        ++nSolves_;
    }

    solveSeconds_ += secondsSince(start);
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
    if (iterative_)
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



// ************************************************************************* //
