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

Class
    Foam::compactCoefficientSolver

Description
    Solves the stationarity equations of a compact variational
    reconstruction for its polynomial coefficients, with the cell averages
    held fixed. Used to eliminate the coefficients from the outer Newton
    system (compactCoefficientSolve eliminated).

    In words: the face-jump functional J of compactVariationalReconstruction
    is quadratic in the coefficients c of all cells, so its stationarity
    rows are affine in c,

        R(c) = A c + R(0),

    where A is the Hessian of J with respect to c and R(0) is the residual
    with all coefficients set to zero. R(0) carries everything else the
    rows depend on: the cell averages, the prescribed boundary values and,
    for the pressure, the traction-boundary term. A depends only on the mesh,
    the quadrature, the functional weights and which patches carry a
    prescribed value, so it is assembled and factorised once. Each solve is
    then two triangular sweeps per field component:

        c = -A^-1 R(0).

    R(0) is evaluated by the existing residual implementation, so the
    eliminated and the coupled formulations share the same equations.

    A couples a cell only to its face neighbours (blocks of nCoeff x nCoeff
    scalars). It is the same matrix for every Cartesian component of a
    vector field. It is symmetric positive definite whenever the only
    coefficients with zero jumps everywhere are zero, i.e. whenever no
    non-zero polynomial of the reconstruction degree has a zero cell average
    in every cell (and, if prescribed-value patches exist, zero boundary
    values there). That holds for any mesh with more cells than
    coefficients per cell. The factorisation is a sparse LDL^T with an
    approximate-minimum-degree ordering (Eigen), and it fails loudly if a
    pivot is not positive.

    The constructor checks the assembled matrix against the residual
    implementation, A c == R(c) - R(0) for a deterministic test vector c,
    and every solve records its relative residual |A c + R(0)|/|R(0)|.

    Two ways of solving with A (sub-dictionary compactCoefficientSolver of
    the solid model, read by compactVariationalState):
        method direct;      (default) the sparse LDL^T above. Its factor
                            fills in strongly in 3-D (AMD ordering of the
                            scalar matrix): 3.7 GB at 20^3 cells and cubic
                            polynomials, growing faster than the mesh.
        method iterative;   preconditioned conjugate gradients. A is stored
                            in nCoeff x nCoeff blocks, one per cell and one
                            per internal face (A is symmetric, so the
                            neighbour-owner block is the transpose of the
                            owner-neighbour block), with no global
                            factorisation; the preconditioner is the
                            Cholesky factor of each diagonal block (block
                            Jacobi). Each solve starts from zero and stops
                            when |A c + R(0)| <= tolerance |R(0)| (default
                            1e-14) or after maxIter iterations (default
                            1000), so the result does not depend on earlier
                            solves.
        method petsc;       the same conjugate gradients from PETSc: KSP
                            (default type cg) with point-block Jacobi
                            (pbjacobi, one nCoeff x nCoeff block per cell)
                            on a SeqBAIJ matrix of block size nCoeff. The
                            blocks are inserted straight into the PETSc
                            matrix, with no other copy. SeqBAIJ stores both
                            face blocks (owner-neighbour and its transpose),
                            and pbjacobi keeps the inverse of every diagonal
                            block. The matrix and the preconditioner are set
                            up once. Each solve starts from zero, stops at
                            |A c + R(0)| <= tolerance |R(0)| on the
                            unpreconditioned residual, and the true residual
                            is then recomputed explicitly; if it is above
                            the tolerance the solve is repeated on it (at
                            most twice more). A solve that ends above the
                            tolerance, or a KSP breakdown, is a fatal error,
                            so inaccurate coefficients never reach the outer
                            residual. The KSP has its own options prefix,
                            compact_<name>_coeff_ (e.g.
                            -compact_displacement_coeff_ksp_type), read from
                            the options of the outer solve (fvSolution
                            solvers/D options, or the optionsFile) and from
                            the optional sub-dictionary petscOptions of
                            compactCoefficientSolver (keywords without the
                            prefix). tolerance and maxIter are always those
                            of compactCoefficientSolver. Serial only, like
                            the other methods.
    All methods solve the same equations; only the algebra differs.

    With the environment variable S4F_COMPACT_COEFF_DUMP=<file> the
    displacement coefficients of every vector solve are written to <file>
    (overwritten each time; raw doubles, cell by cell, coefficient by
    coefficient, solved components last), for comparing the methods.

SourceFiles
    compactCoefficientSolver.C

\*---------------------------------------------------------------------------*/

#ifndef compactCoefficientSolver_H
#define compactCoefficientSolver_H

#include "compactVariationalReconstruction.H"
#include "dictionary.H"
#include <memory>
#ifdef USE_PETSC
    #include <petscksp.h>
#endif

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

/*---------------------------------------------------------------------------*\
                   Class compactCoefficientSolver Declaration
\*---------------------------------------------------------------------------*/

class compactCoefficientSolver
{
    // Private data

        //- The reconstruction whose coefficients are solved for
        const compactVariationalReconstruction& reconstruction_;

        //- Coefficients per cell (and per component)
        const label nCoeff_;

        //- Number of cells
        const label nCells_;

        //- Name used in messages, e.g. "displacement" or "pressure"
        const word name_;

        //- Sparse matrix and factorisation (Eigen types, kept out of this
        //  header)
        struct linearSystem;
        std::unique_ptr<linearSystem> systemPtr_;

        //- Wall-clock seconds spent assembling and factorising
        scalar setupSeconds_;

        //- Number of solves (one per field component) and their wall time
        mutable label nSolves_;
        mutable scalar solveSeconds_;

        //- Largest relative residual |A c + R(0)|/|R(0)| seen in a solve
        mutable scalar maxRelativeResidual_;

        //- The compactCoefficientSolver controls
        const dictionary controls_;

        //- Method: direct, iterative or petsc
        const word method_;

        //- Iterative solve (method iterative) instead of the LDL^T factor
        const bool iterative_;

        //- PETSc KSP solve (method petsc)
        const bool petsc_;

        //- Method petsc with storage symmetric: A stored as SeqSBAIJ (the
        //  diagonal blocks and the upper-triangular face blocks only,
        //  about 57 % of SeqBAIJ on hexahedra) with the cell-block Jacobi
        //  preconditioner as a shell (Cholesky factors of the diagonal
        //  blocks; PETSc's pbjacobi does not support SBAIJ)
        const bool symmetricStorage_;

        //- Iterative solve: relative residual tolerance and iteration limit
        const scalar tolerance_;
        const label maxIter_;

        //- method petsc: start each solve from the previous solution of
        //  the same component (warmStart, default yes) instead of from
        //  zero. The stopping test (|A c + R(0)| <= tolerance |R(0)|) is
        //  unchanged
        const bool warmStart_;

        //- PETSc method: solve the components together (one conjugate-
        //  gradient iteration for all of them, with one matrix-matrix
        //  product on the shared matrix) instead of one after the other
        //  (batched, default yes; full storage only)
        const bool batched_;

        //- fused given in the dictionary: then a fused solve that is not
        //  possible stops the run instead of falling back to batched
        const bool fusedRequested_;

        //- PETSc method: batched solve with own kernels (fused, default
        //  yes): the matrix and the ILU(k) factor computed by PETSc are
        //  copied into a padded block layout and applied to the three
        //  components at once; the factor may be kept in single precision
        //  (factorPrecision single). Same iteration and stopping test as
        //  the batched solve. Needs PC ilu with the natural ordering and a
        //  block size with kernels (3, 9, 19, 34: the 3-D orders 1 to 4);
        //  when the default is used and these do not hold, set to false in
        //  setUpPetsc (the batched solve is used)
        mutable bool fused_;
        const bool fusedSingle_;

        //- Relaxed tolerance for the solves inside the outer Krylov solve
        //  (relaxPerturbed, default yes; fused solve only): there the
        //  residual is evaluated at a perturbed state u + h v for a
        //  matrix-free product J v, and the error allowed in J v grows as
        //  the outer residual falls (inexact Krylov). The tolerance is
        //  multiplied by
        //      min(relaxMax, max(1, relaxTheta/eta)),
        //  eta = outer residual / initial outer residual (relaxTheta
        //  default 1, relaxMax default 1e4). Residuals at the Newton
        //  iterates (outside the Krylov solve) keep the tolerance
        const bool relaxPerturbed_;
        const scalar relaxTheta_;
        const scalar relaxMax_;

        //- Fused solve: time in the products with A, the preconditioner and
        //  the vector updates
        mutable scalar fusedSpmmSeconds_;
        mutable scalar fusedPcSeconds_;
        mutable scalar fusedVectorSeconds_;

        //- Component of the solve in progress (for warmStart)
        mutable label currentComponent_;

        //- Iterative solve: total and largest number of iterations per solve
        mutable label nIterations_;
        mutable label maxIterations_;

        //- Iterative solve: solves that stopped above the tolerance
        mutable label nNotConverged_;


    // Private Member Functions

        //- Global index of coefficient coeffI of cell cellI
        label index(const label cellI, const label coeffI) const
        {
            return cellI*nCoeff_ + coeffI;
        }

        //- Solve A c = -r for one component; returns |A c + r|/|r|
        scalar solveComponent
        (
            const List<scalarField>& r,
            List<scalarField>& c
        ) const;

        //- Iterative method: y = A x on the block storage
        void blockMultiply(const double* x, double* y) const;

        //- Iterative method: y = M^-1 x with M the block diagonal of A
        void blockJacobi(const double* x, double* y) const;

        //- Iterative method: x = A^-1 b by preconditioned conjugate
        //  gradients from x = 0, until |b - A x| <= tolerance*bRef;
        //  returns the number of iterations
        label conjugateGradient
        (
            const double* b,
            double* x,
            const double bRef
        ) const;

        //- Iterative method: add a block to the diagonal block of cellI
        void addDiagonalBlock(const label cellI, const List<scalar>& block);

        //- PETSc method: add block (row-major) at block (rowCell, colCell)
        void addPetscBlock
        (
            const label rowCell,
            const label colCell,
            const double* block
        );

        //- PETSc method: create the KSP and its options (in factorise)
        void setUpPetsc();

        //- PETSc method: x = -A^-1 r into the work vectors; returns the
        //  relative true residual
        scalar solvePetsc(const label component) const;

        //- Set up the fused solve (after the KSP set-up)
        void setUpFused() const;

        //- Fused solve of the given components (fused_)
        void solveFused
        (
            const List<vectorField>& r,
            List<vectorField>& c,
            const labelList& components
        ) const;

        //- Batched PETSc solve of the given components (batched_)
        void solvePetscBatched
        (
            const List<vectorField>& r,
            List<vectorField>& c,
            const labelList& components
        ) const;

        //- Disallow default bitwise copy construct
        compactCoefficientSolver(const compactCoefficientSolver&);

        //- Disallow default bitwise assignment
        void operator=(const compactCoefficientSolver&);


public:

    // Outer Krylov state, for relaxPerturbed (set by the hooks below)

        //- True while the outer KSP is solving
        static bool outerKrylovActive;

        //- Outer residual norm relative to its initial value
        static double outerKrylovRelative;

        //- Install pre/post-solve hooks and a monitor on the outer KSP
        //  (once per KSP)
        static void installOuterKrylovHooks(void* outerKsp);

    // Constructors

        //- Assemble the Hessian of the functional of reconstruction: all
        //  internal faces, plus the boundary faces of the patches flagged
        //  in prescribedPatches (value-jump term of a prescribed boundary
        //  value). Call addCellOuterProduct for any extra term, then
        //  factorise()
        compactCoefficientSolver
        (
            const compactVariationalReconstruction& reconstruction,
            const boolList& prescribedPatches,
            const word& name,
            const dictionary& controls = dictionary::null
        );


    //- Destructor
    ~compactCoefficientSolver();


    // Member Functions

        //- Add factor*phi*phi^T to the diagonal block of cell cellI, e.g.
        //  for a boundary penalty on the value of the cell polynomial
        void addCellOuterProduct
        (
            const label cellI,
            const compactVariationalReconstruction::basisList& phi,
            const scalar factor
        );

        //- Factorise the assembled matrix (once; the matrix is fixed)
        void factorise();

#ifdef USE_PETSC
        //- The assembled matrix A (SeqBAIJ, block size nCoeff) of method
        //  petsc, after factorise(); owned by this object. Compact 1 uses it
        //  for the coefficient block of its block preconditioner
        //  (compactPreconditioner { coefficientBlock scalar; })
        Mat petscMatrix() const;

        //- Storage symmetric (SeqSBAIJ) of method petsc
        bool symmetricStorage() const
        {
            return symmetricStorage_;
        }

        //- Set the preconditioner of ksp (a KSP on petscMatrix() or a
        //  matrix of the same layout) to the cell-block Jacobi of A: a
        //  shell applying the Cholesky factors of the diagonal blocks.
        //  Storage symmetric only, after factorise()
        void setBlockJacobiPC(KSP ksp) const;
#endif

        //- Apply the assembled matrix, result = A c (for checks)
        void apply
        (
            const List<scalarField>& c,
            List<scalarField>& result
        ) const;

        //- Scalar field: c = -A^-1 r, with r the residual at c = 0
        void solve
        (
            const List<scalarField>& r,
            List<scalarField>& c
        ) const;

        //- Vector field: the same solve for each listed component
        void solve
        (
            const List<vectorField>& r,
            List<vectorField>& c,
            const labelList& components
        ) const;

        //- Relative difference between A c and Rc - R0, where Rc and R0 are
        //  the residuals of the reference implementation at c and at zero
        scalar checkAgainst
        (
            const List<scalarField>& c,
            const List<scalarField>& Rc,
            const List<scalarField>& R0
        ) const;

        //- Number of unknowns, nCells*nCoeff
        label size() const
        {
            return nCells_*nCoeff_;
        }

        //- Non-zeros of the matrix and of the factor
        label matrixNonZeros() const;
        label factorNonZeros() const;

        //- Timing and accuracy statistics
        scalar setupSeconds() const
        {
            return setupSeconds_;
        }

        label nSolves() const
        {
            return nSolves_;
        }

        scalar solveSeconds() const
        {
            return solveSeconds_;
        }

        scalar maxRelativeResidual() const
        {
            return maxRelativeResidual_;
        }

        //- Iterative method in use (iterative or petsc), and its iteration
        //  statistics
        bool iterative() const
        {
            return iterative_ || petsc_;
        }

        //- Method name: direct, iterative or petsc
        const word& method() const
        {
            return method_;
        }

        label nIterations() const
        {
            return nIterations_;
        }

        label maxIterations() const
        {
            return maxIterations_;
        }

        label nNotConverged() const
        {
            return nNotConverged_;
        }

        //- Fused solve: whether used, and time in A products, the
        //  preconditioner and the vector updates
        bool fused() const
        {
            return fused_;
        }

        //- Relaxed tolerance in use (needs the fused solve)
        bool relaxPerturbed() const
        {
            return relaxPerturbed_ && fused_;
        }

        scalar fusedSpmmSeconds() const
        {
            return fusedSpmmSeconds_;
        }

        scalar fusedPcSeconds() const
        {
            return fusedPcSeconds_;
        }

        scalar fusedVectorSeconds() const
        {
            return fusedVectorSeconds_;
        }

        //- Bytes held by the matrix and its factor or preconditioner
        double storageBytes() const;
};


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
