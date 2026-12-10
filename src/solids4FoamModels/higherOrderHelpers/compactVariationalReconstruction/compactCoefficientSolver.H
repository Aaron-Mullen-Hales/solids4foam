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

SourceFiles
    compactCoefficientSolver.C

\*---------------------------------------------------------------------------*/

#ifndef compactCoefficientSolver_H
#define compactCoefficientSolver_H

#include "compactVariationalReconstruction.H"
#include <memory>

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

        //- Disallow default bitwise copy construct
        compactCoefficientSolver(const compactCoefficientSolver&);

        //- Disallow default bitwise assignment
        void operator=(const compactCoefficientSolver&);


public:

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
            const word& name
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
};


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
