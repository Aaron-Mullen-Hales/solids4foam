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
    Foam::pressureProjectionDefect

Description
    Polynomial-preserving projection-defect operator R of a cell pressure
    field and the penalty R^T W R, W = diag(V), for the mixed formulations
    (research option, 2-D, serial).

    For every selected cell P a degree-k polynomial pi_P is fitted by least
    squares to the pressure unknowns of a patch S_P of nearby cells that
    excludes P, and

        (R p)_P = p_P - ell_P(pi_P),

    where ell_P is what the unknown of P represents: the value at the cell
    centre ("point": moving least squares, low order) or the exact cell
    average ("average": k-exact, compact). The patch is the set of cells
    within cellCells-distance r of P, P excluded, with r increased until
    the patch holds at least ratio*dim(P_k) cells and its scaled
    Vandermonde matrix has full rank. R annihilates the unknowns of every
    global polynomial of degree <= k, including constants; R^T W R is
    symmetric positive semi-definite with that kernel, and
    1^T R^T W R = 0 (the penalty does not change the global volume
    balance).

    rows: "all" (default) or "boundary" (defects only for cells with a
    face on a non-empty patch); patchCells: "all" (default) or "interior"
    (boundary cells are never used to predict another cell).

SourceFiles
    pressureProjectionDefect.C

\*---------------------------------------------------------------------------*/

#ifndef pressureProjectionDefect_H
#define pressureProjectionDefect_H

#include "fvMesh.H"
#include "scalarField.H"
#include "labelList.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

class pressureProjectionDefect
{
    // Private data

        const fvMesh& mesh_;

        const label order_;

        const word kind_;

        const scalar ratio_;

        const word rows_;

        const word patchCells_;

        //- Cells that carry a defect
        labelList rowCells_;

        //- Patch cells and prediction weights of every defect row:
        //  (R p)_r = p_{rowCells_[r]} - sum_j weights_[r][j] p_{stencil_[r][j]}
        List<labelList> stencil_;

        List<scalarList> weights_;

        //- Largest condition number of the scaled patch Vandermonde matrices
        scalar maxCondition_;


    // Private Member Functions

        //- Number of monomials of degree <= order_ in nDims() variables
        label nMonomials() const;

        //- Number of solution directions of the mesh (2 or 3)
        label nDims() const;

        //- Empty (out-of-plane) direction of the 2-D mesh
        direction emptyDirection() const;

        void calcOperator();

        //- Disallow default bitwise copy construct and assignment
        pressureProjectionDefect(const pressureProjectionDefect&);
        void operator=(const pressureProjectionDefect&);


public:

    // Constructors

        pressureProjectionDefect
        (
            const fvMesh& mesh,
            const label order,
            const word& kind,
            const scalar ratio,
            const word& rows,
            const word& patchCells
        );


    // Member Functions

        //- Defect R p (one value per defect row)
        tmp<scalarField> defect(const scalarField& p) const;

        //- R^T diag(V) R p (one value per cell)
        tmp<scalarField> penalty(const scalarField& p) const;

        //- Restriction of R^T diag(V) R to the face-neighbour pattern:
        //  diagonal (per cell) and internal-face (owner-neighbour) entries
        void compactPattern(scalarField& diag, scalarField& upper) const;

        //- Diagnostics
        label nRows() const
        {
            return rowCells_.size();
        }

        label minStencil() const;

        label maxStencil() const;

        scalar maxCondition() const
        {
            return maxCondition_;
        }
};


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
