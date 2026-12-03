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
    leastSquaresStencil

Description
    Constructs cell- and face-centred stencils for least-squares
    reconstruction using a nearest-neighbour strategy.

    For local stencils, neighbouring cells are identified using layered
    topological searches on the fvMesh. For non-local (remote) contributions
    in parallel runs, candidate cells are identified using spatial bounding
    boxes and exchanged between processors via MPI. Remote stencil entries
    are stored using global indices and geometric information to ensure
    consistency across processor boundaries.

    Face-centred stencils are constructed first, and corresponding
    cell-centred stencils are subsequently assembled by combining the
    surrounding face stencils. Although constructing cell stencils directly
    would reduce the total number of stencil builds, the current approach
    was chosen for improved robustness, particularly for faces near
    processor boundaries and other geometrically challenging regions.

    The resulting stencils are intended for high-order least-squares gradient
    and reconstruction operators in solids4foam, with explicit support for
    parallel execution.

SourceFile
    leastSquaresStencil.C
    leastSquaresStencilTemplates.C

Author
    Ivan Batistic, UCD.
    Philip Cardiff, UCD.

\*---------------------------------------------------------------------------*/

#ifndef leastSquaresStencil_H
#define leastSquaresStencil_H

#include "Map.H"
#include "Field.H"
#include "tmp.H"
#include "globalIndex.H"
#include "treeBoundBox.H"
#include "autoPtr.H"
#include "weightFunction.H"
#include "CompactListList.H"
#include "boolList.H"
#include "compatibilityFunctions.H"


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

// Forward Declarations
class fvMesh;


class leastSquaresStencil
{

    // Private data

        //- Store reference to the mesh
        const fvMesh& mesh_;

        //- Global cell addressing object for converting between local and
        //  global indices
        const globalIndex globalCells_;

        //- First halo depth is multiplied with this number to get estimation
        //  of multi-layer thickness
        const scalar haloDepthScale_;

        //- Stencil size for faces
        const label N_;

         //- Stencil size for cells
        const label Nc_;

        //- Polynomial order used by the opt-in stencil condition check
        //  (0: no check)
        const label polynomialOrder_;

        //- Opt-in limit on the condition number of the scaled point
        //  Vandermonde matrix of a stencil (<= 0: no check). A face or cell
        //  stencil whose matrix exceeds the limit takes the next-nearest
        //  candidates (ties included), and the candidate pool grows by
        //  face-graph layers if needed, until the limit is met. Stencils
        //  that already meet it are unchanged. Serial runs only.
        const scalar conditionLimit_;

        //- Opt-in: evaluate the condition check on the weighted matrix
        //  sqrt(W) V with the reconstruction's weight function (null:
        //  unweighted)
        autoPtr<weightFunction> conditionWeightPtr_;

        //- Number of face / cell stencils enlarged by the condition check
        mutable label nFacesExpanded_;
        mutable label nCellsExpanded_;

        //- Marked cells at processor boundary
        mutable autoPtr<boolList> procCellsPtr_;

        //- Face-centred least-squares stencils (global cell IDs)
        mutable autoPtr<CompactListList<label>> facesStencilPtr_;

        //- Cell-centred least-squares stencils assembled from face stencils
        //  (global cell IDs)
        mutable autoPtr<CompactListList<label>> cellsStencilPtr_;

        //- Remote (off-processor) cells referenced by stencils, grouped
        //  per processor
        mutable autoPtr<List<labelList>> remoteCellsPerProcPtr_;

        //- Geometric centres corresponding to remoteCellsPerProc
        mutable autoPtr<List<vectorField>> remoteCentresPerProcPtr_;

        //- Remote cell centres stored in a global cell id map
        mutable autoPtr<Map<vector>> remoteCentresMapPtr_;

        //- Remote cell location in remoteCellsPerProc mapped to global index
        //  First value in list is proc ID and second value represents index
        mutable autoPtr<Map<FixedList<label, 2>>> remoteCellLocationPtr_;

    // Private Member Functions

        //- Disallow default bitwise copy construct
        leastSquaresStencil(const leastSquaresStencil&) = delete;

        //- Disallow default bitwise assignment
        void operator=(const leastSquaresStencil&) = delete;

        //- Calculate axis-aligned bounding box for owned cells
        treeBoundBox calcOwnedCellsBox() const;

        //- Calculate axis-aligned bounding box for owned faces
        treeBoundBox calcOwnedFacesBox() const;

        //- Get average depth of first-halo cells for each processors
        List<scalar> calcFirstHaloDepth() const;

        //- Mark cells at processor boundary
        void calcProcessorCells() const;

        //- Check processor overlap between bounding box for remote processors
        /// cells and bounding box for local processor faces
        labelList checkProcessorOverlap
        (
            const List<treeBoundBox>& allOwnedCellsBox,
            const List<treeBoundBox>& allOwnedFacesBox
        ) const;

        //- Get remote cells candidates for stencil construction
        List<labelList> remoteCandidates
        (
            const treeBoundBox& ownedFacesBox,
            const labelList& procToQuery
        ) const;

        //- Get cell centre for remote candidates
        List<vectorField> remoteCandidatesCellCentres
        (
            const List<labelList>& remoteCandidates,
            const labelList& procToQuery
        ) const;

        //- Build face stencil
        labelList buildFacesStencil
        (
             const label faceI,
             const List<labelList>& remoteCells,
             const List<vectorField>& remoteCellsCentres,
             const scalar relTol = 1e-8,
             const scalar overSampleFactor = 1.5,
             const scalar searchExpansionFactor = 1.3
        ) const;

        //- Filter unused cells and store cells IDs and their cell centres
        void filterUnusedCandidates
        (
            const List<labelList>& remoteCellsPerProc,
            const List<vectorField>& remoteCellsCentresPerProc
        ) const;

        //- Calculate faces stencil
        void calcFacesStencil() const;

        //- Calculate cells stencil
        void calcCellsStencil(const scalar relTol = 1e-8) const;

        //- Condition number of the scaled point Vandermonde matrix of the
        //  degree-polynomialOrder_ Taylor basis (dx/h)^a (dy/h)^b .../(a!b!...)
        //  at the centres of the first nCells local cells, about x0;
        //  h = 2 max|dx|. withSelf adds the expansion point itself (unit
        //  weight). With conditionWeightPtr_ set, row i is scaled by
        //  sqrt(w(|dx_i|, max|dx|)).
        scalar vandermondeCondition
        (
            const point& x0,
            const labelUList& localCells,
            const label nCells,
            const bool withSelf
        ) const;

public:

    TypeName("leastSquaresStencil");

    // Constructors
    leastSquaresStencil
    (
        const fvMesh& mesh,
        const scalar haloDepthScale,
        const label N,
        const label Nc,
        const label polynomialOrder = 0,
        const scalar conditionLimit = 0,
        const dictionary* conditionWeightDict = nullptr
    );

    // Destructor
    virtual ~leastSquaresStencil() = default;

    // Member Functions

        //- Stencil size for faces
        label faceNn() const
        {
            return N_;
        }

        //- Stencil size for cells
        label cellNn() const
        {
            return Nc_;
        }

        //- Return overall cell stencil size using cell faces stencils
        tmp<labelField> cellFacesStencilSize() const;

        //- Marked cells at processor boundary
        const boolList& procCells() const;

        //- Returns face stencils (global indexing)
        const CompactListList<label>& facesStencil() const;

        //- Returns cell stencils (global indexing)
        const CompactListList<label>& cellsStencil() const;

        //- Return remote cells per processor written in global indexing
        const List<labelList>& remoteCellsPerProc() const;

        //- Return remote cell centres per processor, same order as remoteCells
        const List<vectorField>& remoteCentresPerProc() const;

        //- Return remote cell centres as a map keyed by global cell ID
        const Map<vector>& remoteCentresMap() const;

        //- Return const reference to globalCells
        const globalIndex& globalCells() const;

        //- Return map from remote global cell ID to {procI, index}
        const Map<FixedList<label, 2>>& remoteCellLocation() const;

        //- Clear all data, call after mesh topology change
        void clear() const;

    // Data exchange

        //- Return remote field values per processor
        template<class Type>
        List<Field<Type>> remoteFieldPerProc(const UList<Type>& fld) const;

        //- Return remote field values as a map keyed by global cell ID
        //  Same as remoteCentresMap but cell centres are already exchanged
        //  during stencil building.
        template<class Type> Map<Type>
        remoteFieldMap(const UList<Type>& fld) const;
};

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#ifdef NoRepository
    #include "leastSquaresStencilTemplates.C"
#endif

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif
