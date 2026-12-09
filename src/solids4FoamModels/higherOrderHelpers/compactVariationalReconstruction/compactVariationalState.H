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
    Foam::compactVariationalState

Description
    The extra unknowns that the compact variational reconstruction adds to
    each cell, and everything a solid model needs to do with them.

    With moving least squares or k-exact least squares the only unknowns are
    the cell values of D (and p in the mixed formulation): the polynomial in
    each cell is rebuilt from the neighbouring cell values every time it is
    needed. The compact variational scheme is different. The polynomial
    coefficients of every cell are unknowns of the nonlinear system, solved
    together with D, and they are fixed by "stationarity rows": the gradient
    of the face-jump functional of compactVariationalReconstruction must be
    zero. The PETSc cell block therefore looks like

        [Dx Dy | a1x a1y ... aKx aKy | b1 ... bKp | p]
         field 0-1   2 ... 2K+1        pressure     last field
                                       coefficients
                                       (optional)

    where a are the displacement coefficients and b the optional pressure
    coefficients (mixed formulation with a compact pressure reconstruction).

    This class owns a and b and:
    - defines the block layout (blockSize, offsets);
    - copies a and b between the PETSc vectors and OpenFOAM fields;
    - evaluates the cell and face displacement gradients from a;
    - assembles the stationarity rows of a and b (the "reconstruction
      residual") and scales them like the momentum rows;
    - inserts the exact Hessians of the functional into the approximate
      Jacobian used to build the preconditioner;
    - optionally owns the compactMixedPreconditioner.

    Row scaling: all compact rows are divided by the force scale
    F_ref = E_ref*U_ref, with E_ref the mean implicit stiffness and U_ref a
    user length scale (compactVariationalURef, default 1). The
    reconstruction rows are multiplied by E_ref first so that they have the
    same size as a momentum row. Scaling changes the conditioning of the
    linear solves, not the converged solution.

    Dictionary entries (solidModel coefficients):
        compactVariationalURef      U_ref (default 1)
        reportCompactResidualNorms  print the block residual norms (false)
        pressureTractionBoundary    beta of the traction-boundary term of the
                                    pressure reconstruction (default 0, off)
        compactPreconditioner { variant diag|lower|upper|full; }  optional

    Currently 2-D and serial, static (no predictor), with the low-order
    preconditioning matrix (highOrderJacobian false).

    Used by linGeomTotalDispSolid.

SourceFiles
    compactVariationalState.C

\*---------------------------------------------------------------------------*/

#ifndef compactVariationalState_H
#define compactVariationalState_H

#include "solidModel.H"
#include "compactVariationalReconstruction.H"
#include "foamPetscSnesHelper.H"
#ifdef USE_PETSC
    #include "compactMixedPreconditioner.H"
#endif

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

/*---------------------------------------------------------------------------*\
                   Class compactVariationalState Declaration
\*---------------------------------------------------------------------------*/

class compactVariationalState
{
    // Private data

        //- The solid model whose D (and p) the coefficients belong to
        const solidModel& solid_;

        //- PETSc helper of the solid model: vector/matrix insertion
        const foamPetscSnesHelper& petsc_;

        //- Mixed formulation: the pressure is an unknown
        const bool solvePressure_;

        //- Mixed formulation with a compact pressure reconstruction: the
        //  pressure coefficients b are unknowns too. Otherwise the face
        //  pressure is the linear interpolation of the cell values
        const bool compactPressure_;

        //- Displacement coefficients a: one vector field per polynomial
        //  coefficient (5 for degree 2, 9 for degree 3)
        List<vectorField> displacementCoeffs_;

        //- Pressure coefficients b; empty unless compactPressure_
        List<scalarField> pressureCoeffs_;

        //- Stiffness scale E_ref: volume-free mean of the implicit stiffness
        const scalar ERef_;

        //- Displacement scale U_ref (compactVariationalURef)
        const scalar URef_;

        //- Force scale F_ref = E_ref*U_ref used for every compact row
        const scalar FRef_;

        //- Weight beta of the pressure-reconstruction traction-boundary term
        //  (pressureTractionBoundary, default 0 = off)
        const scalar pressureTractionBoundary_;

        //- Print the momentum and reconstruction residual norms
        const Switch reportResidualNorms_;

        //- Number of PETSc unknowns per cell
        const label blockSize_;

#ifdef USE_PETSC
        //- Optional block preconditioner of the compact state
        autoPtr<compactMixedPreconditioner> preconditionerPtr_;
#endif


    // Private Member Functions

        //- True if highOrderCoeffs.pressure selects a compact pressure
        //  reconstruction (only allowed in the mixed formulation)
        static bool selectCompactPressure
        (
            const solidModel& solid,
            const bool solvePressure
        );

        //- Number of unknowns per cell for the layout above
        label calcBlockSize() const;

        //- Print the layout and the quadrature rules in use
        void writeInfo() const;

#ifdef USE_PETSC
        //- Insert the exact Hessian of the face-jump functional of one
        //  reconstruction (the Jacobian of its stationarity rows) into the
        //  diagonal coefficient block starting at firstOffset, with
        //  nComponents scalars per coefficient. Boundary faces contribute
        //  only if prescribedBoundaryValues
        label insertCoefficientHessian
        (
            Mat jac,
            const compactVariationalReconstruction& reconstruction,
            const label firstOffset,
            const label nComponents,
            const scalar rowScale,
            const bool prescribedBoundaryValues
        ) const;
#endif

        //- Add the traction-boundary term of the pressure functional to the
        //  unscaled pressure stationarity rows (see pressureTractionBoundary)
        void addPressureTractionBoundaryTerm
        (
            const scalarField& pCellAverages,
            List<scalarField>& result
        ) const;

        //- Disallow default bitwise copy construct
        compactVariationalState(const compactVariationalState&);

        //- Disallow default bitwise assignment
        void operator=(const compactVariationalState&);


public:

    //- Runtime type information
    TypeName("compactVariationalState");


    // Constructors

        //- Construct for a solid model; impK is its implicit stiffness
        compactVariationalState
        (
            const solidModel& solid,
            const foamPetscSnesHelper& petsc,
            const volScalarField& impK,
            const bool solvePressure
        );


    // Selectors

        //- True if the displacement reconstruction is compact variational,
        //  i.e. if a solid model needs this state at all
        static bool active(const solidModel& solid);


    //- Destructor
    virtual ~compactVariationalState() = default;


    // Member Functions

        // Layout and access

            //- Number of PETSc unknowns per cell
            label blockSize() const
            {
                return blockSize_;
            }

            //- Block index of the first pressure coefficient b1
            label pressureCoeffOffset() const
            {
                return 2*(displacementCoeffs_.size() + 1);
            }

            //- True if the pressure has its own compact coefficients
            bool compactPressure() const
            {
                return compactPressure_;
            }

            //- The displacement reconstruction
            const compactVariationalReconstruction&
            displacementReconstruction() const;

            //- The pressure reconstruction (compactPressure() only)
            const compactVariationalReconstruction&
            pressureReconstruction() const;

            //- Displacement coefficients a
            const List<vectorField>& displacementCoeffs() const
            {
                return displacementCoeffs_;
            }

            //- Pressure coefficients b
            const List<scalarField>& pressureCoeffs() const
            {
                return pressureCoeffs_;
            }

            //- Scale of the momentum rows, 1/F_ref
            scalar momentumRowScale() const
            {
                return 1.0/FRef_;
            }

            //- Scale of the pressure rows, E_ref/F_ref
            scalar pressureRowScale() const
            {
                return ERef_/FRef_;
            }


        // Evaluation

            //- Cell-centre displacement gradient from the cell polynomials
            void cellGradients(tensorField& gradD) const;

            //- Displacement gradient at the mechanics face quadrature
            //  points, from the polynomial of the owner/neighbour cells
            void faceGradients(CompactListList<tensor>& gradDQuad) const;

            //- Exact cell average of div(D) of each cell polynomial: the
            //  volumetric strain of the mixed pressure equation
            tmp<scalarField> cellAverageDivergence() const;

            //- Value of the pressure polynomial of a cell at a point
            scalar pressureValue
            (
                const scalarField& pCellAverages,
                const label cellI,
                const point& x
            ) const;


#ifdef USE_PETSC
        // PETSc vectors

            //- Copy a and b from the PETSc solution vector. b is stored
            //  divided by pressureUnknownScale, like the pressure itself
            void extract(const Vec x, const scalar pressureUnknownScale);

            //- Copy D, a, p and b into the PETSc solution vector (the
            //  initial guess)
            void insert
            (
                Vec x,
                const volVectorField& D,
                const volScalarField* pPtr,
                const scalar pressureUnknownScale
            ) const;

            //- Scale the momentum residual by 1/F_ref and add the
            //  displacement stationarity rows to f
            void addDisplacementRows
            (
                vectorField& momentumResidual,
                const volVectorField& D,
                Vec f
            ) const;

            //- Add the pressure stationarity rows (with the optional
            //  traction-boundary term) to f
            void addPressureRows(const scalarField& pCellAverages, Vec f) const;


        // Approximate Jacobian (preconditioning matrix)

            //- Momentum block: scalar Laplacian of impKf plus the inertia
            //  terms, scaled by 1/F_ref
            void insertMomentumJacobian
            (
                Mat jac,
                volVectorField& D,
                const surfaceScalarField& impKf
            ) const;

            //- Exact Hessian of the pressure functional in the b block
            label insertPressureCoeffJacobian
            (
                Mat jac,
                const scalar pressureUnknownScale
            ) const;

            //- Exact Hessian of the displacement functional in the a block
            label insertDisplacementCoeffJacobian(Mat jac) const;


        // Preconditioner

            //- The block preconditioner, if one was selected
            compactMixedPreconditioner* preconditioner()
            {
                return preconditionerPtr_.get();
            }
#endif
};


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
