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
    Foam::mixedPressureEquation

Description
    The pressure side of the mixed displacement-pressure formulation
    (solvePressure yes), for low-order and high-order displacement
    reconstructions.

    The mixed formulation solves for D and p together. The momentum equation
    uses the stress dev(sigma(D)) - p I, and every cell has one pressure
    equation, written per unit volume as

        -p/kappa + stabilisation - div(D) = 0

    and multiplied by the cell volume (extensive form). This class owns
    everything about p that is not plain momentum balance:

    - the face pressure used in the momentum flux: the linear interpolation
      of the cell values (low order), or the trace of the pressure
      reconstruction at each face quadrature point (high order, see
      replaceVolumetricStress);
    - the volumetric strain div(D) of each cell, which depends on what the
      displacement unknown means: a centroid value (moving least squares) or
      a cell average (k-exact, compact variational), see volumetricStrain;
    - the pressure-equation residual, including the optional penalties
      (pressure-defect stabilisation, projection-defect penalty), the
      optional mean-zero gauge and the row scaling;
    - the approximate Jacobian blocks of p used for the preconditioner;
    - the algebraic scaling of the pressure unknown (p = scale*pHat).

    Dictionary entries (solidModel coefficients), all optional:
        mixedImplicitStiffness   fourThirdsMu (default) | twoMu
        scaleMixedPetScFields    store p/pressureUnknownScale (false)
        pressureUnknownScale     twoMu (default) | user | scalar | none
        pressureUnknownScaleValue  value for user | scalar
        pressureScaleFactor      pressure-row scale (1)
        pressureScaleByTwoMu     also scale the pressure rows by 2 mu (false)
        pressureGauge            none (default) | meanZero
        pressureGradientJacobian leastSquares (default) | Gauss
        zeroPressureStabilisationBoundaryFlux  (false)
        pressureDefectStabilisation  gamma of the compact pressure-defect
                                     penalty (0 = off)
        pressureProjectionDefect     gamma of the projection-defect penalty
                                     (0 = off)
        pressureProjectionDefectCoeffs { ... } see pressureProjectionDefect

    None of the scaling entries changes the converged solution; the gauge and
    the two penalties do (by design, at the order of the discretisation
    error for the penalties).

    Used by linGeomTotalDispSolid.

SourceFiles
    mixedPressureEquation.C

\*---------------------------------------------------------------------------*/

#ifndef mixedPressureEquation_H
#define mixedPressureEquation_H

#include "solidModel.H"
#include "foamPetscSnesHelper.H"
#include "pressureProjectionDefect.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

// Forward declarations
class compactVariationalState;
class stabilisationModel;

/*---------------------------------------------------------------------------*\
                    Class mixedPressureEquation Declaration
\*---------------------------------------------------------------------------*/

class mixedPressureEquation
{
public:

    // Public enumerations

        //- Where the face pressure in the momentum flux comes from
        enum class facePressureType
        {
            linear,          //- linear interpolation of the cell values
            leastSquares,    //- trace of the MLS/k-exact reconstruction
            compact          //- trace of the compact pressure polynomial
        };


private:

    // Private data

        //- The solid model that owns D and p
        const solidModel& solid_;

        //- PETSc helper of the solid model
        const foamPetscSnesHelper& petsc_;

        //- Compact variational state (null for the other schemes)
        const compactVariationalState* compactPtr_;

        //- Block index of p in the PETSc cell block (always the last field)
        const label pressureIndex_;

        //- Implicit stiffness on the faces (owned by the solid model)
        const surfaceScalarField& impKf_;

        //- 1/kappa, kappa the bulk modulus (owned by the solid model)
        const volScalarField& rKappa_;

        //- Face pressure in the momentum flux
        const facePressureType facePressure_;

        //- Algebraic scaling of the pressure unknown and rows
        const Switch scaleMixedPetScFields_;
        const word pressureUnknownScaleType_;
        scalar pressureUnknownScale_;
        const scalar pressureScaleFactor_;
        const Switch pressureScaleByTwoMu_;

        //- Volume average of 2*mu: the reference stiffness of the penalties
        //  and of the gauge
        scalar twoMuRef_;

        //- Scale of the pressure rows (low order and least squares only)
        scalar pressureEqnScale_;

        //- Optional gauge for problems where only -p/kappa fixes the mean
        //  pressure (displacement prescribed on the whole boundary)
        const word pressureGauge_;

        //- Approximate Jacobian of -grad(p) in the momentum rows
        const word pressureGradientJacobian_;

        //- Remove the pressure-stabilisation flux on boundary faces where p
        //  is not prescribed (high-order schemes only)
        const Switch zeroPressureStabBoundaryFlux_;

        //- gamma of the compact pressure-defect stabilisation
        const scalar pressureDefectStabilisation_;

        //- gamma of the projection-defect penalty
        const scalar pressureProjectionDefect_;

        //- The projection-defect operator, built on first use
        mutable autoPtr<pressureProjectionDefect> projectionDefectPtr_;


    // Private Member Functions

        //- Select the face pressure type from the dictionary
        static facePressureType selectFacePressure
        (
            const solidModel& solid,
            const compactVariationalState* compactPtr
        );

        //- Check the options and compute twoMuRef, pressureEqnScale and the
        //  pressure unknown scale
        void setScaling();

        //- Value at a point of the pressure reconstruction of one cell
        scalar reconstructedPressure
        (
            const volScalarField& p,
            const label cellI,
            const point& x
        ) const;

        //- Cell average of div(D) of each cell's own least-squares
        //  polynomial, by face quadrature (k-exact, degree >= 3)
        tmp<scalarField> leastSquaresMeanDivergence
        (
            const volVectorField& D
        ) const;

        //- The projection-defect operator (built on first use)
        const pressureProjectionDefect& projectionDefect() const;

        //- Disallow default bitwise copy construct
        mixedPressureEquation(const mixedPressureEquation&);

        //- Disallow default bitwise assignment
        void operator=(const mixedPressureEquation&);


public:

    //- Runtime type information
    TypeName("mixedPressureEquation");


    // Constructors

        //- Construct for a solid model. pressureIndex is the block index
        //  of p, compactPtr the compact state (or nullptr), impKf the face
        //  implicit stiffness and rKappa = 1/kappa of the solid model
        mixedPressureEquation
        (
            const solidModel& solid,
            const foamPetscSnesHelper& petsc,
            const compactVariationalState* compactPtr,
            const label pressureIndex,
            const surfaceScalarField& impKf,
            const volScalarField& rKappa
        );


    //- Destructor
    virtual ~mixedPressureEquation() = default;


    // Static functions

        //- Factor c of the mixed implicit stiffness impK = c*mu:
        //  4/3 (fourThirdsMu, the scalar-Laplacian surrogate of
        //  div(dev(sigma))) or 2 (twoMu)
        static scalar implicitStiffnessFactor(const dictionary& dict);


    // Member Functions

        // Access

            //- p = pressureUnknownScale*pHat, pHat the PETSc unknown
            scalar pressureUnknownScale() const
            {
                return pressureUnknownScale_;
            }

            //- Scale of the pressure rows outside the compact scheme
            scalar pressureEqnScale() const
            {
                return pressureEqnScale_;
            }


        // Fields

            //- Overwrite the non-fixed boundary values of p with the trace of
            //  the pressure reconstruction (no-op for a linear face pressure)
            void setBoundaryValues(volScalarField& p) const;

            //- Replace the volumetric part of the stress at the face
            //  quadrature points by the pressure:
            //  sigmaQuad = dev(sigmaQuad) - pQuad*I
            void replaceVolumetricStress
            (
                const volScalarField& p,
                CompactListList<symmTensor>& sigmaQuad
            ) const;

            //- Volumetric strain div(D) of each cell, consistent with what
            //  the displacement unknown represents
            tmp<scalarField> volumetricStrain
            (
                const volVectorField& D,
                const volTensorField& gradD
            ) const;

            //- Update rAUf, the face-interpolated reciprocal of the diagonal
            //  of the approximate momentum matrix: the pressure-stabilisation
            //  coefficient (solid analogue of rAUf in pressure-velocity
            //  coupling)
            void updateRAUf(surfaceScalarField& rAUf, volVectorField& D) const;

            //- Extensive pressure-equation residual (one value per cell)
            tmp<scalarField> residual
            (
                const volScalarField& p,
                const volVectorField& D,
                const volTensorField& gradD,
                const stabilisationModel& pressureStabilisation,
                const surfaceScalarField& rAUf
            ) const;


#ifdef USE_PETSC
        // PETSc

            //- Copy p from the PETSc vector (p = scale*pHat) and correct its
            //  boundary conditions
            void extract(const Vec x, volScalarField& p) const;

            //- Copy p into the PETSc vector
            void insert(const volScalarField& p, Vec x) const;

            //- Insert the approximate pressure blocks at the state x: the
            //  pressure diagonal block, div(D) in the pressure rows and
            //  -grad(p) in the momentum rows. Updates p and rAUf
            void insertJacobian
            (
                Mat jac,
                const Vec x,
                volScalarField& p,
                volVectorField& D,
                const stabilisationModel& pressureStabilisation,
                surfaceScalarField& rAUf,
                const scalar momentumRowScale,
                const scalar pressureRowScale
            ) const;
#endif
};


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
