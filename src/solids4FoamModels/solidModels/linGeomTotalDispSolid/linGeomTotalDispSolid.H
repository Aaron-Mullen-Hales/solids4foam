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
    linGeomTotalDispSolid

Description
    Mathematical model where linear geometry is assumed i.e. small strains and
    small rotations are assumed, and the total displacement is the primary
    unknown.

    The stress is calculated by the run-time selectable mechanical law.

Author
    Philip Cardiff, UCD.

SourceFiles
    linGeomTotalDispSolid.C

\*---------------------------------------------------------------------------*/

#ifndef linGeomTotalDispSolid_H
#define linGeomTotalDispSolid_H

#include "solidModel.H"
#include "volFields.H"
#include "surfaceFields.H"
#include "pointFields.H"
#include "uniformDimensionedFields.H"
#include "foamPetscSnesHelper.H"
#include "hofvc.H"
#include "compactVariationalReconstruction.H"
#include "compactMixedPreconditioner.H"
#include "pressureProjectionDefect.H"


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace solidModels
{

/*---------------------------------------------------------------------------*\
                        Class linGeomTotalDispSolid Declaration
\*---------------------------------------------------------------------------*/

class linGeomTotalDispSolid
:
    public solidModel,
    public foamPetscSnesHelper
{
    // Private data

        //- Mixed formulation: implicit stiffness factor c in impK = c*mu,
        //  keyword mixedImplicitStiffness: fourThirdsMu (default, c = 4/3,
        //  the deviatoric scalar-Laplacian surrogate) or twoMu (c = 2, the
        //  value of the mixed paper branch fix-solid-pressure). impK enters
        //  the momentum stabilisation and rAUf, hence the discrete solution
        //  Declared before impK_: members are initialised in declaration
        //  order and impK_ reads it
        const word mixedImplicitStiffness_;

        //- Implicit stiffness; coefficient of the Laplacian term
        //  The value of this term only affects convergence and not the answer
        //  In the case of Hookean elasticity, (2*mu + lambda) is the optimum
        const volScalarField impK_;

        //- Implicit stiffness surface field
        surfaceScalarField impKf_;

        //- Reciprocal of impK
        //  We divide by impK every time tractionBoundarySnGrad is called so we
        //  will store the reciprocal for effficiency
        const volScalarField rImpK_;

        //- Reciprocal of the bulk modulus
        //  Used in the pressure Jacobian when solvePressure is enabled
        const volScalarField rKappa_;

        //- Acceleration field
        //  Only used by the explicit solution scheme
        volVectorField A_;

        //- Predict new time-step fields using the velocity field
        const Switch predictor_;

        //- Use the monolithic compact variational displacement state
        const bool compactVariational_;

        //- Vector coefficient fields of the algebraic displacement state:
        //  five for p=2 and nine for p=3
        List<vectorField> compactCoefficients_;

        //- The pressure also carries a compact variational reconstruction
        //  state. Requires solvePressure and a compactVariational entry in
        //  highOrderCoeffs.pressure; otherwise the mixed compact formulation
        //  keeps the low-order (linearly interpolated) face pressure
        const bool compactPressure_;

        //- Mixed formulation with a least-squares type (k-exact, moving
        //  least squares) displacement reconstruction and a
        //  highOrderCoeffs.pressure entry: the face pressure is evaluated
        //  from the pressure reconstruction
        const bool lsPressure_;

        //- Scalar coefficient fields of the algebraic pressure state; empty
        //  unless compactPressure_ is true
        List<scalarField> compactPressureCoefficients_;

        //- Fixed reconstruction-to-mechanics stiffness scale
        const scalar compactERef_;

        //- Fixed characteristic displacement scale
        const scalar compactURef_;

        //- Fixed force scale used for all compact residual blocks
        const scalar compactFRef_;

        //- High-order mixed formulations only: drop the pressure-stabilisation
        //  flux on boundary faces where p is not prescribed. Default false,
        //  which keeps the existing low-order boundary treatment
        const Switch zeroPressureStabBoundaryFlux_;

        //- Print mechanics and reconstruction block norms
        const Switch reportCompactResidualNorms_;

        //- Mixed formulation algebraic scaling (ported from the mixed paper
        //  branch; no effect on the converged solution):
        //  scaleMixedPetScFields (default false here, true in the paper
        //  branch) stores the pressure unknown as pHat = p/pressureUnknownScale
        //  (twoMu | user | scalar | none); pressureScaleByTwoMu (default false
        //  here, true there) and pressureScaleFactor (default 1) scale the
        //  pressure-equation rows of the low-order and least-squares paths
        const Switch scaleMixedPetScFields_;
        const word pressureUnknownScaleType_;
        scalar pressureUnknownScale_;
        const scalar pressureScaleFactor_;
        const Switch pressureScaleByTwoMu_;
        scalar twoMuRef_;
        scalar pressureEqnScale_;

        //- Optional pressure gauge for problems whose boundary conditions
        //  leave the mean pressure determined only by the -p/kappa term
        //  (displacement prescribed on the whole boundary): pressureGauge
        //  none (default) | meanZero adds V_P*mean(p)/(2 mu_ref) to every
        //  pressure equation, which lifts the constant-pressure mode from
        //  V/kappa to about V/(2 mu) and drives mean(p) towards zero
        const word pressureGauge_;

        //- Approximate Jacobian of the -grad(p) term in the momentum rows:
        //  leastSquares (default, the least-squares gradient stencil) or
        //  Gauss (the face-interpolation stencil that the residual's
        //  div(p I) actually uses; the paper branch's choice)
        const word pressureGradientJacobian_;

        //- Coefficient gamma of the optional pressure-defect stabilisation
        //  of the compact mixed formulation (default 0 = off). Adds
        //      -(gamma/(2 mu_ref)) dJ_p/dp_P
        //  to the extensive pressure equation, J_p the compact pressure-
        //  reconstruction functional with face weights w_q d (requires
        //  highOrderCoeffs.pressure.functionalLengthPower 1). After the
        //  pressure coefficients are eliminated the term is
        //  -(gamma/(2 mu_ref)) S_J p with S_J the positive semi-definite
        //  Schur complement of the functional Hessian: conservative, no
        //  boundary closure, zero on global polynomials of the
        //  reconstruction degree, mass-scaled (h-independent strength)
        const scalar pressureDefectStabilisation_;

        //- Coefficient gamma of the optional polynomial-preserving
        //  projection-defect penalty (default 0 = off; any mixed
        //  formulation, 2-D, serial). Adds
        //      -(gamma/(2 mu_ref)) (R^T V R p)_P
        //  to the extensive pressure equation, R the defect of every cell
        //  pressure against a degree-k least-squares prediction from a patch
        //  of nearby cells (see pressureProjectionDefect). Settings in the
        //  optional sub-dictionary pressureProjectionDefectCoeffs: order
        //  (default: highOrderCoeffs.pressure.polynomialOrder, else 1), kind
        //  point|average (default: point for moving least squares and low
        //  order, average otherwise), ratio (default 2), rows all|boundary,
        //  patchCells all|interior
        const scalar pressureProjectionDefect_;

        //- Weight beta of the optional pressure-reconstruction traction-
        //  boundary term (default 0 = off; compact variational mixed
        //  formulation with a compact pressure reconstruction). On every
        //  solidTraction face f of cell P it adds to the pressure
        //  reconstruction (b) rows, before the 1/F_ref row scaling, the
        //  boundary term of the pressure functional
        //      beta sum_q w_q d_f [p_P(x_q) - 2 mu n.dev(eps(u_P)).n
        //                          + n.t(x_q)] phi_k(x_q),
        //  d_f = 2 |(x_f - x_P).n| and w_q the mechanics face quadrature
        //  (the traction data points). The bracket vanishes for every exact
        //  (u, p) pair whose cell polynomials reproduce the solution, so the
        //  term keeps polynomial reproduction; it changes neither the
        //  momentum nor the pressure rows (prescribed total traction and
        //  finite-volume conservation are unchanged). beta is dimensionless
        //  relative to an internal face of the functional. Residual only:
        //  the compactPreconditioner does not include it
        const scalar pressureTractionBoundary_;

        //- The projection-defect operator, built on first use
        mutable autoPtr<pressureProjectionDefect> projectionDefectPtr_;

#ifdef USE_PETSC
        //- Optional block preconditioner of the compact state, selected by
        //  compactPreconditioner { variant diag|lower|upper|full; } and used
        //  with -pc_type physics (see compactMixedPreconditioner)
        autoPtr<compactMixedPreconditioner> compactPreconditionerPtr_;
#endif

        //- Number of unknowns per cell, used by PETSc SNES solver
        const label blockSize_;

        //- Field to provide fvOptions with the correct dimensions
        volScalarField ds_;

    // Private Member Functions

        //- Predict the fields for the next time-step based on the
        //  previous time-steps
        void predict();

        //- Return the selected compact variational reconstruction
        const compactVariationalReconstruction& compactReconstruction() const;

        //- Return the compact variational reconstruction of the pressure
        const compactVariationalReconstruction&
        compactPressureReconstruction() const;

        //- Return the projection-defect operator (built on first use)
        const pressureProjectionDefect& projectionDefect() const;

        //- True if the dictionary selects a compact variational pressure
        //  reconstruction for the mixed compact formulation
        bool selectCompactPressure() const;

        //- Number of unknowns per cell
        label calcBlockSize() const;

        //- Block offset of the first compact pressure coefficient
        label compactPressureOffset() const;

        //- Replace the volumetric part of the stress at the mechanics face
        //  quadrature points by the pressure unknown:
        //  sigmaQuad = dev(sigmaQuad) - pQuad*I
        void applyQuadraturePressure
        (
            const volScalarField& p,
            CompactListList<symmTensor>& sigmaQuad
        ) const;

        //- Copy the pressure unknown from x into p (p = scale*pHat) and the
        //  compact pressure coefficients, if any; correct the BCs of p
        void extractPressure(const Vec x, volScalarField& p);

        //- Compute the mixed-formulation scaling constants
        void setPressureScaling();

        //- Value at a point of the pressure reconstruction of one cell
        scalar reconstructedPressure
        (
            const volScalarField& p,
            const label cellI,
            const point& x
        ) const;

        //- Cell average of the divergence of the cell's own displacement
        //  reconstruction polynomial, by face quadrature (least-squares
        //  reconstructions that store cell averages)
        tmp<scalarField> cellPolynomialMeanDivergence
        (
            const volVectorField& D
        ) const;

        //- Overwrite the non-fixed boundary values of p with the trace of
        //  the pressure reconstruction; no-op for a low-order face pressure
        void setReconstructedPressureBoundaryValues(volScalarField& p) const;

        //- Add the pressure-reconstruction traction-boundary term (see
        //  pressureTractionBoundary_) to the unscaled pressure
        //  reconstruction residual
        void addPressureTractionBoundaryTerm
        (
            const scalarField& pCellAverages,
            List<scalarField>& result
        ) const;

#ifdef USE_PETSC
        //- Copy compact coefficient state from a PETSc solution vector
        void extractCompactCoefficients(const Vec x);

        //- Insert the exact scaled Hessian A_rec of the Wang functional of
        //  one reconstruction in the diagonal block that starts at
        //  firstOffset and holds nComponents scalars per coefficient.
        //  Boundary terms are included only if prescribedBoundaryValues
        label insertCompactCoefficientJacobian
        (
            Mat jac,
            const compactVariationalReconstruction& reconstruction,
            const label firstOffset,
            const label nComponents,
            const scalar rowScale,
            const bool prescribedBoundaryValues
        ) const;

        //- Insert the approximate displacement-pressure blocks of the mixed
        //  formulation: pressure diagonal block, div(D) in the pressure
        //  rows and -grad(p) in the momentum rows. The row scales are 1
        //  except for the compact variational state
        label insertPressureJacobian
        (
            Mat jac,
            const Vec x,
            const scalar momentumRowScale,
            const scalar pressureRowScale
        );
#endif

        //- Enforce traction boundary conditions on the provided traction field
        void enforceTractionBoundaries
        (
            surfaceVectorField& traction,
            const volVectorField& D,      // displacement field
            const surfaceVectorField& n   // unit normals field
        ) const;

        //- Evolve the solid solver using the segregated implicit approach
        bool evolveImplicitSegregated();

        //- Evolve the solid solver using the PETSc nonlinear solver (SNES)
        //  A compact approximate Jacobian (same one as used by the segregated
        //  approach) is provided to PETSc. A Jacobian-free Krylov-Newton method
        //  works well with this approach
        bool evolveSnes();

        //- Evolve the solid solver using the explicit approach
        bool evolveExplicit();

        //- Disallow default bitwise copy construct
        linGeomTotalDispSolid(const linGeomTotalDispSolid&);

        //- Disallow default bitwise assignment
        void operator=(const linGeomTotalDispSolid&);


protected:

    // Protected member functions

        //- Return nonlinear geometry enumerator
        virtual nonLinearGeometry::nonLinearType nonLinGeom() const
        {
            return nonLinearGeometry::LINEAR_GEOMETRY;
        }


public:

    //- Runtime type information
    TypeName("linearGeometryTotalDisplacement");

    // Constructors

        //- Construct from components
        linGeomTotalDispSolid
        (
            Time& runTime,
            const word& region = dynamicFvMesh::defaultRegion
        );

    // Destructor

        virtual ~linGeomTotalDispSolid()
        {}


    // Member Functions

        // Access

            //- Each solidModel must indicate whether D or DD is the primary
            //  solution variable
            virtual volVectorField& solutionD()
            {
                // This model solves for D
                return D();
            }


        // Edit

            //- Update the size of the time-step
            virtual void setDeltaT(Time& runTime);

            //- Evolve the solid solver and solve the mathematical model
            virtual bool evolve();

#ifdef USE_PETSC
            //- Initialise the Jacobian matrix
            //  This procedure should set the size and non-zero structure of
            //  the matrix
            virtual label initialiseJacobian(Mat& jac);

            //- Initialise the solution vector
            //  This procedure should set the size of the solution vector
            virtual label initialiseSolution(Vec& x);

            //- Calculate the residual (PETSc array) given the solution (PETSc
            //  array) vector
            virtual label formResidual
            (
                Vec f,         // Residual
                const Vec x    // Solution
            );

            //- Form the Jacobian of the governing equation
            virtual label formJacobian
            (
                Mat jac,       // Jacobian
                const Vec x    // Solution
            );

            //- Apply a physics-based preconditioner
            virtual label precondition
            (
                Vec y,         // Output: y = M^{-1} x
                const Vec x    // Input: vector to be preconditioned
            );

            //- Physics preconditioner with PC access: the compact block
            //  preconditioner when selected, else precondition(y, x)
            virtual label preconditionWithPC(PC pc, Vec y, const Vec x);

            //- Set up the compact block preconditioner, when selected
            virtual label setUpPreconditioner(PC pc);
#endif // USE_PETSC

            //- Traction boundary surface normal gradient
            virtual tmp<vectorField> tractionBoundarySnGrad
            (
                const vectorField& traction,
                const scalarField& pressure,
                const fvPatch& patch
            ) const;
};


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace solidModel

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
