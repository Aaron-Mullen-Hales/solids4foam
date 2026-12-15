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

        [D | a1 ... aK | b1 ... bKp | p]
                         pressure     last field
                         coefficients
                         (optional)

    where D and every a_k have one scalar per displacement component: two
    (x, y) on a 2-D mesh with z empty, three on a 3-D mesh. In 2-D this is
    [Dx Dy | a1x a1y ... aKx aKy | b... | p].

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

    Two ways to solve for the coefficients (compactCoefficientSolve):

    - coupled (default, "Compact 1"): a and b are unknowns of the outer
      Newton system as described above.
    - eliminated ("Compact 2"): the outer Newton system keeps only D (and
      p), like moving least squares. Every time the residual is evaluated
      (including the perturbed evaluations of the matrix-free Jacobian and
      line-search trials) a and b are solved for the current cell
      averages, so the stationarity rows hold exactly and the physical
      rows are those of the coupled formulation at the same D and p. The
      rows are affine in the coefficients with fixed matrices, so each
      matrix is factorised once (compactCoefficientSolver) and every
      evaluation costs a few triangular solves:
          a = -A_a^-1 R_a(D, a = 0)                  displacement
          b = -A_b^-1 R_b(p, b = 0, a)                pressure
      The pressure rows depend on a only through the traction-boundary term
      (pressureTractionBoundary), which is why a is solved first. That term
      also adds beta w d_f phi phi^T to A_b on traction patches.

    Row scaling: all compact rows are divided by the force scale
    F_ref = E_ref*U_ref, with E_ref the mean implicit stiffness and U_ref a
    user length scale (compactVariationalURef, default 1). The
    reconstruction rows are multiplied by E_ref first so that they have the
    same size as a momentum row. Scaling changes the conditioning of the
    linear solves, not the converged solution.

    Dictionary entries (solidModel coefficients):
        compactCoefficientSolve     coupled | eliminated (default coupled)
        writeCompactCoefficients    write the coefficient fields DCoeff<k>
                                    and pCoeff<k> (default false); fields
                                    present at the start time are read as
                                    the initial coefficients
        compactVariationalURef      U_ref (default 1)
        reportCompactResidualNorms  print the block residual norms (false)
        pressureTractionBoundary    beta of the traction-boundary term of the
                                    pressure reconstruction (default 0, off)
        compactPreconditioner { variant diag|lower|upper|full; }  optional
        compactMomentumStabilisation
                                    apply the solid model's momentum
                                    stabilisation (stabilisation.momentum,
                                    e.g. alpha with its scaleFactor) to the
                                    compact scheme too (default no). Required
                                    for polynomialOrder 1: with linear cell
                                    polynomials the face gradient, the mean
                                    of the two cell gradients, vanishes for
                                    the odd-even displacement mode, so only
                                    the stabilisation controls it (as in the
                                    standard second-order scheme). From
                                    degree 2 the face-jump functional already
                                    couples neighbouring polynomials and no
                                    stabilisation is needed

    2-D (z empty) or 3-D; serial, static (no predictor), with the low-order
    preconditioning matrix (highOrderJacobian false).

    Used by linGeomTotalDispSolid (small strain, displacement-only or mixed)
    and nonLinGeomTotalLagTotalDispSolid (finite strain, total Lagrangian,
    displacement-only). The state depends only on the reconstruction, not
    on the material or the kinematics: the solid model turns the gradients
    it returns into stresses and momentum rows.

SourceFiles
    compactVariationalState.C

\*---------------------------------------------------------------------------*/

#ifndef compactVariationalState_H
#define compactVariationalState_H

#include "solidModel.H"
#include "compactVariationalReconstruction.H"
#include "foamPetscSnesHelper.H"
#include "compactCoefficientSolver.H"
#include "volFields.H"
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

        //- Number of displacement components solved for: 2 (2-D, z
        //  empty) or 3
        const label nComponents_;

        //- The displacement components solved for: (0 1) or (0 1 2)
        const labelList components_;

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

        //- Coefficients eliminated from the outer system (Compact 2)
        const bool eliminate_;

        //- Apply the solid model's momentum stabilisation to the compact
        //  scheme (compactMomentumStabilisation; required for degree 1)
        const Switch momentumStabilisation_;

        //- Store only the non-zero entries of the preconditioning matrix
        //  (compactSparsePreconditioningMatrix): the cell blocks are
        //  inserted whole, and the coupled formulation's blocks are mostly
        //  zero (the D and coefficient unknowns are not coupled in it, nor
        //  are the Cartesian components of the coefficients)
        const Switch sparsePreconditioningMatrix_;

        //- Coefficient solvers of the eliminated formulation
        autoPtr<compactCoefficientSolver> displacementSolverPtr_;
        autoPtr<compactCoefficientSolver> pressureSolverPtr_;

        //- Scalar Hessian of the displacement reconstruction (method petsc)
        //  for the coefficient block of the block preconditioner of the
        //  coupled formulation (compactPreconditioner { coefficientBlock
        //  scalar; })
        autoPtr<compactCoefficientSolver> preconditionerCoeffSolverPtr_;

        //- Write the coefficient fields
        const Switch writeCoefficients_;

        //- Registered copies of a and b, written with the other fields
        //  (writeCompactCoefficients only)
        PtrList<volVectorField> displacementCoeffFields_;
        PtrList<volScalarField> pressureCoeffFields_;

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

        //- True if compactCoefficientSolve is eliminated
        static bool selectElimination(const solidModel& solid);

        //- Number of unknowns per cell for the layout above
        label calcBlockSize() const;

        //- Read coefficient fields present at the start time and, with
        //  writeCompactCoefficients, register the fields that are written
        void readOrRegisterCoefficientFields();

        //- Copy a and b into the registered output fields
        void updateCoefficientFields();

        //- Controls of the coefficient solvers (compactCoefficientSolver
        //  of the solid model, plus optionsFile)
        dictionary coefficientSolverControls() const;

        //- Assemble and factorise the coefficient matrices, and check them
        //  against the residual implementation (eliminated only)
        void buildCoefficientSolvers();

        //- Assemble and set up a coefficient solver of the displacement
        //  reconstruction (internal faces and prescribed-displacement
        //  patches) and check it against the residual implementation
        autoPtr<compactCoefficientSolver> newDisplacementCoefficientSolver
        (
            const word& name,
            const dictionary& controls
        ) const;

#ifdef USE_PETSC
        //- Solve a (and b) for the cell averages of the solution vector x
        //  (eliminated only). D must already hold the values of x
        void solveCoefficients(const Vec x, const scalar pressureUnknownScale);
#endif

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

            //- Number of displacement components: 2 or 3
            label nComponents() const
            {
                return nComponents_;
            }

            //- The displacement components: (0 1) or (0 1 2)
            const labelList& components() const
            {
                return components_;
            }

            //- Block index of the first scalar of a_k (k = 0, 1, ...)
            label displacementCoeffOffset(const label coeffI) const
            {
                return nComponents_*(coeffI + 1);
            }

            //- Block index of the first pressure coefficient b1
            label pressureCoeffOffset() const
            {
                return nComponents_*(displacementCoeffs_.size() + 1);
            }

            //- True if the pressure has its own compact coefficients
            bool compactPressure() const
            {
                return compactPressure_;
            }

            //- True if the coefficients are eliminated from the outer
            //  system (Compact 2)
            bool eliminated() const
            {
                return eliminate_;
            }

            //- True if the solid model should add its momentum
            //  stabilisation to the compact residual
            //  (compactMomentumStabilisation)
            bool momentumStabilisation() const
            {
                return momentumStabilisation_;
            }

            //- True if zero entries of the cell blocks are left out of the
            //  preconditioning matrix (compactSparsePreconditioningMatrix)
            bool sparsePreconditioningMatrix() const
            {
                return sparsePreconditioningMatrix_;
            }

            //- True if the coefficient block of the block preconditioner is
            //  the scalar Hessian, so the coefficient rows of the
            //  preconditioning matrix stay empty
            bool scalarCoefficientBlock() const
            {
                return preconditionerCoeffSolverPtr_.valid();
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


        // Reporting

            //- Print the cost and accuracy of the coefficient solves
            //  (eliminated only)
            void report() const;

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
