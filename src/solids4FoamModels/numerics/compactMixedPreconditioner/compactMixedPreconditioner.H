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
    Foam::compactMixedPreconditioner

Description
    Block preconditioner for the monolithic compact variational state, in
    which every cell block interleaves the physical unknowns
    u = (D, p) (fields {0, 1} and, for the mixed formulation, blockSize-1)
    with the reconstruction coefficients c = (a, b) (all other fields).

    With J = [J_uu J_uc; J_cu J_cc] and H = J_cc = diag(A_D, A_p) (the exact
    coefficient Hessians, assembled in the preconditioning matrix), the
    coefficients are eliminated:

        S = J_uu - J_uc H^-1 J_cu,

    and S is approximated by the physical block P_uu of the assembled
    preconditioning matrix (the existing low-order D-p block). Variants:

        diag  : y_u = P_uu^-1 r_u,                 y_c = H^-1 r_c
        lower : z_c = H^-1 r_c, y_u = P_uu^-1 (r_u - J_uc z_c), y_c = z_c
        upper : y_u = P_uu^-1 r_u,  y_c = H^-1 (r_c - J_cu y_u)
        full  : z_c = H^-1 r_c, y_u = P_uu^-1 (r_u - J_uc z_c),
                y_c = z_c - H^-1 J_cu y_u

    The coupling products J_uc z and J_cu y are applied with the PC's
    operator (the matrix-free Jacobian), i.e. one residual evaluation each;
    they are exact for the linear residual. The P_uu and H solves are PETSc
    KSPs with the option prefixes compact_uu_ and compact_cc_ (default:
    preonly with LU).

    Selected through the solid model dictionary
        compactPreconditioner { variant full; }
    together with the PETSc option -pc_type physics.

SourceFiles
    compactMixedPreconditioner.C

\*---------------------------------------------------------------------------*/

#ifndef compactMixedPreconditioner_H
#define compactMixedPreconditioner_H

#ifdef USE_PETSC

#include "label.H"
#include "labelList.H"
#include "word.H"
#include <petscksp.h>

namespace Foam
{

class compactCoefficientSolver;

class compactMixedPreconditioner
{
    // Private data

        //- Unknowns per cell block
        const label blockSize_;

        //- Fields of the physical unknowns u within a block, in the order
        //  in which they appear in the P_uu sub-matrix
        const labelList physicalFields_;

        //- Fields of the reconstruction coefficients c within a block
        const labelList coefficientFields_;

        //- diag | lower | upper | full
        const word variant_;

        //- Index sets of u and c in the global vector
        IS isU_;
        IS isC_;

        //- Sub-matrices of the preconditioning matrix
        Mat Puu_;
        Mat Pcc_;

        //- Inner solvers: P_uu^-1 and H^-1
        KSP kspU_;
        KSP kspC_;

        //- Optional scalar coefficient block (not owned): when set, H is
        //  taken as scale*(A (x) I_nComponents), with A the per-component
        //  Hessian (block size nCoeff), instead of being extracted from the
        //  preconditioning matrix; H^-1 is then one solve with A per
        //  component. The coefficient fields of a cell block are ordered
        //  nComponents*coeff + component
        Mat Ascalar_;
        label nComponents_;
        scalar coeffScale_;

        //- The solver owning Ascalar_ when it is stored symmetric (SBAIJ):
        //  it gives the cell-block Jacobi preconditioner of compact_cc_
        const compactCoefficientSolver* scalarSolver_;

        //- Work vectors of the scalar solves
        Vec sr_, sy_;

        //- Work vectors (sub-space and full space)
        Vec ru_, rc_, yu_, yc_, zc_, tu_, tc_;
        Vec wFull_, jwFull_;

        //- Statistics
        label nSetUp_;
        label nApply_;
        label nOperatorProducts_;
        double setUpTime_;
        double applyTime_;
        double uSolveTime_;
        double cSolveTime_;
        double productTime_;


    // Private Member Functions

        //- Build the index sets from the layout of the preconditioning matrix
        void makeIndexSets(Mat P);

        //- J*w for w = (wu, 0) or (0, wc), returning the requested part
        void applyOperator
        (
            Mat A,
            Vec part,
            IS isIn,
            IS isOut,
            Vec result
        );

        //- Disallow copy
        compactMixedPreconditioner(const compactMixedPreconditioner&);
        void operator=(const compactMixedPreconditioner&);


public:

    // Constructors

        compactMixedPreconditioner
        (
            const label blockSize,
            const labelList& physicalFields,
            const labelList& coefficientFields,
            const word& variant
        );


    //- Destructor
    ~compactMixedPreconditioner();


    // Member Functions

        //- Use the scalar coefficient block A (see Ascalar_): H =
        //  scale*(A (x) I_nComponents). Call before the first setUp
        void setScalarCoefficientMatrix
        (
            Mat A,
            const label nComponents,
            const scalar scale,
            const compactCoefficientSolver* solver = nullptr
        );

        //- (Re-)build the sub-matrices and inner solvers from the PC's
        //  preconditioning matrix
        label setUp(PC pc);

        //- y = M^-1 x
        label apply(PC pc, const Vec x, Vec y);

        //- Print cost statistics
        void report() const;

        //- Valid variant names
        static bool validVariant(const word& variant);
};


} // End namespace Foam

#endif // USE_PETSC

#endif

// ************************************************************************* //
