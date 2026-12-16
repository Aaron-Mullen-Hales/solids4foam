/*---------------------------------------------------------------------------*\
License
    This file is part of solids4foam.

    solids4foam is free software: you can redistribute it and/or modify it
    under the terms of the GNU General Public License as published by the
    Free Software Foundation, either version 3 of the License, or (at your
    option) any later version.

Class
    Foam::compactVariationalReconstruction

Description
    In words: every cell carries a polynomial of degree p whose cell average
    is the cell unknown (D or p) and whose remaining coefficients are extra
    unknowns. Instead of fitting the polynomial to the neighbouring cell
    values (as moving least squares and k-exact least squares do), the
    coefficients are chosen to make the polynomials of neighbouring cells
    join as smoothly as possible: they minimise a functional that sums, over
    every face, the squared jumps in value and normal derivatives between
    the two cell polynomials. Its stationarity conditions ("reconstruction
    residual", one row per coefficient) are solved together with the
    momentum and pressure equations. Each cell therefore only talks to its
    face neighbours, which is what "compact" refers to.

    This class holds the basis, the quadrature and the functional; it does
    not own the coefficients. They are owned by compactVariationalState,
    which also places them in the PETSc vector of the solid model.

    Variational reconstruction of degree p=1, 2 or 3 following Wang et al.,
    JCP 337 (2017), 1-26, on 2-D meshes (z empty) and 3-D meshes. The
    non-constant coefficient fields are algebraic state supplied by the
    caller; they are never reconstructed from the cell-average field.
    Degree 1 needs the solid model's momentum stabilisation
    (compactMomentumStabilisation, see compactVariationalState): the face
    gradient of linear cell polynomials does not see the odd-even
    displacement mode.

    The zero-mean basis of Wang Eq. (3) is generated from monomial exponents
    in graded order with the x power descending; in 2-D:

        p=1: x, y
        p=2: x, y, x^2, xy, y^2
        p=3: x, y, x^2, xy, y^2, x^3, x^2y, xy^2, y^3

    and in 3-D the corresponding monomials in x, y and z (3 for p=1, 9 for
    p=2, 19 for p=3), with delta_x=(x-x_P)/Delta_x (and likewise y, z), x_P the centroid
    of the cell quadrature region and Delta the cell half-widths of Wang
    Eq. (4). Every basis function is the monomial minus its cell mean, the
    dimensionless cell moment being taken from the exact cell quadrature
    moments.

    The interfacial jump integration is Wang Eq. (7): normal derivatives
    only, orders 0..p, each weighted by d^r/r!, with the 1/d prefactor;
    prescribed-value boundaries use the value-only functional of Eq. (36).

    The leastSquaresScheme interface is inherited only so existing mechanics
    infrastructure can obtain polynomialOrder() and the mechanics quadrature.
    Least-squares stencil and field-reconstruction operations deliberately
    fail: they have no meaning for independently stored reconstruction state.

    The coefficient fields are not currently read or written for restart.
    A restarted compactVariational calculation therefore starts those
    algebraic unknowns from zero and is not yet a consistent coefficient
    restart.

\*---------------------------------------------------------------------------*/

#ifndef compactVariationalReconstruction_H
#define compactVariationalReconstruction_H

#include "leastSquaresScheme.H"
#include "FixedList.H"
#include "PtrList.H"

namespace Foam
{

class compactVariationalReconstruction
:
    public leastSquaresScheme
{
public:

    //- Highest supported polynomial degree
    static const label maxPolynomialOrder = 3;

    //- Largest supported coefficient count, C(3+3,3)-1 (3-D, p = 3)
    static const label maxCoefficients = 19;

    //- Wang rows at one physical point: row[r][l] = (d^r/r!) d^r phi_l/dn^r
    //  for r=0..polynomialOrder(); row[0] holds the basis values
    struct BasisRows
    {
        FixedList<FixedList<scalar, maxCoefficients>, maxPolynomialOrder + 1>
            row;
    };

    //- Basis values at one point
    typedef FixedList<scalar, maxCoefficients> basisList;

private:

    //- Polynomial degree: 2 or 3
    const label polynomialOrder_;

    //- Number of space dimensions of the reconstruction: 2 (z empty) or 3
    const label nD_;

    //- Number of non-constant monomials, C(p+2,2)-1
    const label nCoefficients_;

    //- Exponent k of the face weight w_q d^k of the Wang functional
    //  (optional dictionary entry functionalLengthPower). The default
    //  k = -1 is Wang's w_q/d; k = 1 gives an L2-type (mass-scaled)
    //  functional, used by the pressure-defect stabilisation of the
    //  solid model
    const label functionalLengthPower_;

    //- Monomial exponents (m,n,l) of delta_x^m delta_y^n delta_z^l, graded
    //  order (l = 0 in 2-D)
    List<FixedList<label, 3>> exponents_;

    //- Existing mechanics convention: cell p, face p-1
    mutable fvMeshQuadrature mechanicsQuadrature_;

    //- Independent Wang-functional quadrature, exact through degree >= 2p
    mutable fvMeshQuadrature variationalQuadrature_;

    //- Per-cell (Delta_x, Delta_y, 0)
    mutable vectorField halfWidths_;

    //- Per-cell dimensionless moments mean(delta_x^m delta_y^n), one per
    //  monomial in exponents_ order
    mutable List<basisList> cellMoments_;

    //- Displacement coefficient state attached by its owner (the solid
    //  model), so that generic consumers of the leastSquaresScheme
    //  interface, e.g. function objects, can evaluate the displacement
    //  polynomial. Null when no state is attached
    mutable const List<vectorField>* attachedVectorStatePtr_;

    //- Never constructed: return targets after deliberate NotImplemented
    mutable autoPtr<leastSquaresStencil> unusedStencilPtr_;
    mutable autoPtr<CompactListList<label>> unusedFaceStencilPtr_;
    mutable autoPtr<List<CompactListList<vector>>> unusedFaceCoeffsPtr_;

    //- Owner and neighbour weights of the reconstruction residual at zero
    //  coefficients, per internal face and coefficient (face-major):
    //      wP[f][k] = sum_q s_q phi_P,k(x_q),  wN[f][k] = sum_q s_q phi_N,k(x_q)
    //  with s_q the functional face scale. Geometry only: computed once, on
    //  first use (reconstructionResidualAtZero)
    mutable autoPtr<scalarField> zeroResidualWeightsPPtr_;
    mutable autoPtr<scalarField> zeroResidualWeightsNPtr_;

    //- Fill exponents_ for polynomialOrder_
    void generateExponents();

    //- Calculate zeroResidualWeightsPPtr_ and zeroResidualWeightsNPtr_
    void calcZeroResidualWeights() const;

    //- Prescribed displacement values at the face quadrature points of
    //  every patch (unset entries: patches without prescribed values)
    autoPtr<PtrList<CompactListList<vector>>> displacementBoundaryValues
    (
        const volVectorField& displacement
    ) const;

    //- Calculate cell half-widths and dimensionless moments
    void calculateCellGeometry() const;

    //- Check coefficient/state sizes
    template<class Type>
    void checkState
    (
        const Field<Type>& cellAverages,
        const List<Field<Type>>& coefficients
    ) const;

    //- Evaluate the polynomial state of a vector or scalar field
    template<class Type>
    Type polynomialValueImpl
    (
        const Field<Type>& cellAverages,
        const List<Field<Type>>& coefficients,
        const label cellI,
        const point& x
    ) const;

    //- Residual of the Wang functional for a vector or scalar field. A
    //  patch whose boundaryValues entry is not set carries no prescribed
    //  value and contributes no term to the functional
    template<class Type>
    void reconstructionResidualImpl
    (
        const Field<Type>& cellAverages,
        const List<Field<Type>>& coefficients,
        const PtrList<CompactListList<Type>>& boundaryValues,
        List<Field<Type>>& result
    ) const;

    //- Dimensionless cell mean of delta_x^m delta_y^n delta_z^l for
    //  m+n+l <= p
    scalar monomialMean
    (
        const label cellI,
        const label m,
        const label n,
        const label l = 0
    ) const;

    //- Deliberately unavailable LS coefficient operation
    virtual void cellValueCoeffsAtPoint
    (
        const label cellI,
        const point& x,
        UList<scalar>& coeffs
    ) const;

    compactVariationalReconstruction
    (
        const compactVariationalReconstruction&
    );

    void operator=(const compactVariationalReconstruction&);

public:

    TypeName("compactVariational");

    compactVariationalReconstruction
    (
        const fvMesh& mesh,
        const boolList& includePatchInStencils,
        const dictionary& dict
    );

    virtual ~compactVariationalReconstruction();

    //- Generic non-constant monomial count C(p+d,d)-1
    static label nNonConstantMonomials(const label p, const label d);

    //- Falling factorial m!/(m-k)!, zero when k > m
    static scalar fallingFactorial(const label m, const label k);

    //- x^k for integer k >= 0 by repeated multiplication. Unlike pow(),
    //  this raises no floating-point flag for 0^0 and is bit-reproducible
    static scalar intPow(const scalar x, const label k);

    virtual label polynomialOrder() const
    {
        return polynomialOrder_;
    }

    //- Number of non-constant coefficients per displacement component
    label nCoefficients() const
    {
        return nCoefficients_;
    }

    //- Exponent k of the functional face weight w_q d^k
    label functionalLengthPower() const
    {
        return functionalLengthPower_;
    }

    //- Face weight of the Wang functional at one quadrature point:
    //  w_q/d for the default k = -1 (bit-identical to the original
    //  expression), w_q d^k otherwise
    scalar functionalFaceScale(const scalar w, const scalar d) const
    {
        return
            functionalLengthPower_ == -1
          ? w/d
          : w*pow(d, scalar(functionalLengthPower_));
    }

    //- Monomial exponents in coefficient order
    const List<FixedList<label, 3>>& exponents() const
    {
        return exponents_;
    }

    //- Attach the displacement coefficient state. The caller keeps
    //  ownership and must keep the list alive
    void attachState(const List<vectorField>& coefficients) const
    {
        attachedVectorStatePtr_ = &coefficients;
    }

    //- Mechanics quadrature only
    virtual const fvMeshQuadrature& quadrature() const
    {
        return mechanicsQuadrature_;
    }

    //- Independent reconstruction-functional quadrature
    const fvMeshQuadrature& variationalQuadrature() const
    {
        return variationalQuadrature_;
    }

    const vectorField& halfWidths() const
    {
        return halfWidths_;
    }

    //- Dimensionless cell moments in coefficient order
    const List<basisList>& cellMoments() const
    {
        return cellMoments_;
    }

    //- Wang Phi^0..Phi^p rows at one physical point
    BasisRows basisRows
    (
        const label cellI,
        const point& x,
        const scalar centroidDistance,
        const vector& unitNormal
    ) const;

    //- Zero-mean basis values at one physical point
    basisList basisValues
    (
        const label cellI,
        const point& x
    ) const;

    //- Evaluate current algebraic polynomial state
    vector polynomialValue
    (
        const vectorField& cellAverages,
        const List<vectorField>& coefficients,
        const label cellI,
        const point& x
    ) const;

    //- Evaluate the polynomial state of a scalar field, e.g. pressure
    scalar polynomialValue
    (
        const scalarField& cellAverages,
        const List<scalarField>& coefficients,
        const label cellI,
        const point& x
    ) const;

    //- Evaluate gradient of current algebraic polynomial state using the
    //  OpenFOAM convention (grad D)_ij = d_i D_j
    tensor polynomialGradient
    (
        const List<vectorField>& coefficients,
        const label cellI,
        const point& x
    ) const;

    //- Fill gradients at mechanics face quadrature points. Internal faces
    //  use the arithmetic average of owner and neighbour polynomials.
    void mechanicsFaceGradients
    (
        const List<vectorField>& coefficients,
        CompactListList<tensor>& result
    ) const;

    //- Fill cell-centre gradients directly from current coefficient state
    void cellGradients
    (
        const List<vectorField>& coefficients,
        tensorField& result
    ) const;

    //- Exact cell average of the polynomial gradient of one cell,
    //  (1/V) int_cell grad D_h dV, from the stored cell moments. It equals
    //  the cell-centre gradient for p=2 only
    tensor cellAverageGradient
    (
        const List<vectorField>& coefficients,
        const label cellI
    ) const;

    //- Fill the exact cell averages of the polynomial gradient
    void cellAverageGradients
    (
        const List<vectorField>& coefficients,
        tensorField& result
    ) const;

    //- Evaluate the complete reconstruction residual using explicit
    //  per-patch boundary values at VR quadrature points. This form supports
    //  exact mathematical tests without a solver-specific boundary class.
    void reconstructionResidual
    (
        const vectorField& cellAverages,
        const List<vectorField>& coefficients,
        const PtrList<CompactListList<vector>>& boundaryValues,
        List<vectorField>& result
    ) const;

    //- Scalar-field counterpart, e.g. for a pressure reconstruction
    void reconstructionResidual
    (
        const scalarField& cellAverages,
        const List<scalarField>& coefficients,
        const PtrList<CompactListList<scalar>>& boundaryValues,
        List<scalarField>& result
    ) const;

    //- Scalar-field residual without prescribed values on any patch: only
    //  the internal-face jump terms of the functional are present
    void reconstructionResidual
    (
        const scalarField& cellAverages,
        const List<scalarField>& coefficients,
        List<scalarField>& result
    ) const;

    //- Evaluate the complete residual, obtaining prescribed values through
    //  the generic fixed-displacement supplied-point API
    void reconstructionResidual
    (
        const volVectorField& displacement,
        const List<vectorField>& coefficients,
        List<vectorField>& result
    ) const;

    //- The residual of reconstructionResidual(displacement, c, result) at
    //  c = 0, i.e. R(0) of the eliminated coefficient solve. With zero
    //  coefficients only the value jump of the internal faces is non-zero,
    //  so R(0) is the cell-average differences times the face weights of
    //  zeroResidualWeights (no normal-derivative basis rows); the boundary
    //  faces are evaluated as in reconstructionResidual. The same equations
    //  as reconstructionResidual, summed in a different order
    void reconstructionResidualAtZero
    (
        const volVectorField& displacement,
        List<vectorField>& result
    ) const;

    //- Partial derivative of the scalar Wang functional with respect to
    //  the cell averages at fixed coefficients,
    //      result_P = sum_{f of P} sum_q w_q d^k [p_h]_fq (+1 owner, -1
    //      neighbour),
    //  [p_h] the jump of the polynomial values. Internal faces only (the
    //  scalar functional has no boundary term here). At the minimising
    //  coefficients this is the gradient of the reduced functional
    //  J*(p) = min_b J(p, b) (envelope theorem): a conservative face sum
    //  whose reduced Jacobian is the positive semi-definite Schur
    //  complement of the functional Hessian, zero on the cell averages of
    //  global polynomials of degree <= polynomialOrder
    void functionalCellAverageGradient
    (
        const scalarField& cellAverages,
        const List<scalarField>& coefficients,
        scalarField& result
    ) const;

    //- Sum of the functional face weights over the quadrature points of
    //  each internal face, sum_q w_q d^k (the value-jump Laplacian
    //  coefficient, e.g. for an assembled preconditioner)
    tmp<scalarField> functionalFaceWeights() const;

    //- Apply A_rec, the coefficient-only Hessian of the Wang functional
    void coefficientOperator
    (
        const List<vectorField>& coefficients,
        List<vectorField>& result
    ) const;

    // leastSquaresScheme compatibility. These operations have no valid
    // interpretation without the independently supplied coefficient state.
    virtual const leastSquaresStencil& stencil() const;
    virtual const CompactListList<label>& faceGradStencil() const;
    virtual const List<CompactListList<vector>>& faceGradCoeffs() const;
    virtual void clear() const;

    virtual scalar valueAtPoint
    (
        const volScalarField& vf,
        const label cellID,
        const point& x
    ) const;

    virtual vector valueAtPoint
    (
        const volVectorField& vf,
        const label cellID,
        const point& x
    ) const;

    //- Owner- and neighbour-side values at the face centres from the cell
    //  polynomials (used by the high-order alpha stabilisation): scalar
    //  fields have no attached coefficients, so this one stops
    virtual void faceCentreValues
    (
        const volScalarField& vf,
        surfaceScalarField& ownerValues,
        surfaceScalarField& neighbourValues
    ) const;

    //- Owner- and neighbour-side values at the face centres from the cell
    //  polynomials of the attached displacement state. On physical
    //  boundaries the neighbour value is the owner value, as in
    //  leastSquaresScheme (the caller applies its boundary policy)
    virtual void faceCentreValues
    (
        const volVectorField& vf,
        surfaceVectorField& ownerValues,
        surfaceVectorField& neighbourValues
    ) const;

    virtual void fGrad
    (
        const volScalarField& vf,
        CompactListList<vector>& result
    ) const;

    virtual void fGrad
    (
        const volVectorField& vf,
        CompactListList<tensor>& result
    ) const;

    virtual autoPtr<CompactListList<scalar>> patchFaceQuadValues
    (
        const volScalarField& vf,
        const label patchI
    ) const;

    virtual autoPtr<CompactListList<vector>> patchFaceQuadValues
    (
        const volVectorField& vf,
        const label patchI
    ) const;

    virtual tmp<volVectorField> grad(const volScalarField& vf) const;
    virtual tmp<volTensorField> grad(const volVectorField& vf) const;
    virtual tmp<volSymmTensorField> secondGrad
    (
        const volScalarField& vf
    ) const;
    virtual autoPtr<List<symmTensor3rdOrder>> thirdGrad
    (
        const volScalarField& vf
    ) const;
};

} // End namespace Foam

#endif

// ************************************************************************* //
