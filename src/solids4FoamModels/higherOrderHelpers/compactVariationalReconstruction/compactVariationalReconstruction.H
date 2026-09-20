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
    Proof-of-concept two-dimensional, quadratic variational reconstruction
    following Wang et al., JCP 337 (2017), 1-26. The five non-constant
    coefficient fields are algebraic state supplied by the caller; they are
    never reconstructed from the cell-average field.

    Coefficient ordering is

        0: delta_x
        1: delta_y
        2: delta_x^2 - m20
        3: delta_x*delta_y - m11
        4: delta_y^2 - m02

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

    enum coefficientIndex
    {
        linearX = 0,
        linearY = 1,
        quadraticXX = 2,
        quadraticXY = 3,
        quadraticYY = 4
    };

    static const label nQuadraticCoefficients = 5;

    struct BasisRows
    {
        FixedList<scalar, nQuadraticCoefficients> value;
        FixedList<scalar, nQuadraticCoefficients> normalGradient;
        FixedList<scalar, nQuadraticCoefficients> normalHessian;
    };

private:

    //- Only p=2 is supported by this proof of concept
    const label polynomialOrder_;

    //- Existing mechanics convention: cell p, face p-1
    mutable fvMeshQuadrature mechanicsQuadrature_;

    //- Independent Wang-functional quadrature, exact through degree >= 2p
    mutable fvMeshQuadrature variationalQuadrature_;

    //- Per-cell (Delta_x, Delta_y, 0)
    mutable vectorField halfWidths_;

    //- Per-cell (m20, m11, m02)
    mutable vectorField normalisedMoments_;

    //- Never constructed: return targets after deliberate NotImplemented
    mutable autoPtr<leastSquaresStencil> unusedStencilPtr_;
    mutable autoPtr<CompactListList<label>> unusedFaceStencilPtr_;
    mutable autoPtr<List<CompactListList<vector>>> unusedFaceCoeffsPtr_;

    //- Calculate cell half-widths and normalised second moments
    void calculateCellGeometry() const;

    //- Check coefficient/state sizes
    void checkState
    (
        const vectorField& cellAverages,
        const List<vectorField>& coefficients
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

    virtual label polynomialOrder() const
    {
        return polynomialOrder_;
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

    const vectorField& normalisedMoments() const
    {
        return normalisedMoments_;
    }

    //- Wang Phi^0, Phi^1 and Phi^2 rows at one physical point
    BasisRows basisRows
    (
        const label cellI,
        const point& x,
        const scalar centroidDistance,
        const vector& unitNormal
    ) const;

    //- Zero-mean basis values at one physical point
    FixedList<scalar, nQuadraticCoefficients> basisValues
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

    //- Evaluate gradient of current algebraic polynomial state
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

    //- Evaluate the complete residual, obtaining prescribed values through
    //  the generic fixed-displacement supplied-point API
    void reconstructionResidual
    (
        const volVectorField& displacement,
        const List<vectorField>& coefficients,
        List<vectorField>& result
    ) const;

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
