/*---------------------------------------------------------------------------*\
License
    This file is part of solids4foam.

    solids4foam is free software: you can redistribute it and/or modify it
    under the terms of the GNU General Public License as published by the
    Free Software Foundation, either version 3 of the License, or (at your
    option) any later version.
\*---------------------------------------------------------------------------*/

#include "compactVariationalReconstruction.H"
#include "addToRunTimeSelectionTable.H"
#include "emptyFvPatchFields.H"
#include "fixedDisplacementFvPatchVectorField.H"

namespace Foam
{

defineTypeNameAndDebug(compactVariationalReconstruction, 0);
addToRunTimeSelectionTable
(
    leastSquaresScheme,
    compactVariationalReconstruction,
    dictionary
);

const label compactVariationalReconstruction::nQuadraticCoefficients;


label compactVariationalReconstruction::nNonConstantMonomials
(
    const label p,
    const label d
)
{
    if (p < 0 || d < 1)
    {
        FatalErrorInFunction
            << "Polynomial order must be non-negative and dimension must be "
            << "positive, received p=" << p << ", d=" << d
            << abort(FatalError);
    }

    label binomial = 1;
    for (label i = 1; i <= d; ++i)
    {
        binomial = (binomial*(p + i))/i;
    }

    return binomial - 1;
}


void compactVariationalReconstruction::calculateCellGeometry() const
{
    halfWidths_.setSize(mesh_.nCells());
    normalisedMoments_.setSize(mesh_.nCells());

    const pointField& points = mesh_.points();
    const cellList& cells = mesh_.cells();
    const List<symmTensor>& physicalMoments =
        mechanicsQuadrature_.secondOrderCellMoments();

    forAll(cells, cellI)
    {
        const labelList cellPointLabels(mesh_.cellPoints(cellI));

        scalar xMin = GREAT;
        scalar xMax = -GREAT;
        scalar yMin = GREAT;
        scalar yMax = -GREAT;

        forAll(cellPointLabels, pointI)
        {
            const point& p = points[cellPointLabels[pointI]];
            xMin = min(xMin, p.x());
            xMax = max(xMax, p.x());
            yMin = min(yMin, p.y());
            yMax = max(yMax, p.y());
        }

        const scalar deltaX = 0.5*(xMax - xMin);
        const scalar deltaY = 0.5*(yMax - yMin);

        if (deltaX <= VSMALL || deltaY <= VSMALL)
        {
            FatalErrorInFunction
                << "Cell " << cellI << " has invalid in-plane half-widths "
                << deltaX << " and " << deltaY << abort(FatalError);
        }

        halfWidths_[cellI] = vector(deltaX, deltaY, 0.0);
        normalisedMoments_[cellI] = vector
        (
            physicalMoments[cellI].xx()/sqr(deltaX),
            physicalMoments[cellI].xy()/(deltaX*deltaY),
            physicalMoments[cellI].yy()/sqr(deltaY)
        );
    }
}


void compactVariationalReconstruction::checkState
(
    const vectorField& cellAverages,
    const List<vectorField>& coefficients
) const
{
    if (cellAverages.size() != mesh_.nCells())
    {
        FatalErrorInFunction
            << "Expected " << mesh_.nCells() << " cell averages, received "
            << cellAverages.size() << abort(FatalError);
    }

    if (coefficients.size() != nQuadraticCoefficients)
    {
        FatalErrorInFunction
            << "Expected " << nQuadraticCoefficients
            << " coefficient fields, received " << coefficients.size()
            << abort(FatalError);
    }

    forAll(coefficients, coeffI)
    {
        if (coefficients[coeffI].size() != mesh_.nCells())
        {
            FatalErrorInFunction
                << "Coefficient field " << coeffI << " has size "
                << coefficients[coeffI].size() << "; expected "
                << mesh_.nCells() << abort(FatalError);
        }
    }
}


compactVariationalReconstruction::compactVariationalReconstruction
(
    const fvMesh& mesh,
    const boolList&,
    const dictionary& dict
)
:
    leastSquaresScheme(mesh),
    polynomialOrder_(readLabel(dict.lookup("polynomialOrder"))),
    mechanicsQuadrature_(mesh, polynomialOrder_, polynomialOrder_ - 1),
    variationalQuadrature_(mesh, polynomialOrder_, 2*polynomialOrder_),
    halfWidths_(mesh.nCells(), vector::zero),
    normalisedMoments_(mesh.nCells(), vector::zero),
    unusedStencilPtr_(),
    unusedFaceStencilPtr_(),
    unusedFaceCoeffsPtr_()
{
    if (Pstream::parRun())
    {
        FatalErrorInFunction
            << typeName << " proof of concept supports serial execution only"
            << abort(FatalError);
    }

    if (mesh.nGeometricD() != 2 || mesh.solutionD()[vector::Z] != -1)
    {
        FatalErrorInFunction
            << typeName << " currently requires a 2-D mesh with z empty"
            << abort(FatalError);
    }

    if (polynomialOrder_ != 2)
    {
        FatalErrorInFunction
            << typeName << " currently supports polynomialOrder 2 only; "
            << "received " << polynomialOrder_ << abort(FatalError);
    }

    if (nNonConstantMonomials(polynomialOrder_, 2)
     != nQuadraticCoefficients)
    {
        FatalErrorInFunction
            << "Internal coefficient-count inconsistency"
            << abort(FatalError);
    }

    calculateCellGeometry();
}


compactVariationalReconstruction::~compactVariationalReconstruction()
{}


FixedList<scalar, compactVariationalReconstruction::nQuadraticCoefficients>
compactVariationalReconstruction::basisValues
(
    const label cellI,
    const point& x
) const
{
    const vector& c = mesh_.C()[cellI];
    const scalar deltaX = (x.x() - c.x())/halfWidths_[cellI].x();
    const scalar deltaY = (x.y() - c.y())/halfWidths_[cellI].y();
    const vector& moments = normalisedMoments_[cellI];

    FixedList<scalar, nQuadraticCoefficients> phi(Zero);
    phi[linearX] = deltaX;
    phi[linearY] = deltaY;
    phi[quadraticXX] = sqr(deltaX) - moments.x();
    phi[quadraticXY] = deltaX*deltaY - moments.y();
    phi[quadraticYY] = sqr(deltaY) - moments.z();
    return phi;
}


compactVariationalReconstruction::BasisRows
compactVariationalReconstruction::basisRows
(
    const label cellI,
    const point& x,
    const scalar d,
    const vector& n
) const
{
    if (d <= VSMALL)
    {
        FatalErrorInFunction
            << "Centroid distance must be positive, received " << d
            << abort(FatalError);
    }

    const vector& c = mesh_.C()[cellI];
    const scalar deltaX = (x.x() - c.x())/halfWidths_[cellI].x();
    const scalar deltaY = (x.y() - c.y())/halfWidths_[cellI].y();
    const scalar scaleX = halfWidths_[cellI].x();
    const scalar scaleY = halfWidths_[cellI].y();

    BasisRows rows;
    rows.value = basisValues(cellI, x);
    rows.normalGradient = Zero;
    rows.normalHessian = Zero;

    rows.normalGradient[linearX] = d*n.x()/scaleX;
    rows.normalGradient[linearY] = d*n.y()/scaleY;
    rows.normalGradient[quadraticXX] =
        2.0*d*n.x()*deltaX/scaleX;
    rows.normalGradient[quadraticXY] =
        d
       *(
            n.x()*deltaY/scaleX
          + n.y()*deltaX/scaleY
        );
    rows.normalGradient[quadraticYY] =
        2.0*d*n.y()*deltaY/scaleY;

    rows.normalHessian[quadraticXX] = sqr(d*n.x()/scaleX);
    rows.normalHessian[quadraticXY] =
        sqr(d)*n.x()*n.y()/(scaleX*scaleY);
    rows.normalHessian[quadraticYY] = sqr(d*n.y()/scaleY);

    return rows;
}


vector compactVariationalReconstruction::polynomialValue
(
    const vectorField& cellAverages,
    const List<vectorField>& coefficients,
    const label cellI,
    const point& x
) const
{
    checkState(cellAverages, coefficients);
    const FixedList<scalar, nQuadraticCoefficients> phi =
        basisValues(cellI, x);

    vector value = cellAverages[cellI];
    forAll(coefficients, coeffI)
    {
        value += coefficients[coeffI][cellI]*phi[coeffI];
    }
    return value;
}


tensor compactVariationalReconstruction::polynomialGradient
(
    const List<vectorField>& coefficients,
    const label cellI,
    const point& x
) const
{
    if (coefficients.size() != nQuadraticCoefficients)
    {
        FatalErrorInFunction
            << "Expected five coefficient fields" << abort(FatalError);
    }

    const vector& c = mesh_.C()[cellI];
    const scalar deltaX = (x.x() - c.x())/halfWidths_[cellI].x();
    const scalar deltaY = (x.y() - c.y())/halfWidths_[cellI].y();
    const scalar scaleX = halfWidths_[cellI].x();
    const scalar scaleY = halfWidths_[cellI].y();

    const vector duDx =
    (
        coefficients[linearX][cellI]
      + 2.0*coefficients[quadraticXX][cellI]*deltaX
      + coefficients[quadraticXY][cellI]*deltaY
    )/scaleX;

    const vector duDy =
    (
        coefficients[linearY][cellI]
      + coefficients[quadraticXY][cellI]*deltaX
      + 2.0*coefficients[quadraticYY][cellI]*deltaY
    )/scaleY;

    tensor gradient = tensor::zero;
    gradient.xx() = duDx.x();
    gradient.xy() = duDx.y();
    gradient.xz() = duDx.z();
    gradient.yx() = duDy.x();
    gradient.yy() = duDy.y();
    gradient.yz() = duDy.z();
    return gradient;
}


void compactVariationalReconstruction::mechanicsFaceGradients
(
    const List<vectorField>& coefficients,
    CompactListList<tensor>& result
) const
{
    const CompactListList<point>& points =
        mechanicsQuadrature_.faceQuadPoints();

    if (result.sizes() != points.sizes())
    {
        FatalErrorInFunction
            << "Result addressing does not match mechanics quadrature"
            << abort(FatalError);
    }

    const labelUList& owner = mesh_.owner();
    const labelUList& neighbour = mesh_.neighbour();

    for (label faceI = 0; faceI < mesh_.nInternalFaces(); ++faceI)
    {
        forAll(points[faceI], qI)
        {
            result[faceI][qI] = 0.5
               *(
                    polynomialGradient(coefficients, owner[faceI], points[faceI][qI])
                  + polynomialGradient(coefficients, neighbour[faceI], points[faceI][qI])
                );
        }
    }

    forAll(mesh_.boundary(), patchI)
    {
        const labelUList& faceCells = mesh_.boundary()[patchI].faceCells();
        const label start = mesh_.boundaryMesh()[patchI].start();
        forAll(faceCells, patchFaceI)
        {
            const label faceI = start + patchFaceI;
            forAll(points[faceI], qI)
            {
                result[faceI][qI] = polynomialGradient
                (
                    coefficients,
                    faceCells[patchFaceI],
                    points[faceI][qI]
                );
            }
        }
    }
}


void compactVariationalReconstruction::cellGradients
(
    const List<vectorField>& coefficients,
    tensorField& result
) const
{
    if (result.size() != mesh_.nCells())
    {
        FatalErrorInFunction
            << "Expected a tensor for every cell" << abort(FatalError);
    }

    forAll(result, cellI)
    {
        result[cellI] = polynomialGradient
        (
            coefficients,
            cellI,
            mesh_.C()[cellI]
        );
    }
}


void compactVariationalReconstruction::reconstructionResidual
(
    const vectorField& cellAverages,
    const List<vectorField>& coefficients,
    const PtrList<CompactListList<vector>>& boundaryValues,
    List<vectorField>& result
) const
{
    checkState(cellAverages, coefficients);

    if (boundaryValues.size() != mesh_.boundary().size())
    {
        FatalErrorInFunction
            << "Expected boundary values for " << mesh_.boundary().size()
            << " patches, received " << boundaryValues.size()
            << abort(FatalError);
    }

    result.setSize(nQuadraticCoefficients);
    forAll(result, coeffI)
    {
        result[coeffI].setSize(mesh_.nCells());
        result[coeffI] = vector::zero;
    }

    const CompactListList<point>& points =
        variationalQuadrature_.faceQuadPoints();
    const CompactListList<scalar>& weights =
        variationalQuadrature_.faceQuadWeights();
    const labelUList& owner = mesh_.owner();
    const labelUList& neighbour = mesh_.neighbour();
    const vectorField& centres = mesh_.C();
    const vectorField& faceAreas = mesh_.Sf();
    const scalarField& magFaceAreas = mesh_.magSf();

    for (label faceI = 0; faceI < mesh_.nInternalFaces(); ++faceI)
    {
        const label cellP = owner[faceI];
        const label cellN = neighbour[faceI];
        const scalar d = mag(centres[cellN] - centres[cellP]);
        const vector n = faceAreas[faceI]/magFaceAreas[faceI];

        forAll(points[faceI], qI)
        {
            const BasisRows rowsP = basisRows(cellP, points[faceI][qI], d, n);
            const BasisRows rowsN = basisRows(cellN, points[faceI][qI], d, n);

            vector jump0 = cellAverages[cellP] - cellAverages[cellN];
            vector jump1 = vector::zero;
            vector jump2 = vector::zero;

            forAll(coefficients, coeffI)
            {
                jump0 +=
                    coefficients[coeffI][cellP]*rowsP.value[coeffI]
                  - coefficients[coeffI][cellN]*rowsN.value[coeffI];
                jump1 +=
                    coefficients[coeffI][cellP]
                   *rowsP.normalGradient[coeffI]
                  - coefficients[coeffI][cellN]
                   *rowsN.normalGradient[coeffI];
                jump2 +=
                    coefficients[coeffI][cellP]
                   *rowsP.normalHessian[coeffI]
                  - coefficients[coeffI][cellN]
                   *rowsN.normalHessian[coeffI];
            }

            const scalar scale = weights[faceI][qI]/d;
            forAll(coefficients, coeffI)
            {
                result[coeffI][cellP] += scale
                   *(
                        jump0*rowsP.value[coeffI]
                      + jump1*rowsP.normalGradient[coeffI]
                      + jump2*rowsP.normalHessian[coeffI]
                    );
                result[coeffI][cellN] -= scale
                   *(
                        jump0*rowsN.value[coeffI]
                      + jump1*rowsN.normalGradient[coeffI]
                      + jump2*rowsN.normalHessian[coeffI]
                    );
            }
        }
    }

    forAll(mesh_.boundary(), patchI)
    {
        if (isA<emptyFvPatch>(mesh_.boundary()[patchI]))
        {
            continue;
        }

        const labelUList& faceCells = mesh_.boundary()[patchI].faceCells();
        const label start = mesh_.boundaryMesh()[patchI].start();
        const CompactListList<vector>& patchValues = boundaryValues[patchI];

        if (patchValues.size() != faceCells.size())
        {
            FatalErrorInFunction
                << "Boundary value addressing mismatch on patch "
                << mesh_.boundary()[patchI].name() << abort(FatalError);
        }

        forAll(faceCells, patchFaceI)
        {
            const label faceI = start + patchFaceI;
            const label cellP = faceCells[patchFaceI];
            const scalar d = mag(mesh_.Cf()[faceI] - centres[cellP]);

            if (patchValues[patchFaceI].size() != points[faceI].size())
            {
                FatalErrorInFunction
                    << "Boundary quadrature value count mismatch on patch "
                    << mesh_.boundary()[patchI].name() << ", face "
                    << patchFaceI << abort(FatalError);
            }

            forAll(points[faceI], qI)
            {
                const FixedList<scalar, nQuadraticCoefficients> phi =
                    basisValues(cellP, points[faceI][qI]);
                vector jump = cellAverages[cellP] - patchValues[patchFaceI][qI];

                forAll(coefficients, coeffI)
                {
                    jump += coefficients[coeffI][cellP]*phi[coeffI];
                }

                const scalar scale = weights[faceI][qI]/d;
                forAll(coefficients, coeffI)
                {
                    result[coeffI][cellP] += scale*jump*phi[coeffI];
                }
            }
        }
    }
}


void compactVariationalReconstruction::reconstructionResidual
(
    const volVectorField& displacement,
    const List<vectorField>& coefficients,
    List<vectorField>& result
) const
{
    const CompactListList<point>& points =
        variationalQuadrature_.faceQuadPoints();
    autoPtr<PtrList<CompactListList<vector>>> tBoundaryValues
    (
        new PtrList<CompactListList<vector>>(mesh_.boundary().size())
    );
    PtrList<CompactListList<vector>>& boundaryValues = tBoundaryValues();

    forAll(mesh_.boundary(), patchI)
    {
        const fvPatch& patch = mesh_.boundary()[patchI];
        const label start = patch.start();
        labelList sizes(patch.size(), 0);
        forAll(sizes, patchFaceI)
        {
            sizes[patchFaceI] = points[start + patchFaceI].size();
        }

        CompactListList<point> patchPoints(sizes);
        forAll(patch, patchFaceI)
        {
            const label faceI = start + patchFaceI;
            forAll(points[faceI], qI)
            {
                patchPoints[patchFaceI][qI] = points[faceI][qI];
            }
        }

        if (isA<emptyFvPatch>(patch))
        {
            boundaryValues.set
            (
                patchI,
                new CompactListList<vector>(sizes)
            );
        }
        else if
        (
            isA<fixedDisplacementFvPatchVectorField>
            (
                displacement.boundaryField()[patchI]
            )
        )
        {
            const fixedDisplacementFvPatchVectorField& fixedPatch =
                refCast<const fixedDisplacementFvPatchVectorField>
                (
                    displacement.boundaryField()[patchI]
                );
            autoPtr<CompactListList<vector>> tValues =
                fixedPatch.evaluateQuadrature(patchPoints);
            boundaryValues.set(patchI, tValues.ptr());
        }
        else
        {
            FatalErrorInFunction
                << typeName << " supports only fixedDisplacement-derived and "
                << "empty displacement patches in this proof of concept. "
                << "Patch " << patch.name() << " has field type "
                << displacement.boundaryField()[patchI].type()
                << abort(FatalError);
        }
    }

    reconstructionResidual
    (
        displacement.primitiveField(),
        coefficients,
        boundaryValues,
        result
    );
}


void compactVariationalReconstruction::coefficientOperator
(
    const List<vectorField>& coefficients,
    List<vectorField>& result
) const
{
    vectorField zeroCellAverages(mesh_.nCells(), vector::zero);
    const CompactListList<point>& points =
        variationalQuadrature_.faceQuadPoints();
    PtrList<CompactListList<vector>> zeroBoundaryValues
    (
        mesh_.boundary().size()
    );

    forAll(mesh_.boundary(), patchI)
    {
        const fvPatch& patch = mesh_.boundary()[patchI];
        labelList sizes(patch.size(), 0);
        forAll(sizes, patchFaceI)
        {
            sizes[patchFaceI] = points[patch.start() + patchFaceI].size();
        }
        zeroBoundaryValues.set
        (
            patchI,
            new CompactListList<vector>(sizes, vector::zero)
        );
    }

    reconstructionResidual
    (
        zeroCellAverages,
        coefficients,
        zeroBoundaryValues,
        result
    );
}


void compactVariationalReconstruction::cellValueCoeffsAtPoint
(
    const label,
    const point&,
    UList<scalar>&
) const
{
    FatalErrorInFunction
        << "LS-style value coefficients are undefined for " << typeName
        << abort(FatalError);
}


const leastSquaresStencil& compactVariationalReconstruction::stencil() const
{
    FatalErrorInFunction
        << "An LS stencil is undefined for " << typeName << abort(FatalError);
    return unusedStencilPtr_();
}


const CompactListList<label>&
compactVariationalReconstruction::faceGradStencil() const
{
    FatalErrorInFunction
        << "LS face-gradient addressing is undefined for " << typeName
        << abort(FatalError);
    return unusedFaceStencilPtr_();
}


const List<CompactListList<vector>>&
compactVariationalReconstruction::faceGradCoeffs() const
{
    FatalErrorInFunction
        << "LS face-gradient coefficients are undefined for " << typeName
        << abort(FatalError);
    return unusedFaceCoeffsPtr_();
}


void compactVariationalReconstruction::clear() const
{
    mechanicsQuadrature_.clear();
    variationalQuadrature_.clear();
    clearFaceCentreValueCoeffs();
    calculateCellGeometry();
}


scalar compactVariationalReconstruction::valueAtPoint
(
    const volScalarField&,
    const label,
    const point&
) const
{
    FatalErrorInFunction
        << "Use polynomialValue with explicit algebraic coefficients for "
        << typeName << abort(FatalError);
    return 0.0;
}


vector compactVariationalReconstruction::valueAtPoint
(
    const volVectorField&,
    const label,
    const point&
) const
{
    FatalErrorInFunction
        << "Use polynomialValue with explicit algebraic coefficients for "
        << typeName << abort(FatalError);
    return vector::zero;
}


void compactVariationalReconstruction::fGrad
(
    const volScalarField&,
    CompactListList<vector>&
) const
{
    FatalErrorInFunction
        << "Use mechanicsFaceGradients with explicit algebraic coefficients "
        << "for " << typeName << abort(FatalError);
}


void compactVariationalReconstruction::fGrad
(
    const volVectorField&,
    CompactListList<tensor>&
) const
{
    FatalErrorInFunction
        << "Use mechanicsFaceGradients with explicit algebraic coefficients "
        << "for " << typeName << abort(FatalError);
}


autoPtr<CompactListList<scalar>>
compactVariationalReconstruction::patchFaceQuadValues
(
    const volScalarField&,
    const label
) const
{
    FatalErrorInFunction
        << "Scalar patch reconstruction is undefined for " << typeName
        << abort(FatalError);
    return autoPtr<CompactListList<scalar>>();
}


autoPtr<CompactListList<vector>>
compactVariationalReconstruction::patchFaceQuadValues
(
    const volVectorField&,
    const label
) const
{
    FatalErrorInFunction
        << "Use the supplied-point displacement boundary API for " << typeName
        << abort(FatalError);
    return autoPtr<CompactListList<vector>>();
}


tmp<volVectorField> compactVariationalReconstruction::grad
(
    const volScalarField&
) const
{
    FatalErrorInFunction
        << "Use explicit algebraic coefficients for " << typeName
        << abort(FatalError);
    return tmp<volVectorField>();
}


tmp<volTensorField> compactVariationalReconstruction::grad
(
    const volVectorField&
) const
{
    FatalErrorInFunction
        << "Use cellGradients with explicit algebraic coefficients for "
        << typeName << abort(FatalError);
    return tmp<volTensorField>();
}


tmp<volSymmTensorField> compactVariationalReconstruction::secondGrad
(
    const volScalarField&
) const
{
    FatalErrorInFunction
        << "Use explicit algebraic coefficients for " << typeName
        << abort(FatalError);
    return tmp<volSymmTensorField>();
}


autoPtr<List<symmTensor3rdOrder>>
compactVariationalReconstruction::thirdGrad
(
    const volScalarField&
) const
{
    FatalErrorInFunction
        << "Third derivatives are unsupported for quadratic " << typeName
        << abort(FatalError);
    return autoPtr<List<symmTensor3rdOrder>>();
}

} // End namespace Foam

// ************************************************************************* //
