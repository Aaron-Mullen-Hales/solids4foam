/*---------------------------------------------------------------------------*\
License
    This file is part of solids4foam.

    solids4foam is free software: you can redistribute it and/or modify it
    under the terms of the GNU General Public License as published by the
    Free Software Foundation, either version 3 of the License, or (at your
    option) any later version.
\*---------------------------------------------------------------------------*/

#include "compactVariationalReconstruction.H"
#include "solidTractionFvPatchVectorField.H"
#include "addToRunTimeSelectionTable.H"
#include "emptyFvPatchFields.H"
#include "fixedDisplacementFvPatchVectorField.H"
#include "compatibilityFunctions.H"

namespace Foam
{

defineTypeNameAndDebug(compactVariationalReconstruction, 0);
addToRunTimeSelectionTable
(
    leastSquaresScheme,
    compactVariationalReconstruction,
    dictionary
);

const label compactVariationalReconstruction::maxPolynomialOrder;
const label compactVariationalReconstruction::maxCoefficients;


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


scalar compactVariationalReconstruction::fallingFactorial
(
    const label m,
    const label k
)
{
    if (k > m)
    {
        return 0.0;
    }

    scalar result = 1.0;
    for (label i = 0; i < k; ++i)
    {
        result *= scalar(m - i);
    }

    return result;
}


scalar compactVariationalReconstruction::intPow
(
    const scalar x,
    const label k
)
{
    scalar result = 1.0;
    for (label i = 0; i < k; ++i)
    {
        result *= x;
    }

    return result;
}


namespace
{
    // Index of the symmetric second-moment component for directions i <= j
    // (XX XY XZ YY YZ ZZ) and of the third-moment component for i <= j <= k
    // (xxx xxy xxz xyy xyz xzz yyy yyz yzz zzz)
    label symm2Index(const label i, const label j)
    {
        static const label idx[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
        return idx[i][j];
    }

    label symm3Index(const label i, const label j, const label k)
    {
        label index = 0;
        for (label a = 0; a < 3; ++a)
        {
            for (label b = a; b < 3; ++b)
            {
                for (label c = b; c < 3; ++c)
                {
                    if (a == i && b == j && c == k)
                    {
                        return index;
                    }
                    ++index;
                }
            }
        }
        return -1;
    }

    // Sorted direction list of the monomial x^m y^n z^l (m+n+l = 2 or 3)
    labelList monomialDirections(const label m, const label n, const label l)
    {
        labelList dirs;
        for (label i = 0; i < m; ++i) dirs.append(0);
        for (label i = 0; i < n; ++i) dirs.append(1);
        for (label i = 0; i < l; ++i) dirs.append(2);
        return dirs;
    }
}


void compactVariationalReconstruction::generateExponents()
{
    if (nD_ == 3)
    {
        // Graded order, lexicographically descending (m, n, l) within each
        // degree: x, y, z, x^2, xy, xz, y^2, yz, z^2, ...
        exponents_.setSize(nCoefficients_);
        label index = 0;
        for (label degree = 1; degree <= polynomialOrder_; ++degree)
        {
            for (label m = degree; m >= 0; --m)
            {
                for (label n = degree - m; n >= 0; --n)
                {
                    exponents_[index][0] = m;
                    exponents_[index][1] = n;
                    exponents_[index][2] = degree - m - n;
                    ++index;
                }
            }
        }
        if (index != nCoefficients_)
        {
            FatalErrorInFunction
                << "Generated " << index << " monomials but expected "
                << nCoefficients_ << abort(FatalError);
        }
        return;
    }

    // Graded order with the x power descending within each degree:
    // p=2: x, y, x^2, xy, y^2; p=3 appends x^3, x^2y, xy^2, y^3
    exponents_.setSize(nCoefficients_);

    label index = 0;
    for (label degree = 1; degree <= polynomialOrder_; ++degree)
    {
        for (label m = degree; m >= 0; --m)
        {
            exponents_[index][0] = m;
            exponents_[index][1] = degree - m;
            exponents_[index][2] = 0;
            ++index;
        }
    }

    if (index != nCoefficients_)
    {
        FatalErrorInFunction
            << "Generated " << index << " monomials but expected "
            << nCoefficients_ << abort(FatalError);
    }
}


void compactVariationalReconstruction::calculateCellGeometry() const
{
    halfWidths_.setSize(mesh_.nCells());
    cellMoments_.setSize(mesh_.nCells());

    const pointField& points = mesh_.points();
    const cellList& cells = mesh_.cells();
    // Moments of the degree-2 and degree-3 monomials. Degree-1 monomials
    // have zero mean about the expansion centre, so a linear reconstruction
    // needs neither (and its cell rule, of order 1, could not provide them)
    const List<symmTensor>* secondMomentsPtr = nullptr;
    const List<symmTensor3rdOrder>* thirdMomentsPtr = nullptr;

    if (polynomialOrder_ >= 2)
    {
        secondMomentsPtr = &mechanicsQuadrature_.secondOrderCellMoments();
    }

    if (polynomialOrder_ >= 3)
    {
        thirdMomentsPtr = &mechanicsQuadrature_.thirdOrderCellMoments();
    }

    forAll(cells, cellI)
    {
        const labelList cellPointLabels(mesh_.cellPoints(cellI));

        if (nD_ == 3)
        {
            boundBox bb(points, cellPointLabels, false);
            const vector delta(0.5*bb.span());
            if (cmptMin(delta) <= VSMALL)
            {
                FatalErrorInFunction
                    << "Cell " << cellI << " has invalid half-widths "
                    << delta << abort(FatalError);
            }
            halfWidths_[cellI] = delta;
            basisList& moments = cellMoments_[cellI];
            moments = Zero;
            forAll(exponents_, coeffI)
            {
                const label m = exponents_[coeffI][0];
                const label n = exponents_[coeffI][1];
                const label l = exponents_[coeffI][2];
                const scalar scaling =
                    intPow(delta.x(), m)*intPow(delta.y(), n)
                   *intPow(delta.z(), l);
                const labelList dirs(monomialDirections(m, n, l));
                if (dirs.size() == 2)
                {
                    moments[coeffI] =
                        (*secondMomentsPtr)[cellI].component
                        (
                            symm2Index(dirs[0], dirs[1])
                        )/scaling;
                }
                else if (dirs.size() == 3)
                {
                    moments[coeffI] =
                        (*thirdMomentsPtr)[cellI].component
                        (
                            symm3Index(dirs[0], dirs[1], dirs[2])
                        )/scaling;
                }
            }
            continue;
        }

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

        // Dimensionless moments mean(delta_x^m delta_y^n). The physical
        // moments are volume-normalised central moments about mesh.C(), so
        // the first-order moments vanish and the higher ones are divided by
        // Delta_x^m Delta_y^n
        basisList& moments = cellMoments_[cellI];
        moments = Zero;

        forAll(exponents_, coeffI)
        {
            const label m = exponents_[coeffI][0];
            const label n = exponents_[coeffI][1];
            const scalar scaling = intPow(deltaX, m)*intPow(deltaY, n);

            if (m + n == 2)
            {
                const symmTensor& M = (*secondMomentsPtr)[cellI];
                const scalar physical =
                    (m == 2) ? M.xx() : (m == 1) ? M.xy() : M.yy();
                moments[coeffI] = physical/scaling;
            }
            else if (m + n == 3)
            {
                const symmTensor3rdOrder& M = (*thirdMomentsPtr)[cellI];
                const scalar physical =
                    (m == 3) ? M.xxx()
                  : (m == 2) ? M.xxy()
                  : (m == 1) ? M.xyy()
                  : M.yyy();
                moments[coeffI] = physical/scaling;
            }
        }
    }
}


template<class Type>
void compactVariationalReconstruction::checkState
(
    const Field<Type>& cellAverages,
    const List<Field<Type>>& coefficients
) const
{
    if (cellAverages.size() != mesh_.nCells())
    {
        FatalErrorInFunction
            << "Expected " << mesh_.nCells() << " cell averages, received "
            << cellAverages.size() << abort(FatalError);
    }

    if (coefficients.size() != nCoefficients_)
    {
        FatalErrorInFunction
            << "Expected " << nCoefficients_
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
    nD_(mesh.nGeometricD() == 3 ? 3 : 2),
    nCoefficients_(nNonConstantMonomials(polynomialOrder_, nD_)),
    functionalLengthPower_
    (
        dict.lookupOrDefault<label>("functionalLengthPower", -1)
    ),
    exponents_(),
    mechanicsQuadrature_(mesh, polynomialOrder_, polynomialOrder_ - 1),
    variationalQuadrature_(mesh, polynomialOrder_, 2*polynomialOrder_),
    halfWidths_(mesh.nCells(), vector::zero),
    cellMoments_(mesh.nCells()),
    attachedVectorStatePtr_(nullptr),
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

    if
    (
        mesh.nGeometricD() != 3
     && (mesh.nGeometricD() != 2 || mesh.solutionD()[vector::Z] != -1)
    )
    {
        FatalErrorInFunction
            << typeName << " requires a 3-D mesh or a 2-D mesh with z empty"
            << abort(FatalError);
    }

    // polynomialOrder 1 is accepted here; the solid model must then add its
    // momentum stabilisation (checked by compactVariationalState): with
    // linear cell polynomials the face gradient (mean of the owner and
    // neighbour gradients) vanishes for the odd-even displacement mode.
    // Without stabilisation, on the 3-D finite-strain MMS (2026-12-14), the
    // N5 error was 18x that of the second-order scheme and N10, N15 did not
    // converge. From degree 2 the quadratic terms give that mode a non-zero
    // face gradient
    if (polynomialOrder_ < 1 || polynomialOrder_ > maxPolynomialOrder)
    {
        FatalErrorInFunction
            << typeName << " currently supports polynomialOrder 1, 2 or 3; "
            << "received " << polynomialOrder_ << abort(FatalError);
    }

    if (nCoefficients_ > maxCoefficients)
    {
        FatalErrorInFunction
            << "Internal coefficient-count inconsistency"
            << abort(FatalError);
    }

    if (functionalLengthPower_ != -1 && functionalLengthPower_ != 1)
    {
        FatalErrorInFunction
            << "functionalLengthPower must be -1 (Wang, w/d) or 1 (w d); "
            << "received " << functionalLengthPower_ << abort(FatalError);
    }

    if (functionalLengthPower_ != -1)
    {
        Info<< typeName << ": functional face weight w_q d^"
            << functionalLengthPower_ << endl;
    }

    generateExponents();
    calculateCellGeometry();
}


compactVariationalReconstruction::~compactVariationalReconstruction()
{}


compactVariationalReconstruction::basisList
compactVariationalReconstruction::basisValues
(
    const label cellI,
    const point& x
) const
{
    const vector& c = mechanicsQuadrature_.quadratureCentroids()[cellI];
    const scalar deltaX = (x.x() - c.x())/halfWidths_[cellI].x();
    const scalar deltaY = (x.y() - c.y())/halfWidths_[cellI].y();
    const basisList& moments = cellMoments_[cellI];

    basisList phi(Zero);

    if (nD_ == 3)
    {
        const scalar deltaZ = (x.z() - c.z())/halfWidths_[cellI].z();
        forAll(exponents_, coeffI)
        {
            phi[coeffI] =
                intPow(deltaX, exponents_[coeffI][0])
               *intPow(deltaY, exponents_[coeffI][1])
               *intPow(deltaZ, exponents_[coeffI][2])
              - moments[coeffI];
        }
        return phi;
    }

    forAll(exponents_, coeffI)
    {
        phi[coeffI] =
            intPow(deltaX, exponents_[coeffI][0])
           *intPow(deltaY, exponents_[coeffI][1])
          - moments[coeffI];
    }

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

    const vector& c = mechanicsQuadrature_.quadratureCentroids()[cellI];
    const scalar scaleX = halfWidths_[cellI].x();
    const scalar scaleY = halfWidths_[cellI].y();
    const scalar deltaX = (x.x() - c.x())/scaleX;
    const scalar deltaY = (x.y() - c.y())/scaleY;

    BasisRows rows;
    forAll(rows.row, r)
    {
        rows.row[r] = Zero;
    }

    rows.row[0] = basisValues(cellI, x);

    // d^r/dn^r = sum_{a=0}^{r} C(r,a) n_x^a n_y^(r-a) d^r/(dx^a dy^(r-a)),
    // with d^a/dx^a delta_x^m = m!/(m-a)! delta_x^(m-a)/Delta_x^a. The
    // binomial coefficients are the chain rule of the normal derivative,
    // not additional weights. Each row carries Wang's d^r/r! factor.
    scalar dPowerOverFactorial = 1.0;

    for (label r = 1; r <= polynomialOrder_; ++r)
    {
        dPowerOverFactorial *= d/scalar(r);

        if (nD_ == 3)
        {
            // d^r/dn^r = sum_{a+b+c=r} r!/(a! b! c!) n_x^a n_y^b n_z^c
            //            d^r/(dx^a dy^b dz^c)
            const scalar scaleZ = halfWidths_[cellI].z();
            const scalar deltaZ = (x.z() - c.z())/scaleZ;
            forAll(exponents_, coeffI)
            {
                const label m = exponents_[coeffI][0];
                const label n_ = exponents_[coeffI][1];
                const label l = exponents_[coeffI][2];
                scalar derivative = 0.0;
                for (label a = 0; a <= min(r, m); ++a)
                {
                    for (label b = 0; b <= min(r - a, n_); ++b)
                    {
                        const label cc = r - a - b;
                        if (cc > l)
                        {
                            continue;
                        }
                        const scalar multinomial =
                            fallingFactorial(r, r)
                           /(fallingFactorial(a, a)*fallingFactorial(b, b)
                            *fallingFactorial(cc, cc));
                        derivative +=
                            multinomial
                           *intPow(n.x(), a)*intPow(n.y(), b)*intPow(n.z(), cc)
                           *fallingFactorial(m, a)*fallingFactorial(n_, b)
                           *fallingFactorial(l, cc)
                           *intPow(deltaX, m - a)*intPow(deltaY, n_ - b)
                           *intPow(deltaZ, l - cc)
                           /(intPow(scaleX, a)*intPow(scaleY, b)
                            *intPow(scaleZ, cc));
                    }
                }
                rows.row[r][coeffI] = dPowerOverFactorial*derivative;
            }
            continue;
        }

        forAll(exponents_, coeffI)
        {
            const label m = exponents_[coeffI][0];
            const label n_ = exponents_[coeffI][1];
            scalar derivative = 0.0;

            for (label a = 0; a <= r; ++a)
            {
                const label b = r - a;

                if (a > m || b > n_)
                {
                    continue;
                }

                const scalar binomial =
                    fallingFactorial(r, a)/fallingFactorial(a, a);

                derivative +=
                    binomial
                   *intPow(n.x(), a)*intPow(n.y(), b)
                   *fallingFactorial(m, a)*fallingFactorial(n_, b)
                   *intPow(deltaX, m - a)*intPow(deltaY, n_ - b)
                   /(intPow(scaleX, a)*intPow(scaleY, b));
            }

            rows.row[r][coeffI] = dPowerOverFactorial*derivative;
        }
    }

    return rows;
}


template<class Type>
Type compactVariationalReconstruction::polynomialValueImpl
(
    const Field<Type>& cellAverages,
    const List<Field<Type>>& coefficients,
    const label cellI,
    const point& x
) const
{
    checkState(cellAverages, coefficients);
    const basisList phi = basisValues(cellI, x);

    Type value = cellAverages[cellI];
    forAll(coefficients, coeffI)
    {
        value += coefficients[coeffI][cellI]*phi[coeffI];
    }
    return value;
}


vector compactVariationalReconstruction::polynomialValue
(
    const vectorField& cellAverages,
    const List<vectorField>& coefficients,
    const label cellI,
    const point& x
) const
{
    return polynomialValueImpl(cellAverages, coefficients, cellI, x);
}


scalar compactVariationalReconstruction::polynomialValue
(
    const scalarField& cellAverages,
    const List<scalarField>& coefficients,
    const label cellI,
    const point& x
) const
{
    return polynomialValueImpl(cellAverages, coefficients, cellI, x);
}


tensor compactVariationalReconstruction::polynomialGradient
(
    const List<vectorField>& coefficients,
    const label cellI,
    const point& x
) const
{
    if (coefficients.size() != nCoefficients_)
    {
        FatalErrorInFunction
            << "Expected " << nCoefficients_ << " coefficient fields"
            << abort(FatalError);
    }

    const vector& c = mechanicsQuadrature_.quadratureCentroids()[cellI];
    const scalar scaleX = halfWidths_[cellI].x();
    const scalar scaleY = halfWidths_[cellI].y();
    const scalar deltaX = (x.x() - c.x())/scaleX;
    const scalar deltaY = (x.y() - c.y())/scaleY;

    vector duDx = vector::zero;
    vector duDy = vector::zero;

    if (nD_ == 3)
    {
        const scalar scaleZ = halfWidths_[cellI].z();
        const scalar deltaZ = (x.z() - c.z())/scaleZ;
        vector duDz = vector::zero;
        forAll(exponents_, coeffI)
        {
            const label m = exponents_[coeffI][0];
            const label n = exponents_[coeffI][1];
            const label l = exponents_[coeffI][2];
            const vector& a = coefficients[coeffI][cellI];
            if (m > 0)
            {
                duDx += a*scalar(m)*intPow(deltaX, m - 1)*intPow(deltaY, n)
                   *intPow(deltaZ, l)/scaleX;
            }
            if (n > 0)
            {
                duDy += a*scalar(n)*intPow(deltaX, m)*intPow(deltaY, n - 1)
                   *intPow(deltaZ, l)/scaleY;
            }
            if (l > 0)
            {
                duDz += a*scalar(l)*intPow(deltaX, m)*intPow(deltaY, n)
                   *intPow(deltaZ, l - 1)/scaleZ;
            }
        }
        // (grad D)_ij = d_i D_j: rows are the derivative directions
        return tensor(duDx, duDy, duDz);
    }

    forAll(exponents_, coeffI)
    {
        const label m = exponents_[coeffI][0];
        const label n = exponents_[coeffI][1];
        const vector& a = coefficients[coeffI][cellI];

        if (m > 0)
        {
            duDx += a*scalar(m)*intPow(deltaX, m - 1)*intPow(deltaY, n)/scaleX;
        }

        if (n > 0)
        {
            duDy += a*scalar(n)*intPow(deltaX, m)*intPow(deltaY, n - 1)/scaleY;
        }
    }

    // OpenFOAM convention: (grad D)_ij = d_i D_j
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
            mechanicsQuadrature_.quadratureCentroids()[cellI]
        );
    }
}


scalar compactVariationalReconstruction::monomialMean
(
    const label cellI,
    const label m,
    const label n,
    const label l
) const
{
    if (m < 0 || n < 0 || l < 0)
    {
        return 0.0;
    }

    if (m + n + l == 0)
    {
        return 1.0;
    }

    if (m + n + l == 1)
    {
        // the expansion centre is the centroid of the quadrature region
        return 0.0;
    }

    forAll(exponents_, coeffI)
    {
        if
        (
            exponents_[coeffI][0] == m && exponents_[coeffI][1] == n
         && exponents_[coeffI][2] == l
        )
        {
            return cellMoments_[cellI][coeffI];
        }
    }

    FatalErrorInFunction
        << "No stored cell moment for delta_x^" << m << " delta_y^" << n
        << abort(FatalError);

    return 0.0;
}


tensor compactVariationalReconstruction::cellAverageGradient
(
    const List<vectorField>& coefficients,
    const label cellI
) const
{
    if (coefficients.size() != nCoefficients_)
    {
        FatalErrorInFunction
            << "Expected " << nCoefficients_ << " coefficient fields"
            << abort(FatalError);
    }

    const scalar scaleX = halfWidths_[cellI].x();
    const scalar scaleY = halfWidths_[cellI].y();

    vector duDx = vector::zero;
    vector duDy = vector::zero;

    if (nD_ == 3)
    {
        const scalar scaleZ = halfWidths_[cellI].z();
        vector duDz = vector::zero;
        forAll(exponents_, coeffI)
        {
            const label m = exponents_[coeffI][0];
            const label n = exponents_[coeffI][1];
            const label l = exponents_[coeffI][2];
            const vector& a = coefficients[coeffI][cellI];
            if (m > 0)
            {
                duDx += a*scalar(m)*monomialMean(cellI, m - 1, n, l)/scaleX;
            }
            if (n > 0)
            {
                duDy += a*scalar(n)*monomialMean(cellI, m, n - 1, l)/scaleY;
            }
            if (l > 0)
            {
                duDz += a*scalar(l)*monomialMean(cellI, m, n, l - 1)/scaleZ;
            }
        }
        return tensor(duDx, duDy, duDz);
    }

    // mean(d/dx delta_x^m delta_y^n) = m mean(delta_x^(m-1) delta_y^n)/Dx:
    // the constant shift of the zero-mean basis has no gradient
    forAll(exponents_, coeffI)
    {
        const label m = exponents_[coeffI][0];
        const label n = exponents_[coeffI][1];
        const vector& a = coefficients[coeffI][cellI];

        if (m > 0)
        {
            duDx += a*scalar(m)*monomialMean(cellI, m - 1, n)/scaleX;
        }

        if (n > 0)
        {
            duDy += a*scalar(n)*monomialMean(cellI, m, n - 1)/scaleY;
        }
    }

    // OpenFOAM convention: (grad D)_ij = d_i D_j
    tensor gradient = tensor::zero;
    gradient.xx() = duDx.x();
    gradient.xy() = duDx.y();
    gradient.xz() = duDx.z();
    gradient.yx() = duDy.x();
    gradient.yy() = duDy.y();
    gradient.yz() = duDy.z();
    return gradient;
}


void compactVariationalReconstruction::cellAverageGradients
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
        result[cellI] = cellAverageGradient(coefficients, cellI);
    }
}


template<class Type>
void compactVariationalReconstruction::reconstructionResidualImpl
(
    const Field<Type>& cellAverages,
    const List<Field<Type>>& coefficients,
    const PtrList<CompactListList<Type>>& boundaryValues,
    List<Field<Type>>& result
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

    result.setSize(nCoefficients_);
    forAll(result, coeffI)
    {
        result[coeffI].setSize(mesh_.nCells());
        result[coeffI] = pTraits<Type>::zero;
    }

    const CompactListList<point>& points =
        variationalQuadrature_.faceQuadPoints();
    const CompactListList<scalar>& weights =
        variationalQuadrature_.faceQuadWeights();
    const labelUList& owner = mesh_.owner();
    const labelUList& neighbour = mesh_.neighbour();
    const vectorField& centres = mesh_.C();
    const vectorField& faceCentres = mesh_.faceCentres();
    const vectorField& faceAreas = mesh_.faceAreas();
    const label nRows = polynomialOrder_ + 1;

    for (label faceI = 0; faceI < mesh_.nInternalFaces(); ++faceI)
    {
        const label cellP = owner[faceI];
        const label cellN = neighbour[faceI];
        const scalar d = mag(centres[cellN] - centres[cellP]);
        const vector n = faceAreas[faceI]/mag(faceAreas[faceI]);

        forAll(points[faceI], qI)
        {
            const BasisRows rowsP = basisRows(cellP, points[faceI][qI], d, n);
            const BasisRows rowsN = basisRows(cellN, points[faceI][qI], d, n);

            // Jumps of the value and of the weighted normal derivatives
            FixedList<Type, maxPolynomialOrder + 1> jump(pTraits<Type>::zero);
            jump[0] = cellAverages[cellP] - cellAverages[cellN];

            for (label r = 0; r < nRows; ++r)
            {
                forAll(coefficients, coeffI)
                {
                    jump[r] +=
                        coefficients[coeffI][cellP]*rowsP.row[r][coeffI]
                      - coefficients[coeffI][cellN]*rowsN.row[r][coeffI];
                }
            }

            const scalar scale =
                functionalFaceScale(weights[faceI][qI], d);
            forAll(coefficients, coeffI)
            {
                Type contributionP = pTraits<Type>::zero;
                Type contributionN = pTraits<Type>::zero;

                for (label r = 0; r < nRows; ++r)
                {
                    contributionP += jump[r]*rowsP.row[r][coeffI];
                    contributionN += jump[r]*rowsN.row[r][coeffI];
                }

                result[coeffI][cellP] += scale*contributionP;
                result[coeffI][cellN] -= scale*contributionN;
            }
        }
    }

    forAll(mesh_.boundary(), patchI)
    {
        // An unset entry marks a patch without prescribed values: such a
        // patch contributes no term to the functional (one-sided closure)
        if
        (
            isA<emptyFvPatch>(mesh_.boundary()[patchI])
         || !boundaryValues.set(patchI)
        )
        {
            continue;
        }

        const labelUList& faceCells = mesh_.boundary()[patchI].faceCells();
        const label start = mesh_.boundaryMesh()[patchI].start();
        const CompactListList<Type>& patchValues = boundaryValues[patchI];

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
            const scalar d = mag(faceCentres[faceI] - centres[cellP]);

            if (patchValues[patchFaceI].size() != points[faceI].size())
            {
                FatalErrorInFunction
                    << "Boundary quadrature value count mismatch on patch "
                    << mesh_.boundary()[patchI].name() << ", face "
                    << patchFaceI << abort(FatalError);
            }

            forAll(points[faceI], qI)
            {
                const basisList phi = basisValues(cellP, points[faceI][qI]);
                Type jump = cellAverages[cellP] - patchValues[patchFaceI][qI];

                forAll(coefficients, coeffI)
                {
                    jump += coefficients[coeffI][cellP]*phi[coeffI];
                }

                const scalar scale =
                    functionalFaceScale(weights[faceI][qI], d);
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
    const vectorField& cellAverages,
    const List<vectorField>& coefficients,
    const PtrList<CompactListList<vector>>& boundaryValues,
    List<vectorField>& result
) const
{
    reconstructionResidualImpl
    (
        cellAverages,
        coefficients,
        boundaryValues,
        result
    );
}


void compactVariationalReconstruction::reconstructionResidual
(
    const scalarField& cellAverages,
    const List<scalarField>& coefficients,
    const PtrList<CompactListList<scalar>>& boundaryValues,
    List<scalarField>& result
) const
{
    reconstructionResidualImpl
    (
        cellAverages,
        coefficients,
        boundaryValues,
        result
    );
}


void compactVariationalReconstruction::reconstructionResidual
(
    const scalarField& cellAverages,
    const List<scalarField>& coefficients,
    List<scalarField>& result
) const
{
    // No prescribed values on any patch
    const PtrList<CompactListList<scalar>> noBoundaryValues
    (
        mesh_.boundary().size()
    );

    reconstructionResidualImpl
    (
        cellAverages,
        coefficients,
        noBoundaryValues,
        result
    );
}


autoPtr<PtrList<CompactListList<vector>>>
compactVariationalReconstruction::displacementBoundaryValues
(
    const volVectorField& displacement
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
        else if
        (
            isA<solidTractionFvPatchVectorField>
            (
                displacement.boundaryField()[patchI]
            )
        )
        {
            // Traction boundary: no displacement value is prescribed, so the
            // patch contributes no term to the functional. The entry is
            // left unset and the boundary cells are closed by their
            // internal faces
        }
        else
        {
            FatalErrorInFunction
                << typeName << " supports only fixedDisplacement-derived, "
                << "solidTraction-derived and empty displacement patches. "
                << "Patch " << patch.name() << " has field type "
                << displacement.boundaryField()[patchI].type()
                << abort(FatalError);
        }
    }

    return tBoundaryValues;
}


void compactVariationalReconstruction::reconstructionResidual
(
    const volVectorField& displacement,
    const List<vectorField>& coefficients,
    List<vectorField>& result
) const
{
    autoPtr<PtrList<CompactListList<vector>>> tBoundaryValues =
        displacementBoundaryValues(displacement);

    reconstructionResidual
    (
        displacement.primitiveField(),
        coefficients,
        tBoundaryValues(),
        result
    );
}


void compactVariationalReconstruction::calcZeroResidualWeights() const
{
    const label nFaces = mesh_.nInternalFaces();
    zeroResidualWeightsPPtr_.reset(new scalarField(nFaces*nCoefficients_, 0.0));
    zeroResidualWeightsNPtr_.reset(new scalarField(nFaces*nCoefficients_, 0.0));
    scalarField& wP = zeroResidualWeightsPPtr_();
    scalarField& wN = zeroResidualWeightsNPtr_();

    const CompactListList<point>& points =
        variationalQuadrature_.faceQuadPoints();
    const CompactListList<scalar>& weights =
        variationalQuadrature_.faceQuadWeights();
    const labelUList& owner = mesh_.owner();
    const labelUList& neighbour = mesh_.neighbour();
    const vectorField& centres = mesh_.C();

    for (label faceI = 0; faceI < nFaces; ++faceI)
    {
        const label cellP = owner[faceI];
        const label cellN = neighbour[faceI];
        const scalar d = mag(centres[cellN] - centres[cellP]);

        forAll(points[faceI], qI)
        {
            const basisList phiP = basisValues(cellP, points[faceI][qI]);
            const basisList phiN = basisValues(cellN, points[faceI][qI]);
            const scalar scale = functionalFaceScale(weights[faceI][qI], d);

            for (label coeffI = 0; coeffI < nCoefficients_; ++coeffI)
            {
                wP[faceI*nCoefficients_ + coeffI] += scale*phiP[coeffI];
                wN[faceI*nCoefficients_ + coeffI] += scale*phiN[coeffI];
            }
        }
    }
}


void compactVariationalReconstruction::reconstructionResidualAtZero
(
    const volVectorField& displacement,
    List<vectorField>& result
) const
{
    if (!zeroResidualWeightsPPtr_.valid())
    {
        calcZeroResidualWeights();
    }
    const scalarField& wP = zeroResidualWeightsPPtr_();
    const scalarField& wN = zeroResidualWeightsNPtr_();

    const vectorField& cellAverages = displacement.primitiveField();
    result.setSize(nCoefficients_);
    forAll(result, coeffI)
    {
        result[coeffI].setSize(mesh_.nCells());
        result[coeffI] = vector::zero;
    }

    // Internal faces: R_k(P) += wP_k (D_P - D_N), R_k(N) -= wN_k (D_P - D_N)
    const labelUList& owner = mesh_.owner();
    const labelUList& neighbour = mesh_.neighbour();
    for (label faceI = 0; faceI < mesh_.nInternalFaces(); ++faceI)
    {
        const label cellP = owner[faceI];
        const label cellN = neighbour[faceI];
        const vector jump = cellAverages[cellP] - cellAverages[cellN];
        const label offset = faceI*nCoefficients_;

        for (label coeffI = 0; coeffI < nCoefficients_; ++coeffI)
        {
            result[coeffI][cellP] += wP[offset + coeffI]*jump;
            result[coeffI][cellN] -= wN[offset + coeffI]*jump;
        }
    }

    // Boundary faces with prescribed values: as reconstructionResidualImpl
    // with zero coefficients
    autoPtr<PtrList<CompactListList<vector>>> tBoundaryValues =
        displacementBoundaryValues(displacement);
    const PtrList<CompactListList<vector>>& boundaryValues = tBoundaryValues();

    const CompactListList<point>& points =
        variationalQuadrature_.faceQuadPoints();
    const CompactListList<scalar>& weights =
        variationalQuadrature_.faceQuadWeights();
    const vectorField& centres = mesh_.C();
    const vectorField& faceCentres = mesh_.faceCentres();

    forAll(mesh_.boundary(), patchI)
    {
        if
        (
            isA<emptyFvPatch>(mesh_.boundary()[patchI])
         || !boundaryValues.set(patchI)
        )
        {
            continue;
        }

        const labelUList& faceCells = mesh_.boundary()[patchI].faceCells();
        const label start = mesh_.boundaryMesh()[patchI].start();
        const CompactListList<vector>& patchValues = boundaryValues[patchI];

        forAll(faceCells, patchFaceI)
        {
            const label faceI = start + patchFaceI;
            const label cellP = faceCells[patchFaceI];
            const scalar d = mag(faceCentres[faceI] - centres[cellP]);

            forAll(points[faceI], qI)
            {
                const basisList phi = basisValues(cellP, points[faceI][qI]);
                const vector jump =
                    cellAverages[cellP] - patchValues[patchFaceI][qI];
                const scalar scale =
                    functionalFaceScale(weights[faceI][qI], d);

                for (label coeffI = 0; coeffI < nCoefficients_; ++coeffI)
                {
                    result[coeffI][cellP] += scale*jump*phi[coeffI];
                }
            }
        }
    }
}


void compactVariationalReconstruction::functionalCellAverageGradient
(
    const scalarField& cellAverages,
    const List<scalarField>& coefficients,
    scalarField& result
) const
{
    checkState(cellAverages, coefficients);

    result.setSize(mesh_.nCells());
    result = 0.0;

    const CompactListList<point>& points =
        variationalQuadrature_.faceQuadPoints();
    const CompactListList<scalar>& weights =
        variationalQuadrature_.faceQuadWeights();
    const labelUList& owner = mesh_.owner();
    const labelUList& neighbour = mesh_.neighbour();
    const vectorField& centres = mesh_.C();

    for (label faceI = 0; faceI < mesh_.nInternalFaces(); ++faceI)
    {
        const label cellP = owner[faceI];
        const label cellN = neighbour[faceI];
        const scalar d = mag(centres[cellN] - centres[cellP]);

        forAll(points[faceI], qI)
        {
            const basisList phiP = basisValues(cellP, points[faceI][qI]);
            const basisList phiN = basisValues(cellN, points[faceI][qI]);

            scalar jump = cellAverages[cellP] - cellAverages[cellN];
            forAll(coefficients, coeffI)
            {
                jump +=
                    coefficients[coeffI][cellP]*phiP[coeffI]
                  - coefficients[coeffI][cellN]*phiN[coeffI];
            }

            const scalar flux =
                functionalFaceScale(weights[faceI][qI], d)*jump;
            result[cellP] += flux;
            result[cellN] -= flux;
        }
    }
}


tmp<scalarField>
compactVariationalReconstruction::functionalFaceWeights() const
{
    tmp<scalarField> tResult(new scalarField(mesh_.nInternalFaces(), 0.0));
    scalarField& result = tResult.ref();

    const CompactListList<scalar>& weights =
        variationalQuadrature_.faceQuadWeights();
    const labelUList& owner = mesh_.owner();
    const labelUList& neighbour = mesh_.neighbour();
    const vectorField& centres = mesh_.C();

    forAll(result, faceI)
    {
        const scalar d =
            mag(centres[neighbour[faceI]] - centres[owner[faceI]]);

        forAll(weights[faceI], qI)
        {
            result[faceI] += functionalFaceScale(weights[faceI][qI], d);
        }
    }

    return tResult;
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


void compactVariationalReconstruction::faceCentreValues
(
    const volScalarField&,
    surfaceScalarField&,
    surfaceScalarField&
) const
{
    FatalErrorInFunction
        << "Face-centre values of a scalar field are not available from "
        << typeName << ": only the displacement coefficients are attached"
        << abort(FatalError);
}


void compactVariationalReconstruction::faceCentreValues
(
    const volVectorField& vf,
    surfaceVectorField& ownerValues,
    surfaceVectorField& neighbourValues
) const
{
    // Each side's own cell polynomial at the face centre. valueAtPoint
    // checks that the displacement coefficients are attached
    const vectorField& Cf = mesh_.faceCentres();
    const labelUList& owner = mesh_.owner();
    const labelUList& neighbour = mesh_.neighbour();

    vectorField& ownerI = Foam::primitiveFieldRef(ownerValues);
    vectorField& neighbourI = Foam::primitiveFieldRef(neighbourValues);

    for (label faceI = 0; faceI < mesh_.nInternalFaces(); ++faceI)
    {
        ownerI[faceI] = valueAtPoint(vf, owner[faceI], Cf[faceI]);
        neighbourI[faceI] = valueAtPoint(vf, neighbour[faceI], Cf[faceI]);
    }

    auto& ownerBoundary = Foam::boundaryFieldRef(ownerValues);
    auto& neighbourBoundary = Foam::boundaryFieldRef(neighbourValues);

    forAll(mesh_.boundary(), patchI)
    {
        const fvPatch& patch = mesh_.boundary()[patchI];
        const labelUList& faceCells = patch.faceCells();
        vectorField& patchOwner = ownerBoundary[patchI];

        forAll(patch, patchFaceI)
        {
            patchOwner[patchFaceI] = valueAtPoint
            (
                vf,
                faceCells[patchFaceI],
                Cf[patch.start() + patchFaceI]
            );
        }

        // No second cell on a physical boundary (serial only, so there are
        // no processor patches)
        neighbourBoundary[patchI] = patchOwner;
    }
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
    const volVectorField& vf,
    const label cellID,
    const point& x
) const
{
    if (attachedVectorStatePtr_)
    {
        // Valid for the field whose coefficients are attached, i.e. the
        // displacement unknown of the owning solid model
        return polynomialValue
        (
            vf.primitiveField(),
            *attachedVectorStatePtr_,
            cellID,
            x
        );
    }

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
        << "Third derivatives are unsupported for " << typeName
        << abort(FatalError);
    return autoPtr<List<symmTensor3rdOrder>>();
}

} // End namespace Foam

// ************************************************************************* //
