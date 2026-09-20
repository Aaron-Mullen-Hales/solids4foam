/*---------------------------------------------------------------------------*\
Application
    Test-compactVariationalReconstruction

Description
    Exactness and operator checks for the 2-D p=2 and p=3 Wang-2017 compact
    variational reconstruction.

    For each polynomial order the utility checks, on a 2x2 blockMesh:
      - the mechanics and variational quadrature orders and the Gauss rule
        actually selected for the variational face integrals;
      - the dimensionless cell moments against the closed-form values for
        the rectangular cells, including the odd-moment cancellations;
      - reproduction of constant, linear, quadratic and (p=3) general cubic
        vector polynomials: reconstruction residual, gradient in the
        OpenFOAM (grad D)_ij = d_i D_j convention, and the weighted normal
        derivatives of orders 1..p at every variational face point;
      - a skew-gradient polynomial that a transposed gradient cannot pass;
      - the response to a single perturbed coefficient;
      - symmetry and positive definiteness of the assembled coefficient
        operator A_rec, which is also written to A_rec_p<order>.txt for an
        independent comparison.
\*---------------------------------------------------------------------------*/

#include "fvCFD.H"
#include "compactVariationalReconstruction.H"
#include "emptyFvPatchFields.H"
#include "OFstream.H"
#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

using namespace Foam;

namespace
{

//- Monomial exponents of a general cubic: 1, x, y, x^2, xy, y^2, x^3, x^2y,
//  xy^2, y^3
static const label nMonomials = 10;
static const label monomialExponents[nMonomials][2] =
{
    {0, 0}, {1, 0}, {0, 1}, {2, 0}, {1, 1}, {0, 2},
    {3, 0}, {2, 1}, {1, 2}, {0, 3}
};


scalar intPow(const scalar x, const label k)
{
    scalar result = 1.0;
    for (label i = 0; i < k; ++i)
    {
        result *= x;
    }
    return result;
}


scalar fallingFactorial(const label m, const label k)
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


//- Vector-valued polynomial u(x,y) = sum_k c_k x^m_k y^n_k
struct polynomialField
{
    FixedList<vector, nMonomials> c;

    //- d^(a+b)u/dx^a dy^b at p
    vector derivative(const point& p, const label a, const label b) const
    {
        vector result = vector::zero;
        forAll(c, k)
        {
            const label m = monomialExponents[k][0];
            const label n = monomialExponents[k][1];
            if (a > m || b > n)
            {
                continue;
            }
            result +=
                c[k]
               *fallingFactorial(m, a)*fallingFactorial(n, b)
               *intPow(p.x(), m - a)*intPow(p.y(), n - b);
        }
        return result;
    }

    vector value(const point& p) const
    {
        return derivative(p, 0, 0);
    }

    //- OpenFOAM convention: (grad u)_ij = d_i u_j
    tensor gradient(const point& p) const
    {
        const vector ddx = derivative(p, 1, 0);
        const vector ddy = derivative(p, 0, 1);
        tensor result = tensor::zero;
        result.xx() = ddx.x();
        result.xy() = ddx.y();
        result.xz() = ddx.z();
        result.yx() = ddy.x();
        result.yy() = ddy.y();
        result.yz() = ddy.z();
        return result;
    }

    //- r-th directional derivative along n: sum_a C(r,a) n_x^a n_y^(r-a)
    //  d^r u/dx^a dy^(r-a)
    vector normalDerivative
    (
        const point& p,
        const vector& n,
        const label r
    ) const
    {
        vector result = vector::zero;
        for (label a = 0; a <= r; ++a)
        {
            const label b = r - a;
            const scalar binomial =
                fallingFactorial(r, a)/fallingFactorial(a, a);
            result +=
                binomial*intPow(n.x(), a)*intPow(n.y(), b)*derivative(p, a, b);
        }
        return result;
    }
};


//- Exact cell averages and scaled coefficients of a polynomial of degree
//  no greater than the reconstruction order: a_(m,n) = Delta_x^m Delta_y^n
//  d^(m+n)u/dx^m dy^n (x_P) / (m! n!)
void exactState
(
    const fvMesh& mesh,
    const compactVariationalReconstruction& reconstruction,
    const polynomialField& polynomial,
    vectorField& cellAverages,
    List<vectorField>& coefficients,
    PtrList<CompactListList<vector>>& boundaryValues
)
{
    const fvMeshQuadrature& cellQuadrature = reconstruction.quadrature();
    const CompactListList<point>& cellPoints =
        cellQuadrature.cellQuadPoints();
    const CompactListList<scalar>& cellWeights =
        cellQuadrature.cellQuadWeights();
    const vectorField& centres = mesh.C();
    const vectorField& halfWidths = reconstruction.halfWidths();
    const List<FixedList<label, 2>>& exponents = reconstruction.exponents();

    cellAverages.setSize(mesh.nCells());
    coefficients.setSize(reconstruction.nCoefficients());
    forAll(coefficients, coeffI)
    {
        coefficients[coeffI].setSize(mesh.nCells());
        coefficients[coeffI] = vector::zero;
    }

    forAll(cellAverages, cellI)
    {
        cellAverages[cellI] = vector::zero;
        forAll(cellPoints[cellI], qI)
        {
            cellAverages[cellI] +=
                cellWeights[cellI][qI]*polynomial.value(cellPoints[cellI][qI]);
        }
        cellAverages[cellI] /= mesh.V()[cellI];

        const point& c = centres[cellI];
        const scalar deltaX = halfWidths[cellI].x();
        const scalar deltaY = halfWidths[cellI].y();

        forAll(exponents, coeffI)
        {
            const label m = exponents[coeffI][0];
            const label n = exponents[coeffI][1];
            coefficients[coeffI][cellI] =
                intPow(deltaX, m)*intPow(deltaY, n)
               *polynomial.derivative(c, m, n)
               /(fallingFactorial(m, m)*fallingFactorial(n, n));
        }
    }

    const CompactListList<point>& facePoints =
        reconstruction.variationalQuadrature().faceQuadPoints();
    boundaryValues.clear();
    boundaryValues.setSize(mesh.boundary().size());
    forAll(mesh.boundary(), patchI)
    {
        const fvPatch& patch = mesh.boundary()[patchI];
        labelList sizes(patch.size(), 0);
        forAll(sizes, patchFaceI)
        {
            sizes[patchFaceI] = facePoints[patch.start() + patchFaceI].size();
        }

        boundaryValues.set
        (
            patchI,
            new CompactListList<vector>(sizes, vector::zero)
        );

        if (!isA<emptyFvPatch>(patch))
        {
            forAll(patch, patchFaceI)
            {
                const label faceI = patch.start() + patchFaceI;
                forAll(facePoints[faceI], qI)
                {
                    boundaryValues[patchI][patchFaceI][qI] =
                        polynomial.value(facePoints[faceI][qI]);
                }
            }
        }
    }
}


scalar maxResidual(const List<vectorField>& residual)
{
    scalar result = 0.0;
    forAll(residual, coeffI)
    {
        forAll(residual[coeffI], cellI)
        {
            result = max(result, mag(residual[coeffI][cellI]));
        }
    }
    return result;
}


struct exactnessResult
{
    scalar residual;
    scalar gradient;
    FixedList<scalar, 9> gradientComponents;
    FixedList<scalar, 4> normalDerivative;
    scalar value;
};


//- Check reproduction of a polynomial whose degree does not exceed the
//  reconstruction order
exactnessResult testPolynomial
(
    const word& name,
    const fvMesh& mesh,
    const compactVariationalReconstruction& reconstruction,
    const polynomialField& polynomial
)
{
    vectorField cellAverages;
    List<vectorField> coefficients;
    PtrList<CompactListList<vector>> boundaryValues;
    exactState
    (
        mesh,
        reconstruction,
        polynomial,
        cellAverages,
        coefficients,
        boundaryValues
    );

    exactnessResult result;
    result.residual = 0.0;
    result.gradient = 0.0;
    result.gradientComponents = 0.0;
    result.normalDerivative = 0.0;
    result.value = 0.0;

    List<vectorField> residual;
    reconstruction.reconstructionResidual
    (
        cellAverages,
        coefficients,
        boundaryValues,
        residual
    );
    result.residual = maxResidual(residual);

    const label order = reconstruction.polynomialOrder();
    const CompactListList<point>& facePoints =
        reconstruction.variationalQuadrature().faceQuadPoints();
    const vectorField& faceAreas = mesh.faceAreas();
    const vectorField& faceCentres = mesh.faceCentres();
    const vectorField& centres = mesh.C();
    const cellList& cells = mesh.cells();

    forAll(cells, cellI)
    {
        const cell& cellFaces = cells[cellI];
        forAll(cellFaces, localFaceI)
        {
            const label faceI = cellFaces[localFaceI];

            if (!facePoints[faceI].size())
            {
                continue;
            }

            const vector n = faceAreas[faceI]/mag(faceAreas[faceI]);

            // Any positive distance may be used for the derivative check;
            // the centroid-to-face distance mimics a boundary face
            const scalar d = mag(faceCentres[faceI] - centres[cellI]);

            forAll(facePoints[faceI], qI)
            {
                const point& x = facePoints[faceI][qI];

                result.value = max
                (
                    result.value,
                    mag
                    (
                        reconstruction.polynomialValue
                        (
                            cellAverages,
                            coefficients,
                            cellI,
                            x
                        )
                      - polynomial.value(x)
                    )
                );

                const tensor actual = reconstruction.polynomialGradient
                (
                    coefficients,
                    cellI,
                    x
                );
                const tensor analytical = polynomial.gradient(x);
                result.gradient = max
                (
                    result.gradient,
                    mag(actual - analytical)
                );

                const scalar actualComponents[9] =
                {
                    actual.xx(), actual.xy(), actual.xz(),
                    actual.yx(), actual.yy(), actual.yz(),
                    actual.zx(), actual.zy(), actual.zz()
                };
                const scalar analyticalComponents[9] =
                {
                    analytical.xx(), analytical.xy(), analytical.xz(),
                    analytical.yx(), analytical.yy(), analytical.yz(),
                    analytical.zx(), analytical.zy(), analytical.zz()
                };

                forAll(result.gradientComponents, componentI)
                {
                    result.gradientComponents[componentI] = max
                    (
                        result.gradientComponents[componentI],
                        mag
                        (
                            actualComponents[componentI]
                          - analyticalComponents[componentI]
                        )
                    );
                }

                // Weighted normal derivatives (d^r/r!) d^r u/dn^r from the
                // Wang rows applied to the exact coefficients
                const compactVariationalReconstruction::BasisRows rows =
                    reconstruction.basisRows(cellI, x, d, n);

                scalar dPowerOverFactorial = 1.0;
                for (label r = 1; r <= order; ++r)
                {
                    dPowerOverFactorial *= d/scalar(r);

                    vector reconstructed = vector::zero;
                    forAll(coefficients, coeffI)
                    {
                        reconstructed +=
                            coefficients[coeffI][cellI]*rows.row[r][coeffI];
                    }

                    const vector expected =
                        dPowerOverFactorial
                       *polynomial.normalDerivative(x, n, r);

                    result.normalDerivative[r] = max
                    (
                        result.normalDerivative[r],
                        mag(reconstructed - expected)
                    );
                }
            }
        }
    }

    Info<< name << ": max |R_rec| = " << result.residual
        << ", max value error = " << result.value
        << ", max gradient error = " << result.gradient << nl
        << "    gradient component errors [xx xy xz yx yy yz zx zy zz] = "
        << result.gradientComponents << nl
        << "    weighted normal derivative errors [-, r=1, r=2, r=3] = "
        << result.normalDerivative << nl;

    return result;
}


//- Closed-form dimensionless moments of a rectangle centred on its centroid
scalar rectangleMoment(const label m, const label n)
{
    // mean of delta^m over [-1,1] is 1/(m+1) for even m and zero otherwise
    const scalar mx = (m % 2 == 0) ? 1.0/scalar(m + 1) : 0.0;
    const scalar my = (n % 2 == 0) ? 1.0/scalar(n + 1) : 0.0;
    return mx*my;
}


//- Run all checks for one polynomial order; return false on failure
bool runOrder(const fvMesh& mesh, const label order)
{
    Info<< nl << "==== polynomialOrder " << order << " ====" << nl;

    dictionary dict;
    dict.add("polynomialOrder", order);
    boolList includePatch(mesh.boundary().size(), true);
    compactVariationalReconstruction reconstruction
    (
        mesh,
        includePatch,
        dict
    );

    const label nCoeff = reconstruction.nCoefficients();
    Info<< "coefficients per component = " << nCoeff << nl
        << "monomial exponents = " << reconstruction.exponents() << nl;

    // Quadrature orders and the rules actually selected
    label variationalFacePoints = 0;
    label mechanicsFacePoints = 0;
    {
        const CompactListList<point>& variationalPoints =
            reconstruction.variationalQuadrature().faceQuadPoints();
        const CompactListList<point>& mechanicsPoints =
            reconstruction.quadrature().faceQuadPoints();
        forAll(variationalPoints, faceI)
        {
            if (variationalPoints[faceI].size())
            {
                variationalFacePoints = variationalPoints[faceI].size();
                mechanicsFacePoints = mechanicsPoints[faceI].size();
                break;
            }
        }
    }

    Info<< "mechanics quadrature (cell, face) = ("
        << reconstruction.quadrature().cellOrder() << ", "
        << reconstruction.quadrature().faceOrder() << ")" << nl
        << "variational face quadrature requested order = "
        << reconstruction.variationalQuadrature().faceOrder()
        << ", Gauss points per edge (mechanics, variational) = ("
        << mechanicsFacePoints << ", " << variationalFacePoints << ")" << nl;

    if
    (
        reconstruction.quadrature().cellOrder() != order
     || reconstruction.quadrature().faceOrder() != order - 1
     || reconstruction.variationalQuadrature().faceOrder() < 2*order
     || 2*variationalFacePoints - 1 < 2*order
    )
    {
        FatalErrorInFunction
            << "Unexpected mechanics or variational quadrature for order "
            << order << abort(FatalError);
    }

    // Geometry cache refresh
    const vectorField halfWidthsBeforeClear(reconstruction.halfWidths());
    const List<compactVariationalReconstruction::basisList>
        momentsBeforeClear(reconstruction.cellMoments());
    reconstruction.clear();
    scalar geometryRefreshError = 0.0;
    forAll(halfWidthsBeforeClear, cellI)
    {
        geometryRefreshError = max
        (
            geometryRefreshError,
            mag
            (
                reconstruction.halfWidths()[cellI]
              - halfWidthsBeforeClear[cellI]
            )
        );
        for (label coeffI = 0; coeffI < nCoeff; ++coeffI)
        {
            geometryRefreshError = max
            (
                geometryRefreshError,
                mag
                (
                    reconstruction.cellMoments()[cellI][coeffI]
                  - momentsBeforeClear[cellI][coeffI]
                )
            );
        }
    }
    Info<< "geometry cache refresh error = " << geometryRefreshError << nl;

    // Dimensionless moments against the rectangle closed form
    scalar momentError = 0.0;
    forAll(mesh.cells(), cellI)
    {
        for (label coeffI = 0; coeffI < nCoeff; ++coeffI)
        {
            const label m = reconstruction.exponents()[coeffI][0];
            const label n = reconstruction.exponents()[coeffI][1];
            momentError = max
            (
                momentError,
                mag
                (
                    reconstruction.cellMoments()[cellI][coeffI]
                  - rectangleMoment(m, n)
                )
            );
        }
    }
    Info<< "cell moments (cell 0) = " << reconstruction.cellMoments()[0]
        << nl << "max moment error against rectangle closed form = "
        << momentError << nl;

    // Test polynomials. The cubic has different coefficients for the two
    // components, every monomial non-zero, and du/dy != dv/dx.
    polynomialField constant;
    constant.c = vector::zero;
    constant.c[0] = vector(0.7, -0.4, 0.0);

    polynomialField linear = constant;
    linear.c[1] = vector(1.2, -0.8, 0.0);
    linear.c[2] = vector(-0.3, 1.1, 0.0);

    polynomialField quadratic = linear;
    quadratic.c[3] = vector(0.9, -0.2, 0.0);
    quadratic.c[4] = vector(-0.6, 0.75, 0.0);
    quadratic.c[5] = vector(0.35, -1.05, 0.0);

    polynomialField cubic = quadratic;
    cubic.c[6] = vector(0.45, -0.35, 0.0);
    cubic.c[7] = vector(-0.8, 0.6, 0.0);
    cubic.c[8] = vector(0.55, -0.9, 0.0);
    cubic.c[9] = vector(-0.25, 0.5, 0.0);

    // Purely skew off-diagonal gradient: d(v)/dx=-3 and d(u)/dy=2. A
    // transposed vector-gradient implementation swaps xy and yx and must
    // therefore fail component-by-component.
    polynomialField orientation;
    orientation.c = vector::zero;
    orientation.c[0] = vector(0.1, -0.2, 0.0);
    orientation.c[1] = vector(0.0, -3.0, 0.0);
    orientation.c[2] = vector(2.0, 0.0, 0.0);

    const scalar exactTolerance = 1.0e-10;
    bool passed = true;

    List<word> names;
    List<polynomialField> polynomials;
    names.append("constant"); polynomials.append(constant);
    names.append("linear"); polynomials.append(linear);
    names.append("quadratic"); polynomials.append(quadratic);
    if (order >= 3)
    {
        names.append("cubic"); polynomials.append(cubic);
    }
    names.append("orientation"); polynomials.append(orientation);

    forAll(polynomials, testI)
    {
        const exactnessResult result = testPolynomial
        (
            names[testI],
            mesh,
            reconstruction,
            polynomials[testI]
        );

        bool ok =
            result.residual <= exactTolerance
         && result.value <= exactTolerance
         && result.gradient <= exactTolerance;
        for (label r = 1; r <= order; ++r)
        {
            ok = ok && result.normalDerivative[r] <= exactTolerance;
        }

        if (!ok)
        {
            Info<< "FAILED: " << names[testI] << nl;
            passed = false;
        }
    }

    // The cubic must not be reproduced by p=2 (sanity check of the test)
    if (order == 2)
    {
        const exactnessResult cubicResult = testPolynomial
        (
            "cubic (expected inexact for p=2)",
            mesh,
            reconstruction,
            cubic
        );
        if (cubicResult.residual <= 100.0*exactTolerance)
        {
            Info<< "FAILED: p=2 unexpectedly reproduced a cubic" << nl;
            passed = false;
        }
    }

    // Perturbed coefficient response on the highest-degree exact polynomial
    {
        vectorField cellAverages;
        List<vectorField> coefficients;
        PtrList<CompactListList<vector>> boundaryValues;
        exactState
        (
            mesh,
            reconstruction,
            (order >= 3) ? cubic : quadratic,
            cellAverages,
            coefficients,
            boundaryValues
        );

        // Coefficient index 3 is delta_x*delta_y for both orders
        coefficients[3][0].x() += 1.0e-4;
        List<vectorField> perturbedResidual;
        reconstruction.reconstructionResidual
        (
            cellAverages,
            coefficients,
            boundaryValues,
            perturbedResidual
        );
        const scalar perturbationResidual = maxResidual(perturbedResidual);
        Info<< "perturbed (a_xy of cell 0 by 1e-4): max |R_rec| = "
            << perturbationResidual << nl;

        if (perturbationResidual <= 100.0*exactTolerance)
        {
            Info<< "FAILED: coefficient perturbation was not detected" << nl;
            passed = false;
        }
    }

    // Assembled coefficient operator (x component)
    const label nCells = mesh.nCells();
    const label nDof = nCells*nCoeff;
    Eigen::MatrixXd A = Eigen::MatrixXd::Zero(nDof, nDof);
    List<vectorField> basisCoefficients(nCoeff);
    forAll(basisCoefficients, coeffI)
    {
        basisCoefficients[coeffI].setSize(nCells);
    }

    for (label column = 0; column < nDof; ++column)
    {
        forAll(basisCoefficients, coeffI)
        {
            basisCoefficients[coeffI] = vector::zero;
        }
        const label cellI = column/nCoeff;
        const label coeffI = column % nCoeff;
        basisCoefficients[coeffI][cellI].x() = 1.0;

        List<vectorField> operatorResult;
        reconstruction.coefficientOperator
        (
            basisCoefficients,
            operatorResult
        );

        for (label rowCellI = 0; rowCellI < nCells; ++rowCellI)
        {
            for (label rowCoeffI = 0; rowCoeffI < nCoeff; ++rowCoeffI)
            {
                A(rowCellI*nCoeff + rowCoeffI, column) =
                    operatorResult[rowCoeffI][rowCellI].x();
            }
        }
    }

    const scalar matrixNorm = A.norm();
    const scalar symmetryRelativeError =
        (A - A.transpose()).norm()/max(matrixNorm, SMALL);
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(A);
    if (eig.info() != Eigen::Success)
    {
        FatalErrorInFunction
            << "A_rec eigensolve failed" << abort(FatalError);
    }
    const scalar minEigenvalue = eig.eigenvalues().minCoeff();
    const scalar maxEigenvalue = eig.eigenvalues().maxCoeff();

    Info<< "A_rec size = " << nDof << ", relative symmetry error = "
        << symmetryRelativeError << nl
        << "A_rec eigenvalue range = [" << minEigenvalue << ", "
        << maxEigenvalue << "]" << nl;

    // Write the operator for the independent comparison
    {
        OFstream os
        (
            mesh.time().path()/("A_rec_p" + Foam::name(order) + ".txt")
        );
        os.precision(16);
        for (label i = 0; i < nDof; ++i)
        {
            for (label j = 0; j < nDof; ++j)
            {
                os << A(i, j) << (j + 1 < nDof ? " " : "");
            }
            os << nl;
        }
    }

    if (geometryRefreshError > exactTolerance)
    {
        Info<< "FAILED: geometry cache refresh" << nl;
        passed = false;
    }

    if (momentError > exactTolerance)
    {
        Info<< "FAILED: cell moments" << nl;
        passed = false;
    }

    if (symmetryRelativeError > 1.0e-12)
    {
        Info<< "FAILED: A_rec is unexpectedly nonsymmetric" << nl;
        passed = false;
    }

    if (minEigenvalue <= 1.0e-12*max(maxEigenvalue, SMALL))
    {
        Info<< "FAILED: A_rec is unexpectedly non-positive-definite" << nl;
        passed = false;
    }

    return passed;
}

} // End anonymous namespace


int main(int argc, char *argv[])
{
    #include "setRootCase.H"
    #include "createTime.H"
    #include "createMesh.H"

    bool passed = true;

    for (label order = 2; order <= 3; ++order)
    {
        passed = runOrder(mesh, order) && passed;
    }

    if (!passed)
    {
        FatalErrorInFunction
            << "compact variational reconstruction checks failed"
            << abort(FatalError);
    }

    Info<< nl << "compact variational reconstruction checks passed" << nl;
    return 0;
}

// ************************************************************************* //
