/*---------------------------------------------------------------------------*\
Application
    Test-compactVariationalReconstruction

Description
    Exactness and operator checks for the 2-D p=2 Wang-2017 compact
    variational reconstruction.
\*---------------------------------------------------------------------------*/

#include "fvCFD.H"
#include "compactVariationalReconstruction.H"
#include "emptyFvPatchFields.H"
#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

using namespace Foam;

namespace
{

struct quadraticPolynomial
{
    vector c0;
    vector cx;
    vector cy;
    vector cxx;
    vector cxy;
    vector cyy;

    vector value(const point& p) const
    {
        return c0 + cx*p.x() + cy*p.y() + cxx*sqr(p.x())
             + cxy*p.x()*p.y() + cyy*sqr(p.y());
    }

    tensor gradient(const point& p) const
    {
        const vector ddx = cx + 2.0*cxx*p.x() + cxy*p.y();
        const vector ddy = cy + cxy*p.x() + 2.0*cyy*p.y();
        tensor result = tensor::zero;
        result.xx() = ddx.x();
        result.xy() = ddx.y();
        result.xz() = ddx.z();
        result.yx() = ddy.x();
        result.yy() = ddy.y();
        result.yz() = ddy.z();
        return result;
    }
};


void exactState
(
    const fvMesh& mesh,
    const compactVariationalReconstruction& reconstruction,
    const quadraticPolynomial& polynomial,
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

    cellAverages.setSize(mesh.nCells());
    coefficients.setSize
    (
        compactVariationalReconstruction::nQuadraticCoefficients
    );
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

        coefficients[compactVariationalReconstruction::linearX][cellI] =
            deltaX
           *(
                polynomial.cx
              + 2.0*polynomial.cxx*c.x()
              + polynomial.cxy*c.y()
            );
        coefficients[compactVariationalReconstruction::linearY][cellI] =
            deltaY
           *(
                polynomial.cy
              + polynomial.cxy*c.x()
              + 2.0*polynomial.cyy*c.y()
            );
        coefficients[compactVariationalReconstruction::quadraticXX][cellI] =
            sqr(deltaX)*polynomial.cxx;
        coefficients[compactVariationalReconstruction::quadraticXY][cellI] =
            deltaX*deltaY*polynomial.cxy;
        coefficients[compactVariationalReconstruction::quadraticYY][cellI] =
            sqr(deltaY)*polynomial.cyy;
    }

    const CompactListList<point>& facePoints =
        reconstruction.variationalQuadrature().faceQuadPoints();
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


void testPolynomial
(
    const word& name,
    const fvMesh& mesh,
    const compactVariationalReconstruction& reconstruction,
    const quadraticPolynomial& polynomial,
    scalar& residualError,
    scalar& gradientError,
    FixedList<scalar, 9>& gradientComponentErrors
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

    List<vectorField> residual;
    reconstruction.reconstructionResidual
    (
        cellAverages,
        coefficients,
        boundaryValues,
        residual
    );
    residualError = maxResidual(residual);

    gradientError = 0.0;
    gradientComponentErrors = 0.0;
    const CompactListList<point>& facePoints =
        reconstruction.variationalQuadrature().faceQuadPoints();
    const cellList& cells = mesh.cells();
    forAll(cells, cellI)
    {
        const cell& cellFaces = cells[cellI];
        forAll(cellFaces, localFaceI)
        {
            const label faceI = cellFaces[localFaceI];
            forAll(facePoints[faceI], qI)
            {
                const tensor actual = reconstruction.polynomialGradient
                (
                    coefficients,
                    cellI,
                    facePoints[faceI][qI]
                );
                const tensor analytical = polynomial.gradient
                (
                    facePoints[faceI][qI]
                );
                gradientError = max
                (
                    gradientError,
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

                forAll(gradientComponentErrors, componentI)
                {
                    gradientComponentErrors[componentI] = max
                    (
                        gradientComponentErrors[componentI],
                        mag
                        (
                            actualComponents[componentI]
                          - analyticalComponents[componentI]
                        )
                    );
                }
            }
        }
    }

    Info<< name << ": max |R_rec| = " << residualError
        << ", max gradient error = " << gradientError << nl
        << "    component errors [xx xy xz yx yy yz zx zy zz] = "
        << gradientComponentErrors << nl;
}

} // End anonymous namespace


int main(int argc, char *argv[])
{
    #include "setRootCase.H"
    #include "createTime.H"
    #include "createMesh.H"

    dictionary dict;
    dict.add("polynomialOrder", 2);
    boolList includePatch(mesh.boundary().size(), true);
    compactVariationalReconstruction reconstruction
    (
        mesh,
        includePatch,
        dict
    );

    const vectorField halfWidthsBeforeClear(reconstruction.halfWidths());
    const vectorField momentsBeforeClear(reconstruction.normalisedMoments());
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
        geometryRefreshError = max
        (
            geometryRefreshError,
            mag
            (
                reconstruction.normalisedMoments()[cellI]
              - momentsBeforeClear[cellI]
            )
        );
    }
    Info<< "geometry cache refresh error = " << geometryRefreshError << nl;

    if
    (
        reconstruction.quadrature().cellOrder() != 2
     || reconstruction.quadrature().faceOrder() != 1
     || reconstruction.variationalQuadrature().faceOrder() < 4
    )
    {
        FatalErrorInFunction
            << "Unexpected mechanics or variational quadrature orders"
            << abort(FatalError);
    }

    const quadraticPolynomial constant
    {
        vector(0.7, -0.4, 0.0),
        vector::zero,
        vector::zero,
        vector::zero,
        vector::zero,
        vector::zero
    };

    const quadraticPolynomial linear
    {
        vector(0.7, -0.4, 0.0),
        vector(1.2, -0.8, 0.0),
        vector(-0.3, 1.1, 0.0),
        vector::zero,
        vector::zero,
        vector::zero
    };

    const quadraticPolynomial quadratic
    {
        vector(0.7, -0.4, 0.0),
        vector(1.2, -0.8, 0.0),
        vector(-0.3, 1.1, 0.0),
        vector(0.9, -0.2, 0.0),
        vector(-0.6, 0.75, 0.0),
        vector(0.35, -1.05, 0.0)
    };

    // Purely skew off-diagonal gradient: d(v)/dx=-3 and d(u)/dy=2.
    // A transposed vector-gradient implementation swaps xy and yx and must
    // therefore fail this test component-by-component.
    const quadraticPolynomial orientation
    {
        vector(0.1, -0.2, 0.0),
        vector(0.0, -3.0, 0.0),
        vector(2.0, 0.0, 0.0),
        vector::zero,
        vector::zero,
        vector::zero
    };

    scalar constantResidual = 0.0;
    scalar constantGradient = 0.0;
    scalar linearResidual = 0.0;
    scalar linearGradient = 0.0;
    scalar quadraticResidual = 0.0;
    scalar quadraticGradient = 0.0;
    scalar orientationResidual = 0.0;
    scalar orientationGradient = 0.0;
    FixedList<scalar, 9> constantGradientComponents(0.0);
    FixedList<scalar, 9> linearGradientComponents(0.0);
    FixedList<scalar, 9> quadraticGradientComponents(0.0);
    FixedList<scalar, 9> orientationGradientComponents(0.0);

    testPolynomial
    (
        "constant",
        mesh,
        reconstruction,
        constant,
        constantResidual,
        constantGradient,
        constantGradientComponents
    );
    testPolynomial
    (
        "linear",
        mesh,
        reconstruction,
        linear,
        linearResidual,
        linearGradient,
        linearGradientComponents
    );
    testPolynomial
    (
        "quadratic",
        mesh,
        reconstruction,
        quadratic,
        quadraticResidual,
        quadraticGradient,
        quadraticGradientComponents
    );
    testPolynomial
    (
        "orientation",
        mesh,
        reconstruction,
        orientation,
        orientationResidual,
        orientationGradient,
        orientationGradientComponents
    );

    vectorField cellAverages;
    List<vectorField> coefficients;
    PtrList<CompactListList<vector>> boundaryValues;
    exactState
    (
        mesh,
        reconstruction,
        quadratic,
        cellAverages,
        coefficients,
        boundaryValues
    );
    coefficients[compactVariationalReconstruction::quadraticXY][0].x() +=
        1.0e-4;
    List<vectorField> perturbedResidual;
    reconstruction.reconstructionResidual
    (
        cellAverages,
        coefficients,
        boundaryValues,
        perturbedResidual
    );
    const scalar perturbationResidual = maxResidual(perturbedResidual);
    Info<< "perturbed quadratic: max |R_rec| = "
        << perturbationResidual << nl;

    const label nCells = mesh.nCells();
    const label nCoeff =
        compactVariationalReconstruction::nQuadraticCoefficients;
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

    Info<< "A_rec relative symmetry error = " << symmetryRelativeError << nl
        << "A_rec eigenvalue range = [" << minEigenvalue << ", "
        << maxEigenvalue << "]" << nl;

    const scalar exactTolerance = 1.0e-10;
    if
    (
        constantResidual > exactTolerance
     || geometryRefreshError > exactTolerance
     || linearResidual > exactTolerance
     || quadraticResidual > exactTolerance
     || orientationResidual > exactTolerance
     || constantGradient > exactTolerance
     || linearGradient > exactTolerance
     || quadraticGradient > exactTolerance
     || orientationGradient > exactTolerance
    )
    {
        FatalErrorInFunction
            << "Exact polynomial reproduction failed"
            << abort(FatalError);
    }

    if (perturbationResidual <= 100.0*exactTolerance)
    {
        FatalErrorInFunction
            << "Coefficient perturbation was not detected"
            << abort(FatalError);
    }

    if (symmetryRelativeError > 1.0e-12)
    {
        FatalErrorInFunction
            << "A_rec is unexpectedly nonsymmetric"
            << abort(FatalError);
    }

    if (minEigenvalue <= 1.0e-12*max(maxEigenvalue, SMALL))
    {
        FatalErrorInFunction
            << "A_rec is unexpectedly non-positive-definite"
            << abort(FatalError);
    }

    Info<< "compact variational reconstruction checks passed" << nl;
    return 0;
}

// ************************************************************************* //
