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

\*---------------------------------------------------------------------------*/

#include "linGeomTotalDispSolid.H"
#include "fvm.H"
#include "fvc.H"
#include "fvMatrices.H"
#include "addToRunTimeSelectionTable.H"
#include "solidTractionFvPatchVectorField.H"
#include "fixedDisplacementZeroShearFvPatchVectorField.H"
#include "symmetryFvPatchFields.H"
#include "compatibilityFunctions.H"
#include "hofvm.H"
#include "fixedDisplacementFvPatchVectorField.H"
#include "petscErrorHandling.H"
#include "kExactLeastSquares.H"
#include "emptyFvPatch.H"


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace solidModels
{

// * * * * * * * * * * * * * * Static Data Members * * * * * * * * * * * * * //

defineTypeNameAndDebug(linGeomTotalDispSolid, 0);
addToRunTimeSelectionTable(solidModel, linGeomTotalDispSolid, dictionary);


// * * * * * * * * * * *  Private Member Functions * * * * * * * * * * * * * //

const compactVariationalReconstruction&
linGeomTotalDispSolid::compactReconstruction() const
{
    const leastSquaresScheme& reconstruction = displacementLeastSquares();

    if (!isA<compactVariationalReconstruction>(reconstruction))
    {
        FatalErrorInFunction
            << "Expected reconstruction type "
            << compactVariationalReconstruction::typeName << ", found "
            << reconstruction.type() << abort(FatalError);
    }

    return refCast<const compactVariationalReconstruction>(reconstruction);
}


const compactVariationalReconstruction&
linGeomTotalDispSolid::compactPressureReconstruction() const
{
    const leastSquaresScheme& reconstruction = pressureLeastSquares();

    if (!isA<compactVariationalReconstruction>(reconstruction))
    {
        FatalErrorInFunction
            << "Expected pressure reconstruction type "
            << compactVariationalReconstruction::typeName << ", found "
            << reconstruction.type() << abort(FatalError);
    }

    return refCast<const compactVariationalReconstruction>(reconstruction);
}


const pressureProjectionDefect&
linGeomTotalDispSolid::projectionDefect() const
{
    if (!projectionDefectPtr_.valid())
    {
        const dictionary coeffs
        (
            solidModelDict().subOrEmptyDict("pressureProjectionDefectCoeffs")
        );

        // Defaults from the pressure reconstruction
        label order = 1;
        word method = "lowOrder";
        if (solidModelDict().found("highOrderCoeffs"))
        {
            const dictionary& ho = solidModelDict().subDict("highOrderCoeffs");
            if (ho.found("pressure"))
            {
                const dictionary& pd = ho.subDict("pressure");
                order = pd.lookupOrDefault<label>("polynomialOrder", 1);
                method = pd.lookupOrDefault<word>("type", "lowOrder");
            }
        }
        order = coeffs.lookupOrDefault<label>("order", order);
        const word kind
        (
            coeffs.lookupOrDefault<word>
            (
                "kind",
                (method == "movingLeastSquares" || method == "lowOrder")
              ? "point" : "average"
            )
        );

        projectionDefectPtr_.reset
        (
            new pressureProjectionDefect
            (
                mesh(),
                order,
                kind,
                coeffs.lookupOrDefault<scalar>("ratio", 2.0),
                coeffs.lookupOrDefault<word>("rows", "all"),
                coeffs.lookupOrDefault<word>("patchCells", "all")
            )
        );

        Info<< "Pressure projection-defect penalty: gamma = "
            << pressureProjectionDefect_ << ", order " << order
            << ", kind " << kind << ", rows "
            << projectionDefectPtr_().nRows() << ", patch sizes "
            << projectionDefectPtr_().minStencil() << "-"
            << projectionDefectPtr_().maxStencil()
            << ", max scaled-Vandermonde condition "
            << projectionDefectPtr_().maxCondition() << endl;
    }

    return projectionDefectPtr_();
}


bool linGeomTotalDispSolid::selectCompactPressure() const
{
    if (!compactVariational_ || !solvePressure())
    {
        return false;
    }

    const dictionary& hoDict = solidModelDict().subDict("highOrderCoeffs");

    if (!hoDict.found("pressure"))
    {
        // Low-order face pressure: linear interpolation of the cell values
        return false;
    }

    const word pressureType(hoDict.subDict("pressure").lookup("type"));

    if (pressureType != compactVariationalReconstruction::typeName)
    {
        FatalErrorInFunction
            << "A " << compactVariationalReconstruction::typeName
            << " displacement reconstruction supports only a "
            << compactVariationalReconstruction::typeName
            << " pressure reconstruction, or no highOrderCoeffs.pressure "
            << "entry for the linearly interpolated face pressure. Found "
            << pressureType << abort(FatalError);
    }

    return true;
}


label linGeomTotalDispSolid::calcBlockSize() const
{
    const label nD = solidModel::twoD() ? 2 : 3;

    if (!compactVariational_)
    {
        return solvePressure() ? nD + 1 : nD;
    }

    // [Dx Dy | a1x a1y ... aKx aKy | b1 ... bKp | p]
    label size = 2*(compactReconstruction().nCoefficients() + 1);

    if (solvePressure())
    {
        if (compactPressure_)
        {
            size += compactPressureReconstruction().nCoefficients();
        }

        ++size;
    }

    return size;
}


label linGeomTotalDispSolid::compactPressureOffset() const
{
    return 2*(compactReconstruction().nCoefficients() + 1);
}


scalar linGeomTotalDispSolid::reconstructedPressure
(
    const volScalarField& p,
    const label cellI,
    const point& x
) const
{
    if (compactPressure_)
    {
        return compactPressureReconstruction().polynomialValue
        (
            p.primitiveField(),
            compactPressureCoefficients_,
            cellI,
            x
        );
    }

    // Least-squares type reconstruction (k-exact, moving least squares)
    return pressureLeastSquares().valueAtPoint(p, cellI, x);
}


void linGeomTotalDispSolid::applyQuadraturePressure
(
    const volScalarField& p,
    CompactListList<symmTensor>& sigmaQuad
) const
{
    const fvMesh& mesh = this->mesh();
    const CompactListList<point>& points =
        displacementLeastSquares().quadrature().faceQuadPoints();
    const labelUList& owner = mesh.owner();
    const labelUList& neighbour = mesh.neighbour();

    if (compactPressure_ || lsPressure_)
    {
        // Reconstructed pressure evaluated at the mechanics quadrature
        // points: arithmetic mean of the two traces on internal faces,
        // one-sided trace on boundary faces
        for (label faceI = 0; faceI < mesh.nInternalFaces(); ++faceI)
        {
            forAll(points[faceI], qI)
            {
                const scalar pQ = 0.5
                   *(
                        reconstructedPressure
                        (
                            p, owner[faceI], points[faceI][qI]
                        )
                      + reconstructedPressure
                        (
                            p, neighbour[faceI], points[faceI][qI]
                        )
                    );

                sigmaQuad[faceI][qI] = dev(sigmaQuad[faceI][qI]) - pQ*I;
            }
        }

        forAll(mesh.boundary(), patchI)
        {
            const labelUList& faceCells = mesh.boundary()[patchI].faceCells();
            const label start = mesh.boundaryMesh()[patchI].start();

            forAll(faceCells, patchFaceI)
            {
                const label faceI = start + patchFaceI;

                forAll(points[faceI], qI)
                {
                    const scalar pQ = reconstructedPressure
                    (
                        p, faceCells[patchFaceI], points[faceI][qI]
                    );

                    sigmaQuad[faceI][qI] = dev(sigmaQuad[faceI][qI]) - pQ*I;
                }
            }
        }
    }
    else
    {
        // Existing low-order treatment: one linearly interpolated face value
        // for all quadrature points of a face; boundary faces take the
        // boundary condition of p
        const surfaceScalarField pf(fvc::interpolate(p));

        for (label faceI = 0; faceI < mesh.nInternalFaces(); ++faceI)
        {
            forAll(points[faceI], qI)
            {
                sigmaQuad[faceI][qI] =
                    dev(sigmaQuad[faceI][qI]) - pf[faceI]*I;
            }
        }

        forAll(mesh.boundary(), patchI)
        {
            const scalarField& pPatch = p.boundaryField()[patchI];
            const label start = mesh.boundaryMesh()[patchI].start();

            forAll(pPatch, patchFaceI)
            {
                const label faceI = start + patchFaceI;

                forAll(points[faceI], qI)
                {
                    sigmaQuad[faceI][qI] =
                        dev(sigmaQuad[faceI][qI]) - pPatch[patchFaceI]*I;
                }
            }
        }
    }
}


void linGeomTotalDispSolid::setPressureScaling()
{
    if
    (
        mixedImplicitStiffness_ != "twoMu"
     && mixedImplicitStiffness_ != "fourThirdsMu"
    )
    {
        FatalErrorInFunction
            << "Unknown mixedImplicitStiffness " << mixedImplicitStiffness_
            << ". Valid options are fourThirdsMu and twoMu"
            << abort(FatalError);
    }

    if (pressureGauge_ != "none" && pressureGauge_ != "meanZero")
    {
        FatalErrorInFunction
            << "Unknown pressureGauge " << pressureGauge_
            << ". Valid options are none and meanZero" << abort(FatalError);
    }

    if
    (
        pressureGradientJacobian_ != "leastSquares"
     && pressureGradientJacobian_ != "Gauss"
    )
    {
        FatalErrorInFunction
            << "Unknown pressureGradientJacobian " << pressureGradientJacobian_
            << ". Valid options are leastSquares and Gauss"
            << abort(FatalError);
    }

    if (pressureDefectStabilisation_ < 0)
    {
        FatalErrorInFunction
            << "pressureDefectStabilisation must be non-negative, found "
            << pressureDefectStabilisation_ << abort(FatalError);
    }

    if (pressureDefectStabilisation_ > 0)
    {
        if (!compactPressure_)
        {
            FatalErrorInFunction
                << "pressureDefectStabilisation requires the compact "
                << "variational mixed formulation with a compact pressure "
                << "reconstruction (highOrderCoeffs.pressure.type "
                << "compactVariational)" << abort(FatalError);
        }

        if (compactPressureReconstruction().functionalLengthPower() != 1)
        {
            FatalErrorInFunction
                << "pressureDefectStabilisation requires "
                << "highOrderCoeffs.pressure.functionalLengthPower 1 "
                << "(mass-scaled functional w_q d); found "
                << compactPressureReconstruction().functionalLengthPower()
                << abort(FatalError);
        }

        Info<< "Pressure-defect stabilisation: gamma = "
            << pressureDefectStabilisation_ << endl;
    }

    if (pressureTractionBoundary_ < 0)
    {
        FatalErrorInFunction
            << "pressureTractionBoundary must be non-negative, found "
            << pressureTractionBoundary_ << abort(FatalError);
    }

    if (pressureTractionBoundary_ > 0)
    {
        if (!compactPressure_)
        {
            FatalErrorInFunction
                << "pressureTractionBoundary requires the compact "
                << "variational mixed formulation with a compact pressure "
                << "reconstruction (highOrderCoeffs.pressure.type "
                << "compactVariational)" << abort(FatalError);
        }

        Info<< "Pressure-reconstruction traction-boundary term: beta = "
            << pressureTractionBoundary_ << endl;
    }

    if (pressureProjectionDefect_ < 0)
    {
        FatalErrorInFunction
            << "pressureProjectionDefect must be non-negative, found "
            << pressureProjectionDefect_ << abort(FatalError);
    }

    // Volume-weighted average of 2*mu (the paper branch averages impK,
    // which is 2*mu there)
    const scalarField twoMu
    (
        2.0*mechanical().shearModulus()().primitiveField()
    );
    twoMuRef_ = gSum(twoMu*mesh().V())/gSum(mesh().V());

    pressureEqnScale_ =
        pressureScaleFactor_*(pressureScaleByTwoMu_ ? twoMuRef_ : 1.0);

    pressureUnknownScale_ = 1.0;
    if (scaleMixedPetScFields_)
    {
        if
        (
            pressureUnknownScaleType_ == "twoMu"
         || pressureUnknownScaleType_ == "2mu"
        )
        {
            pressureUnknownScale_ = twoMuRef_;
        }
        else if
        (
            pressureUnknownScaleType_ == "user"
         || pressureUnknownScaleType_ == "scalar"
        )
        {
            pressureUnknownScale_ =
                readScalar(solidModelDict().lookup("pressureUnknownScaleValue"));
        }
        else if (pressureUnknownScaleType_ != "none")
        {
            FatalErrorInFunction
                << "Unknown pressureUnknownScale " << pressureUnknownScaleType_
                << nl << "Valid options are twoMu, user, scalar, none"
                << abort(FatalError);
        }

        if (pressureUnknownScale_ <= VSMALL)
        {
            FatalErrorInFunction
                << "pressureUnknownScale must be positive, found "
                << pressureUnknownScale_ << abort(FatalError);
        }
    }

    Info<< "Mixed formulation: impK = "
        << (mixedImplicitStiffness_ == "twoMu" ? "2" : "(4/3)") << "*mu"
        << ", pressureEqnScale = " << pressureEqnScale_
        << " (pressureScaleFactor = " << pressureScaleFactor_
        << ", pressureScaleByTwoMu = " << pressureScaleByTwoMu_
        << ", 2*mu = " << twoMuRef_ << ")" << nl
        << "PETSc pressure unknown scale = " << pressureUnknownScale_
        << " (scaleMixedPetScFields = " << scaleMixedPetScFields_
        << ", pressureUnknownScale = " << pressureUnknownScaleType_ << ")"
        << nl << "pressureGradientJacobian = " << pressureGradientJacobian_
        << ", pressureGauge = " << pressureGauge_ << endl;

    if (compactVariational_ && pressureEqnScale_ != 1.0)
    {
        Info<< "    (the compact path keeps its own row scaling E_ref/F_ref "
            << "for the pressure rows; pressureEqnScale is not applied)"
            << endl;
    }
}


#ifdef USE_PETSC
void linGeomTotalDispSolid::extractPressure
(
    const Vec x,
    volScalarField& p
)
{
    scalarField& pI = p;
    foamPetscSnesHelper::ExtractFieldComponents<scalar>
    (
        x, pI, blockSize_ - 1
    );
    if (pressureUnknownScale_ != 1.0)
    {
        pI *= pressureUnknownScale_;
    }
    p.correctBoundaryConditions();
}
#endif


void linGeomTotalDispSolid::addPressureTractionBoundaryTerm
(
    const scalarField& pCellAverages,
    List<scalarField>& result
) const
{
    const compactVariationalReconstruction& pRec =
        compactPressureReconstruction();
    const compactVariationalReconstruction& uRec = compactReconstruction();

    // Traction data live at the mechanics face quadrature points
    const CompactListList<point>& points = uRec.quadrature().faceQuadPoints();
    const CompactListList<scalar>& weights =
        uRec.quadrature().faceQuadWeights();

    const scalarField mu(mechanical().shearModulus()().primitiveField());
    const vectorField& centres = mesh().C();
    const vectorField& faceCentres = mesh().faceCentres();
    const vectorField& faceAreas = mesh().faceAreas();

    forAll(D().boundaryField(), patchI)
    {
        if
        (
            !isA<solidTractionFvPatchVectorField>
            (
                D().boundaryField()[patchI]
            )
        )
        {
            continue;
        }

        const solidTractionFvPatchVectorField& tracPatch =
            refCast<const solidTractionFvPatchVectorField>
            (
                D().boundaryField()[patchI]
            );

        // Total traction (including any pressure) at the quadrature points
        autoPtr<CompactListList<vector>> tQuad =
            tracPatch.evaluateQuadrature();
        const CompactListList<vector>& tValues = tQuad();

        const labelUList& faceCells = mesh().boundary()[patchI].faceCells();
        const label start = mesh().boundaryMesh()[patchI].start();

        forAll(faceCells, patchFaceI)
        {
            const label faceI = start + patchFaceI;
            const label cellP = faceCells[patchFaceI];
            const vector n = faceAreas[faceI]/mag(faceAreas[faceI]);

            // Centroid distance of the mirrored neighbour
            const scalar df = 2.0*mag((faceCentres[faceI] - centres[cellP]) & n);

            forAll(points[faceI], qI)
            {
                const point& x = points[faceI][qI];

                const scalar pP =
                    pRec.polynomialValue
                    (
                        pCellAverages,
                        compactPressureCoefficients_,
                        cellP,
                        x
                    );

                // OpenFOAM convention (grad D)_ij = d_i D_j
                const tensor gradU =
                    uRec.polynomialGradient(compactCoefficients_, cellP, x);
                const symmTensor epsilon = symm(gradU);

                const scalar bracket =
                    pP
                  - 2.0*mu[cellP]*(n & dev(epsilon) & n)
                  + (n & tValues[patchFaceI][qI]);

                const compactVariationalReconstruction::basisList phi =
                    pRec.basisValues(cellP, x);

                const scalar scale =
                    pressureTractionBoundary_*weights[faceI][qI]*df*bracket;

                forAll(result, coeffI)
                {
                    result[coeffI][cellP] += scale*phi[coeffI];
                }
            }
        }
    }
}


void linGeomTotalDispSolid::setReconstructedPressureBoundaryValues
(
    volScalarField& p
) const
{
    if (!compactPressure_ && !lsPressure_)
    {
        return;
    }

    // Boundary-face values of the pressure are not prescribed. Replace the
    // values supplied by the boundary condition (typically zeroGradient) by
    // the one-sided trace of the cell reconstruction at the face centre, so
    // that the pressure gradient and the pressure stabilisation see a
    // boundary value of the same accuracy as the reconstruction
    forAll(p.boundaryField(), patchI)
    {
        const fvPatch& patch = mesh().boundary()[patchI];

        if (isA<emptyFvPatch>(patch) || p.boundaryField()[patchI].fixesValue())
        {
            continue;
        }

        const labelUList& faceCells = patch.faceCells();
        const vectorField& faceCentres = patch.Cf();
        scalarField values(patch.size(), 0.0);

        forAll(values, patchFaceI)
        {
            values[patchFaceI] = reconstructedPressure
            (
                p,
                faceCells[patchFaceI],
                faceCentres[patchFaceI]
            );
        }

        p.boundaryFieldRef()[patchI] == values;
    }
}


tmp<scalarField> linGeomTotalDispSolid::cellPolynomialMeanDivergence
(
    const volVectorField& D
) const
{
    // (1/V) int_cell div(D_P) dV = (1/V) sum_f int_f D_P . n dGamma, with
    // D_P the reconstruction polynomial of the cell itself on all of its
    // faces. The mechanics face rule (order p - 1) integrates the cell
    // polynomial exactly for p = 3
    const fvMesh& mesh = this->mesh();
    const leastSquaresScheme& reconstruction = displacementLeastSquares();
    const CompactListList<point>& points =
        reconstruction.quadrature().faceQuadPoints();
    const CompactListList<scalar>& weights =
        reconstruction.quadrature().faceQuadWeights();
    const labelUList& owner = mesh.owner();
    const labelUList& neighbour = mesh.neighbour();
    const vectorField& faceAreas = mesh.faceAreas();

    tmp<scalarField> tResult(new scalarField(mesh.nCells(), 0.0));
    scalarField& result = tmpRef(tResult);

    for (label faceI = 0; faceI < mesh.nInternalFaces(); ++faceI)
    {
        const vector n = faceAreas[faceI]/mag(faceAreas[faceI]);

        forAll(points[faceI], qI)
        {
            const point& x = points[faceI][qI];
            const scalar w = weights[faceI][qI];

            result[owner[faceI]] +=
                w*(n & reconstruction.valueAtPoint(D, owner[faceI], x));
            result[neighbour[faceI]] -=
                w*(n & reconstruction.valueAtPoint(D, neighbour[faceI], x));
        }
    }

    forAll(mesh.boundary(), patchI)
    {
        const fvPatch& patch = mesh.boundary()[patchI];

        if (isA<emptyFvPatch>(patch))
        {
            continue;
        }

        const labelUList& faceCells = patch.faceCells();

        forAll(faceCells, patchFaceI)
        {
            const label faceI = patch.start() + patchFaceI;
            const vector n = faceAreas[faceI]/mag(faceAreas[faceI]);

            forAll(points[faceI], qI)
            {
                result[faceCells[patchFaceI]] +=
                    weights[faceI][qI]
                   *(
                        n
                      & reconstruction.valueAtPoint
                        (
                            D,
                            faceCells[patchFaceI],
                            points[faceI][qI]
                        )
                    );
            }
        }
    }

    result /= mesh.V();

    return tResult;
}


#ifdef USE_PETSC
void linGeomTotalDispSolid::extractCompactCoefficients(const Vec x)
{
    const label nD = 2;

    forAll(compactCoefficients_, coeffI)
    {
        foamPetscSnesHelper::ExtractFieldComponents<vector>
        (
            x,
            compactCoefficients_[coeffI],
            nD*(coeffI + 1),
            makeList<label>({0, 1})
        );
    }

    forAll(compactPressureCoefficients_, coeffI)
    {
        foamPetscSnesHelper::ExtractFieldComponents<scalar>
        (
            x,
            compactPressureCoefficients_[coeffI],
            compactPressureOffset() + coeffI
        );
        if (pressureUnknownScale_ != 1.0)
        {
            compactPressureCoefficients_[coeffI] *= pressureUnknownScale_;
        }
    }
}


label linGeomTotalDispSolid::insertCompactCoefficientJacobian
(
    Mat jac,
    const compactVariationalReconstruction& reconstruction,
    const label firstOffset,
    const label nComponents,
    const scalar rowScale,
    const bool prescribedBoundaryValues
) const
{
    const CompactListList<point>& points =
        reconstruction.variationalQuadrature().faceQuadPoints();
    const CompactListList<scalar>& weights =
        reconstruction.variationalQuadrature().faceQuadWeights();
    const labelUList& owner = mesh().owner();
    const labelUList& neighbour = mesh().neighbour();
    const vectorField& centres = mesh().C();
    const vectorField& faceCentres = mesh().faceCentres();
    const vectorField& faceAreas = mesh().faceAreas();
    const label nCoeff = reconstruction.nCoefficients();
    const label nRows = reconstruction.polynomialOrder() + 1;

    auto insertBlock =
    [this, jac, nCoeff, rowScale, firstOffset, nComponents]
    (
        const label rowCell,
        const label colCell,
        const List<scalar>& coefficientBlock
    )
    {
        List<PetscScalar> values(blockSize_*blockSize_, 0.0);

        for (label rowCoeff = 0; rowCoeff < nCoeff; ++rowCoeff)
        {
            for (label colCoeff = 0; colCoeff < nCoeff; ++colCoeff)
            {
                const scalar coefficient =
                    rowScale
                   *coefficientBlock[rowCoeff*nCoeff + colCoeff];

                for (label component = 0; component < nComponents; ++component)
                {
                    const label row =
                        firstOffset + nComponents*rowCoeff + component;
                    const label col =
                        firstOffset + nComponents*colCoeff + component;
                    values[row*blockSize_ + col] = coefficient;
                }
            }
        }

        const PetscInt globalRow = globalCells().toGlobal(rowCell);
        const PetscInt globalCol = globalCells().toGlobal(colCell);
        AssertPETSc
        (
            MatSetValuesBlocked
            (
                jac,
                1,
                &globalRow,
                1,
                &globalCol,
                values.cdata(),
                ADD_VALUES
            )
        );
    };

    for (label faceI = 0; faceI < mesh().nInternalFaces(); ++faceI)
    {
        const label cellP = owner[faceI];
        const label cellN = neighbour[faceI];
        const scalar d = mag(centres[cellN] - centres[cellP]);
        const vector n = faceAreas[faceI]/mag(faceAreas[faceI]);
        List<scalar> APP(nCoeff*nCoeff, 0.0);
        List<scalar> APN(nCoeff*nCoeff, 0.0);
        List<scalar> ANP(nCoeff*nCoeff, 0.0);
        List<scalar> ANN(nCoeff*nCoeff, 0.0);

        forAll(points[faceI], qI)
        {
            const compactVariationalReconstruction::BasisRows rowsP =
                reconstruction.basisRows(cellP, points[faceI][qI], d, n);
            const compactVariationalReconstruction::BasisRows rowsN =
                reconstruction.basisRows(cellN, points[faceI][qI], d, n);
            const scalar scale =
                reconstruction.functionalFaceScale(weights[faceI][qI], d);

            for (label rowCoeff = 0; rowCoeff < nCoeff; ++rowCoeff)
            {
                for (label colCoeff = 0; colCoeff < nCoeff; ++colCoeff)
                {
                    const label index = rowCoeff*nCoeff + colCoeff;
                    scalar pp = 0.0;
                    scalar pn = 0.0;
                    scalar np = 0.0;
                    scalar nn = 0.0;

                    // Sum over the value row and the p weighted
                    // normal-derivative rows of the Wang functional
                    for (label r = 0; r < nRows; ++r)
                    {
                        pp += rowsP.row[r][rowCoeff]*rowsP.row[r][colCoeff];
                        pn += rowsP.row[r][rowCoeff]*rowsN.row[r][colCoeff];
                        np += rowsN.row[r][rowCoeff]*rowsP.row[r][colCoeff];
                        nn += rowsN.row[r][rowCoeff]*rowsN.row[r][colCoeff];
                    }

                    APP[index] += scale*pp;
                    APN[index] -= scale*pn;
                    ANP[index] -= scale*np;
                    ANN[index] += scale*nn;
                }
            }
        }

        insertBlock(cellP, cellP, APP);
        insertBlock(cellP, cellN, APN);
        insertBlock(cellN, cellP, ANP);
        insertBlock(cellN, cellN, ANN);
    }

    if (!prescribedBoundaryValues)
    {
        // No boundary term in the functional: internal-face jumps only
        return 0;
    }

    forAll(mesh().boundary(), patchI)
    {
        const fvPatch& patch = mesh().boundary()[patchI];

        if (isA<emptyFvPatch>(patch))
        {
            continue;
        }

        if
        (
            isA<solidTractionFvPatchVectorField>
            (
                D().boundaryField()[patchI]
            )
        )
        {
            // No prescribed value: no boundary term in the functional
            continue;
        }

        if
        (
            !isA<fixedDisplacementFvPatchVectorField>
            (
                D().boundaryField()[patchI]
            )
        )
        {
            FatalErrorInFunction
                << compactVariationalReconstruction::typeName
                << " coefficient Jacobian supports only fixedDisplacement-"
                << "derived, solidTraction-derived and empty patches. Patch "
                << patch.name() << " has field type "
                << D().boundaryField()[patchI].type() << abort(FatalError);
        }

        const labelUList& faceCells = patch.faceCells();
        forAll(faceCells, patchFaceI)
        {
            const label faceI = patch.start() + patchFaceI;
            const label cellP = faceCells[patchFaceI];
            const scalar d = mag(faceCentres[faceI] - centres[cellP]);
            List<scalar> APP(nCoeff*nCoeff, 0.0);

            forAll(points[faceI], qI)
            {
                const compactVariationalReconstruction::basisList phi =
                    reconstruction.basisValues(cellP, points[faceI][qI]);
                const scalar scale =
                    reconstruction.functionalFaceScale
                    (
                        weights[faceI][qI],
                        d
                    );

                for (label rowCoeff = 0; rowCoeff < nCoeff; ++rowCoeff)
                {
                    for (label colCoeff = 0; colCoeff < nCoeff; ++colCoeff)
                    {
                        APP[rowCoeff*nCoeff + colCoeff] +=
                            scale*phi[rowCoeff]*phi[colCoeff];
                    }
                }
            }

            insertBlock(cellP, cellP, APP);
        }
    }

    return 0;
}
#endif

void linGeomTotalDispSolid::predict()
{
    Info<< "Applying linear predictor to D" << endl;

    // Predict D using previous time steps
    D() = D().oldTime() + U()*runTime().deltaT();

    // Update gradient of displacement
    mechanical().grad(D(), gradD());

    // Calculate the stress using run-time selectable mechanical law
    mechanical().correct(sigma());
}


void linGeomTotalDispSolid::enforceTractionBoundaries
(
    surfaceVectorField& traction,
    const volVectorField& D,
    const surfaceVectorField& n
) const
{
    // Enforce traction conditions
    forAll(D.boundaryField(), patchI)
    {
        if
        (
            isA<solidTractionFvPatchVectorField>
            (
                D.boundaryField()[patchI]
            )
        )
        {
            const solidTractionFvPatchVectorField& tracPatch =
                refCast<const solidTractionFvPatchVectorField>
                (
                    D.boundaryField()[patchI]
                );

            const vectorField& nPatch = n.boundaryField()[patchI];

            if (highOrderResidual())
            {
                // Face quadrature points weights
                auto& faceQuadWeights = compactListListCRef
                (
                    displacementLeastSquares().quadrature().faceQuadWeights()
                );

                const surfaceScalarField& magSf = mesh().magSf();

                // Get value at patch faces quadrature points
                autoPtr<CompactListList<vector>> patchQuadraturePointsValue =
                    tracPatch.evaluateQuadrature();

                auto& quadratureValues = compactListListCRef
                (
                    patchQuadraturePointsValue()
                );

                forAll(mesh().boundaryMesh()[patchI], faceI)
                {
                    const label start = mesh().boundaryMesh()[patchI].start();

                    // Get global face index
                    const label faceID = faceI + start;

                    // Get the number of quadrature points for this face
                    const label nPoints = faceQuadWeights[faceID].size();

                    // Loop over quadrature points and add their contribution
                    boundaryFieldRef(traction)[patchI][faceI] = vector::zero;
                    for (label pointI = 0; pointI < nPoints; ++pointI)
                    {
                        boundaryFieldRef(traction)[patchI][faceI] +=
                            quadratureValues[faceI][pointI]
                           *faceQuadWeights[faceID][pointI];
                    }
                    // Divide with area because we use physical weights
                    boundaryFieldRef(traction)[patchI][faceI] *=
                        (1.0/(magSf.boundaryField()[patchI][faceI]));
                }
            }
            else
            {
#ifdef OPENFOAM_NOT_EXTEND
                traction.boundaryFieldRef()[patchI] =
                    tracPatch.traction() - nPatch*tracPatch.pressure();
#else
                traction.boundaryField()[patchI] =
                    tracPatch.traction() - nPatch*tracPatch.pressure();
#endif
            }
        }
        else if
        (
            isA<fixedDisplacementZeroShearFvPatchVectorField>
            (
                D.boundaryField()[patchI]
            )
         || isA<symmetryFvPatchVectorField>
            (
                D.boundaryField()[patchI]
            )
        )
        {
            // Unit normals
            const vectorField& nPatch = n.boundaryField()[patchI];

            // Set shear traction to zero
#ifdef OPENFOAM_NOT_EXTEND
            traction.boundaryFieldRef()[patchI] =
                sqr(nPatch) & traction.boundaryField()[patchI];
#else
            traction.boundaryField()[patchI] =
                sqr(nPatch) & traction.boundaryField()[patchI];
#endif
        }
    }
}


bool linGeomTotalDispSolid::evolveImplicitSegregated()
{
    Info<< "Evolving solid solver using an implicit segregated approach"
        << endl;

    // Update D boundary conditions
    D().correctBoundaryConditions();

    if (predictor_ && newTimeStep())
    {
        predict();
    }

#ifdef OPENFOAM_NOT_EXTEND
    SolverPerformance<vector>::debug = 0;
#else
    blockLduMatrix::debug = 0;
#endif

    // Mesh update loop
    do
    {
        int iCorr = 0;
        scalar currentResidualNorm = 0;
        scalar initialResidualNorm = 0;
        scalar deltaXNorm = 0;
        scalar xNorm = 0;
        const convergenceParameters convParam =
            readConvergenceParameters(solidModelDict());

        Info<< "Solving the momentum equation for D" << endl;

        // Unit normal vectors at the faces
        const surfaceVectorField n(mesh().Sf()/mesh().magSf());

        // Momentum equation loop
        do
        {
            // Store fields for under-relaxation and residual calculation
            D().storePrevIter();

            // Calculate raction vectors at the faces
            surfaceVectorField traction(n & fvc::interpolate(sigma()));

            // Add stabilisation to the traction
            // We add this before enforcing the traction condition as the
            // stabilisation is set to zero on traction boundaries
            momentumStabilisation().updateVector(D(), &gradD());
            traction += impKf_*momentumStabilisation().faceVector();

            // Enforce traction boundary conditions
            enforceTractionBoundaries(traction, D(), n);

            // Linear momentum equation total displacement form
            // Assemble the RHS in stages.
            tmp<fvVectorMatrix> tRhsEqn
            (
                fvm::laplacian(impKf_, D(), "laplacian(DD,D)")
            );
            tmpRef(tRhsEqn) -= fvc::laplacian(impKf_, D(), "laplacian(DD,D)");
            tmpRef(tRhsEqn) += fvc::div(mesh().magSf()*traction);
            tmpRef(tRhsEqn) += rho()*g();
#ifdef OPENFOAM_COM
            tmpRef(tRhsEqn) += fvOptions()(ds_, D());
#endif

            fvVectorMatrix DEqn
            (
                rho()*fvm::d2dt2(D()) == tRhsEqn
            );

            // Add damping
            if (dampingCoeff().value() > SMALL)
            {
                DEqn += dampingCoeff()*rho()*fvm::ddt(D());
            }

            // Under-relaxation the linear system
            DEqn.relax();

            // Enforce any cell displacements
            solidModel::setCellDisps(DEqn);

            // Solve the linear system and store the residual
            currentResidualNorm = mag(DEqn.solve().initialResidual());

            // Norm of the solution correction
            deltaXNorm =
                sqrt
                (
                    gSum
                    (
                        magSqr
                        (
#ifdef OPENFOAM_NOT_EXTEND
                            D().primitiveField()
                          - D().prevIter().primitiveField()
#else
                            D().internalField()
                          - D().prevIter().internalField()
#endif
                        )
                    )
                );

            // Norm of the solution
#ifdef OPENFOAM_NOT_EXTEND
            xNorm = sqrt(gSum(magSqr(D().primitiveField())));
#else
            xNorm = sqrt(gSum(magSqr(D().internalField())));
#endif

            // Store the initial residual
            if (iCorr == 0)
            {
                initialResidualNorm = currentResidualNorm;
                Info<< "Initial Residual Norm = " << initialResidualNorm << nl
                    << "Initial Solution Norm = " << xNorm << endl;
            }

            // Fixed or adaptive field under-relaxation
            relaxField(D(), iCorr);

            // Update increment of displacement
            DD() = D() - D().oldTime();

            // Update gradient of displacement
            mechanical().grad(D(), gradD());

            // Update gradient of displacement increment
            gradDD() = gradD() - gradD().oldTime();

            // Update the momentum equation inverse diagonal field
            // This may be used by the mechanical law when calculating the
            // hydrostatic pressure
            const volScalarField DEqnA("DEqnA", DEqn.A());

            // Calculate the stress using run-time selectable mechanical law
            mechanical().correct(sigma());
        }
        while
        (
            !checkConvergence
            (
                currentResidualNorm,
                initialResidualNorm,
                deltaXNorm,
                xNorm,
                ++iCorr,
                convParam
            )
        );

        // Interpolate cell displacements to vertices
        mechanical().interpolate(D(), gradD(), pointD());

        // Increment of displacement
        DD() = D() - D().oldTime();

        // Increment of point displacement
        pointDD() = pointD() - pointD().oldTime();

        // Velocity
        U() = fvc::ddt(D());
    }
    while (solidModel::mesh().update());

#ifdef OPENFOAM_NOT_EXTEND
    SolverPerformance<vector>::debug = 1;
#else
    blockLduMatrix::debug = 1;
#endif

    return true;
}


bool linGeomTotalDispSolid::evolveSnes()
{
#ifdef USE_PETSC
    Info<< "Solving the momentum equation for D using PETSc SNES" << endl;

    // Update D boundary conditions
    D().correctBoundaryConditions();

    // Solution predictor
    if (predictor_ && newTimeStep())
    {
        predict();

        // Map the D field to the SNES solution vector
        foamPetscSnesHelper::InsertFieldComponents<vector>
        (
#ifdef OPENFOAM_NOT_EXTEND
            D().primitiveFieldRef(),
#else
            D().internalField(),
#endif
            foamPetscSnesHelper::solution(),
            0, // Location of first component
            solidModel::twoD()
          ? makeList<label>({0,1})
          : makeList<label>({0,1,2})
        );
    }

    // Solve the nonlinear system and check the convergence
    foamPetscSnesHelper::solve();

    if (compactPreconditionerPtr_.valid())
    {
        compactPreconditionerPtr_->report();
    }

    // Retrieve the solution
    // Map the PETSc solution to the D field
    vectorField& DI = D();
    foamPetscSnesHelper::ExtractFieldComponents<vector>
    (
        foamPetscSnesHelper::solution(),
        DI,
        0, // Location of first component
        solidModel::twoD()
      ? makeList<label>({0,1})
      : makeList<label>({0,1,2})
    );

    D().correctBoundaryConditions();

    if (compactVariational_)
    {
        extractCompactCoefficients(foamPetscSnesHelper::solution());
    }

    if (solvePressure())
    {
        // Map the PETSc solution to the p field (p = scale*pHat)
        extractPressure(foamPetscSnesHelper::solution(), p());
        setReconstructedPressureBoundaryValues(p());
    }

    // Update gradient of displacement
    if (compactVariational_)
    {
        compactReconstruction().cellGradients
        (
            compactCoefficients_,
            gradD().primitiveFieldRef()
        );

        mechanical().correct(sigma());

        if (solvePressure())
        {
            // The volumetric stress is carried by the pressure unknown
            sigma() = dev(sigma()) - p()*I;
        }
    }
    else if (highOrderResidual())
    {
        gradD() = displacementLeastSquares().grad(D());

        // Calculate the cell centre stress using run-time selectable
        // mechanical law
        mechanical().correct(sigma());

        if (solvePressure())
        {
            // The volumetric stress is carried by the pressure unknown
            sigma() = dev(sigma()) - p()*I;
        }
    }
    else
    {
        mechanical().grad(D(), gradD());
    }

    // Interpolate cell displacements to vertices
    mechanical().interpolate(D(), gradD(), pointD());
    pointD().correctBoundaryConditions();

    // Increment of displacement
    DD() = D() - D().oldTime();

    // Increment of point displacement
    pointDD() = pointD() - pointD().oldTime();

    // Velocity
    U() = fvc::ddt(D());

#else

    FatalErrorInFunction
        << "To use PETSc with solids4foam, set the PETSC_DIR to point to your "
        << "PETSC installation directory and re-build solids4foam"
        << exit(FatalError);

#endif

    return true;
}


bool linGeomTotalDispSolid::evolveExplicit()
{
    if (time().timeIndex() == 1)
    {
        Info<< "Solving the solid momentum equation for D using an explicit "
            << "approach" << nl
            << "Simulation Time, Clock Time, Max Stress" << endl;
    }

    physicsModel::printInfo() = bool
    (
        time().timeIndex() % infoFrequency() == 0
     || mag(time().value() - time().endTime().value()) < SMALL
    );

    if (physicsModel::printInfo())
    {
        Info<< time().value() << " " << time().elapsedClockTime()
            << " " << max(mag(sigma())).value() << endl;

        physicsModel::printInfo() = false;
    }

    // Take references for brevity and efficiency
    const fvMesh& mesh = solidModel::mesh();
    volVectorField& D = solidModel::D();
    volTensorField& gradD = solidModel::gradD();
    volVectorField& U = solidModel::U();
    volSymmTensorField& sigma = solidModel::sigma();
    const volScalarField& rho = solidModel::rho();

    // Central difference scheme

    // Take a reference to the current and previous time-step
    const dimensionedScalar& deltaT = time().deltaT();
    //const dimensionedScalar& deltaT0 = time().deltaT0();

    // Compute the velocity
    // Note: this is the velocity at the middle of the time-step
    //pointU_ = pointU_.oldTime() + 0.5*(deltaT + deltaT0)*pointA_.oldTime();
    U = U.oldTime() + deltaT*A_.oldTime();

    // Compute displacement
    D = D.oldTime() + deltaT*U;

    // Enforce boundary conditions on the displacement field
    D.correctBoundaryConditions();

    if (solidModel::twoD())
    {
        // Remove displacement in the empty directions
        forAll(mesh.geometricD(), dirI)
        {
            if (mesh.geometricD()[dirI] < 0)
            {
#ifdef OPENFOAM_NOT_EXTEND
                D.primitiveFieldRef().replace(dirI, 0.0);
#else
                D.internalField().replace(dirI, 0.0);
#endif
            }
        }
    }

    // Update gradient of displacement
    mechanical().grad(D, gradD);

    // Calculate the stress using run-time selectable mechanical law
    mechanical().correct(sigma);

    // Unit normal vectors at the faces
    const surfaceVectorField n(mesh.Sf()/mesh.magSf());

    // Calculate the traction vectors at the faces
    surfaceVectorField traction(n & fvc::interpolate(sigma));

    // Add stabilisation to the traction
    // We add this before enforcing the traction condition as the
    // stabilisation is set to zero on traction boundaries
    momentumStabilisation().updateVector(D, &gradD);
    traction += impKf_*momentumStabilisation().faceVector();

    // Enforce traction boundary conditions
    enforceTractionBoundaries(traction, D, n);

    // Solve the momentum equation for acceleration
    A_ = fvc::div(mesh.magSf()*traction)/rho
       + g()
       - dampingCoeff()*fvc::ddt(D);

    return true;
}


// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * //

linGeomTotalDispSolid::linGeomTotalDispSolid
(
    Time& runTime,
    const word& region
)
:
    solidModel(typeName, runTime, region),
    foamPetscSnesHelper
    (
        "D",
        fileName
        (
            solidModelDict().lookupOrDefault<fileName>
            (
                "optionsFile", "petscOptions"
            )
        ),
        mesh(),
        solutionLocation::CELLS,
        solidModelDict().lookupOrDefault<Switch>("stopOnPetscError", true),
        bool(solutionAlg() == solutionAlgorithm::PETSC_SNES)
    ),
    mixedImplicitStiffness_
    (
        solidModelDict().lookupOrDefault<word>
        (
            "mixedImplicitStiffness", "fourThirdsMu"
        )
    ),
    impK_
    (
        // Note: for the mixed displacement-pressure formulation, the default
        // implicit stiffness is the scalar Laplacian surrogate for
        // div(dev(sigma)), which is mu*lap(D) + (1/3)*mu*grad(div(D)), i.e.
        // (4/3)*mu. This matches tangentRequest::scalarDeviatoric in the
        // mechanicalConstitutiveLaw framework. mixedImplicitStiffness twoMu
        // selects 2*mu, as in the mixed paper branch
        solvePressure()
      ? (
            mixedImplicitStiffness_ == "twoMu"
          ? 2.0*mechanical().shearModulus()
          : (4.0/3.0)*mechanical().shearModulus()
        )
      : mechanical().impK()
    ),
    impKf_(fvc::interpolate(impK_)),
    rImpK_(1.0/impK_),
    rKappa_(1.0/mechanical().bulkModulus()),
    A_
    (
        IOobject
        (
            "A",
            mesh().time().timeName(),
            mesh(),
            IOobject::READ_IF_PRESENT,
            IOobject::NO_WRITE
        ),
        mesh(),
        dimensionedVector("zero", dimLength/pow(dimTime, 2), vector::zero)
    ),
    predictor_(solidModelDict().lookupOrDefault<Switch>("predictor", false)),
    compactVariational_
    (
        highOrderResidual()
     && isA<compactVariationalReconstruction>(displacementLeastSquares())
    ),
    compactCoefficients_
    (
        compactVariational_ ? compactReconstruction().nCoefficients() : 0
    ),
    compactPressure_(selectCompactPressure()),
    lsPressure_
    (
        highOrderResidual()
     && !compactVariational_
     && solvePressure()
     && solidModelDict().subDict("highOrderCoeffs").found("pressure")
    ),
    compactPressureCoefficients_
    (
        compactPressure_
      ? compactPressureReconstruction().nCoefficients()
      : 0
    ),
    compactERef_(gAverage(impK_.primitiveField())),
    compactURef_
    (
        solidModelDict().lookupOrDefault<scalar>
        (
            "compactVariationalURef",
            1.0
        )
    ),
    compactFRef_(compactERef_*compactURef_),
    zeroPressureStabBoundaryFlux_
    (
        solidModelDict().lookupOrDefault<Switch>
        (
            "zeroPressureStabilisationBoundaryFlux",
            false
        )
    ),
    reportCompactResidualNorms_
    (
        solidModelDict().lookupOrDefault<Switch>
        (
            "reportCompactResidualNorms",
            false
        )
    ),
    scaleMixedPetScFields_
    (
        solidModelDict().lookupOrDefault<Switch>("scaleMixedPetScFields", false)
    ),
    pressureUnknownScaleType_
    (
        solidModelDict().lookupOrDefault<word>("pressureUnknownScale", "twoMu")
    ),
    pressureUnknownScale_(1.0),
    pressureScaleFactor_
    (
        solidModelDict().lookupOrDefault<scalar>("pressureScaleFactor", 1.0)
    ),
    pressureScaleByTwoMu_
    (
        solidModelDict().lookupOrDefault<Switch>("pressureScaleByTwoMu", false)
    ),
    twoMuRef_(1.0),
    pressureEqnScale_(1.0),
    pressureGauge_
    (
        solidModelDict().lookupOrDefault<word>("pressureGauge", "none")
    ),
    pressureGradientJacobian_
    (
        solidModelDict().lookupOrDefault<word>
        (
            "pressureGradientJacobian", "leastSquares"
        )
    ),
    pressureDefectStabilisation_
    (
        solidModelDict().lookupOrDefault<scalar>
        (
            "pressureDefectStabilisation", 0.0
        )
    ),
    pressureProjectionDefect_
    (
        solidModelDict().lookupOrDefault<scalar>
        (
            "pressureProjectionDefect", 0.0
        )
    ),
    pressureTractionBoundary_
    (
        solidModelDict().lookupOrDefault<scalar>
        (
            "pressureTractionBoundary", 0.0
        )
    ),
    projectionDefectPtr_(),
#ifdef USE_PETSC
    compactPreconditionerPtr_(),
#endif
    blockSize_(calcBlockSize()),
    ds_
    (
        IOobject
        (
            "ds",
            mesh().time().timeName(),
            mesh(),
            IOobject::NO_READ,
            IOobject::NO_WRITE
        ),
        mesh(),
        dimensionedScalar("ds", (dimForce/dimVolume)/dimVelocity, 1.0)
    )
{
    DisRequired();

    if (compactVariational_)
    {
        if (!solidModel::twoD())
        {
            FatalErrorInFunction
                << compactVariationalReconstruction::typeName
                << " currently requires 2-D mechanics"
                << abort(FatalError);
        }

        if (highOrderJacobian())
        {
            FatalErrorInFunction
                << "highOrderJacobian must be false for the initial "
                << compactVariationalReconstruction::typeName
                << " block-diagonal preconditioner" << abort(FatalError);
        }

        if (predictor_)
        {
            FatalErrorInFunction
                << "predictor must be false for the initial static "
                << compactVariationalReconstruction::typeName
                << " proof of concept" << abort(FatalError);
        }

        if (compactERef_ <= VSMALL || compactURef_ <= VSMALL)
        {
            FatalErrorInFunction
                << "Compact residual reference scales must be positive: "
                << "E_ref=" << compactERef_ << ", U_ref=" << compactURef_
                << abort(FatalError);
        }

        forAll(compactCoefficients_, coeffI)
        {
            compactCoefficients_[coeffI].setSize(mesh().nCells());
            compactCoefficients_[coeffI] = vector::zero;
        }

        forAll(compactPressureCoefficients_, coeffI)
        {
            compactPressureCoefficients_[coeffI].setSize(mesh().nCells());
            compactPressureCoefficients_[coeffI] = 0.0;
        }

        // Let generic users of the reconstruction interface (function
        // objects) evaluate the displacement polynomial
        compactReconstruction().attachState(compactCoefficients_);

        const compactVariationalReconstruction& reconstruction =
            compactReconstruction();

        // Report the rules actually selected by fvMeshQuadrature: the
        // point count of the first face with quadrature points
        label mechanicsFacePoints = 0;
        label variationalFacePoints = 0;
        {
            const CompactListList<point>& mechanicsPoints =
                reconstruction.quadrature().faceQuadPoints();
            const CompactListList<point>& variationalPoints =
                reconstruction.variationalQuadrature().faceQuadPoints();

            forAll(mechanicsPoints, faceI)
            {
                if (mechanicsPoints[faceI].size())
                {
                    mechanicsFacePoints = mechanicsPoints[faceI].size();
                    variationalFacePoints = variationalPoints[faceI].size();
                    break;
                }
            }
        }

        Info<< "Compact variational algebraic cell block:" << nl
            << "    [Dx Dy a1x a1y ... a" << reconstruction.nCoefficients()
            << "x a" << reconstruction.nCoefficients() << "y]" << nl
            << "    polynomialOrder = " << reconstruction.polynomialOrder()
            << ", coefficients per component = "
            << reconstruction.nCoefficients() << nl
            << "    blockSize = " << blockSize_ << nl
            << "    mechanics quadrature (cell, face) = ("
            << reconstruction.quadrature().cellOrder() << ", "
            << reconstruction.quadrature().faceOrder() << ")" << nl
            << "    variational face quadrature order = "
            << reconstruction.variationalQuadrature().faceOrder() << nl
            << "    Gauss points per non-empty face (mechanics, "
            << "variational) = (" << mechanicsFacePoints << ", "
            << variationalFacePoints << ")" << nl
            << "    E_ref = " << compactERef_ << nl
            << "    U_ref = " << compactURef_ << nl
            << "    F_ref = " << compactFRef_ << endl;

        if (solvePressure())
        {
            Info<< "Compact variational mixed displacement-pressure state:"
                << nl
                << "    [Dx Dy | a1x a1y ... | "
                << (compactPressure_ ? "b1 ... | " : "") << "p]" << nl
                << "    pressure offset = " << blockSize_ - 1 << nl
                << "    face pressure = "
                << (
                       compactPressure_
                     ? "compact variational polynomial"
                     : "linear interpolation of cell values"
                   )
                << endl;

            if (compactPressure_)
            {
                Info<< "    pressure polynomialOrder = "
                    << compactPressureReconstruction().polynomialOrder()
                    << ", pressure coefficients = "
                    << compactPressureCoefficients_.size()
                    << ", first offset = " << compactPressureOffset()
                    << endl;
            }
        }
    }

#ifdef USE_PETSC
    if
    (
        compactVariational_
     && solidModelDict().found("compactPreconditioner")
    )
    {
        // Layout [D | a | (b) | (p)]: D fields 0, 1 and the pressure (last
        // field) are physical; everything in between is a coefficient
        labelList physical({0, 1});
        if (solvePressure())
        {
            physical.append(blockSize_ - 1);
        }
        labelList coefficients;
        const label last = solvePressure() ? blockSize_ - 1 : blockSize_;
        for (label fieldI = 2; fieldI < last; ++fieldI)
        {
            coefficients.append(fieldI);
        }

        compactPreconditionerPtr_.reset
        (
            new compactMixedPreconditioner
            (
                blockSize_,
                physical,
                coefficients,
                solidModelDict().subDict("compactPreconditioner")
                   .lookupOrDefault<word>("variant", "full")
            )
        );

        Info<< "compactPreconditioner selected (use -pc_type physics)"
            << endl;
    }
#endif

    // Force all required old-time fields to be created
    fvm::d2dt2(D());

    // For consistent restarts, we will calculate the gradient field
    D().correctBoundaryConditions();
    D().storePrevIter();
    if (compactVariational_)
    {
        compactReconstruction().cellGradients
        (
            compactCoefficients_,
            gradD().primitiveFieldRef()
        );
    }
    else
    {
        mechanical().grad(D(), gradD());
    }

    Info<< "solvePressure = " << solvePressure() << endl;

    if (solvePressure())
    {
        if (solutionAlg() != solutionAlgorithm::PETSC_SNES)
        {
            FatalErrorInFunction
                << "The solution algorithm must be "
                << solidModel::solutionAlgorithmNames_
                   [
                       solidModel::solutionAlgorithm::PETSC_SNES
                   ]
                << " when solvePressure is enabled" << abort(FatalError);
        }

        // Ensure p is created
        p();

        setPressureScaling();
    }

    if (predictor_)
    {
        // Construct U while the run time still points at the restart directory
        U();

        // Check ddt scheme for D is not steadyState
        const word ddtDScheme
        (
#ifdef OPENFOAM_NOT_EXTEND
            mesh().ddtScheme("ddt(" + D().name() +')')
#else
            mesh().schemesDict().ddtScheme("ddt(" + D().name() +')')
#endif
        );

        if (ddtDScheme == "steadyState")
        {
            FatalErrorIn(type() + "::" + type())
                << "If predictor is turned on, then the ddt(" << D().name()
                << ") scheme should not be 'steadyState'!" << abort(FatalError);
        }
    }

    // Check the gradScheme
    const word gradDScheme
    (
#ifdef OPENFOAM_NOT_EXTEND
        mesh().gradScheme("grad(" + D().name() +')')
#else
        mesh().schemesDict().gradScheme("grad(" + D().name() +')')
#endif
    );

    if
    (
        solutionAlg() == solutionAlgorithm::PETSC_SNES
     || solutionAlg() == solutionAlgorithm::IMPLICIT_SEGREGATED
    )
    {
        if (gradDScheme != "leastSquaresS4f")
        {
            WarningIn(type() + "::" + type())
                << "Typically, the `leastSquaresS4f` gradScheme should be used "
                << "for `grad(D)` when using the "
                << solidModel::solutionAlgorithmNames_
                   [
                       solidModel::solutionAlgorithm::PETSC_SNES
                   ]
                << " and "
                << solidModel::solutionAlgorithmNames_
                   [
                       solidModel::solutionAlgorithm::IMPLICIT_SEGREGATED
                   ]
                << " solution algorithms" << endl;
        }

        // Set extrapolateValue to true for solidTraction boundaries
        forAll(D().boundaryField(), patchI)
        {
            if
            (
                isA<solidTractionFvPatchVectorField>
                (
                    D().boundaryField()[patchI]
                )
            )
            {
                Info<< "    Setting `extrapolateValue` to `true` on the "
                    << mesh().boundary()[patchI].name() << " patch of the D "
                    << "field" << endl;

                solidTractionFvPatchVectorField& tracPatch =
                    refCast<solidTractionFvPatchVectorField>
                    (
#ifdef OPENFOAM_NOT_EXTEND
                        D().boundaryFieldRef()[patchI]
#else
                        D().boundaryField()[patchI]
#endif
                    );

                tracPatch.extrapolateValue() = true;
            }
        }
    }
}


// * * * * * * * * * * * * * * * Member Functions  * * * * * * * * * * * * * //


void linGeomTotalDispSolid::setDeltaT(Time& runTime)
{
    if (solutionAlg() == solutionAlgorithm::EXPLICIT)
    {
        // Max wave speed in the domain
        const scalar waveSpeed = max
        (
            Foam::sqrt(mechanical().impK()/mechanical().rho())
        ).value();

        // deltaT = cellWidth/waveVelocity == (1.0/deltaCoeff)/waveSpeed
        // In the current discretisation, information can move two cells per
        // time-step. This means that we use 1/(2*d) == 0.5*deltaCoeff when
        // calculating the required stable time-step
        // i.e. deltaT = (1.0/(0.5*deltaCoeff)/waveSpeed
        // For safety, we should use a time-step smaller than this e.g. Abaqus uses
        // stableTimeStep/sqrt(2): we will default to this value
        const scalar requiredDeltaT =
            1.0/
            gMax
            (
#ifdef OPENFOAM_NOT_EXTEND
                DimensionedField<scalar, Foam::surfaceMesh>
#endif
                (
                    mesh().surfaceInterpolation::
                    deltaCoeffs().internalField()
                   *waveSpeed
                )
            );

        // Lookup the desired Courant number
        const scalar maxCo =
            runTime.controlDict().lookupOrDefault<scalar>("maxCo", 0.1);

        const scalar newDeltaT = maxCo*requiredDeltaT;

        // Update print info
        physicsModel::printInfo() = bool
        (
            runTime.timeIndex() % infoFrequency() == 0
         || mag(runTime.value() - runTime.endTime().value()) < SMALL
        );

        physicsModel::printInfo() = false;

        if (time().timeIndex() == 1)
        {
            Info<< nl << "Setting deltaT = " << newDeltaT
                << ", maxCo = " << maxCo << endl;
        }

        runTime.setDeltaT(newDeltaT);
    }
}


bool linGeomTotalDispSolid::evolve()
{
    if (solutionAlg() == solutionAlgorithm::PETSC_SNES)
    {
        return evolveSnes();
    }
    // else if (solutionAlg() == solutionAlgorithm::IMPLICIT_COUPLED)
    // {
    //     // Not yet implmented, although coupledUnsLinGeomLinearElasticSolid
    //     // could be combined with PETSc to achieve this.. todo!
    //     return evolveImplicitCoupled();
    // }
    else if (solutionAlg() == solutionAlgorithm::IMPLICIT_SEGREGATED)
    {
        return evolveImplicitSegregated();
    }
    else if (solutionAlg() == solutionAlgorithm::EXPLICIT)
    {
        return evolveExplicit();
    }
    else
    {
        FatalErrorIn("bool vertexCentredLinGeomSolid::evolve()")
            << "Unrecognised solution algorithm. Available options are "
            // << solutionAlgorithmNames_.names() << endl;
            << solidModel::solutionAlgorithmNames_
               [
                   solidModel::solutionAlgorithm::PETSC_SNES
               ]
            << solidModel::solutionAlgorithmNames_
               [
                   solidModel::solutionAlgorithm::IMPLICIT_SEGREGATED
               ]
            << solidModel::solutionAlgorithmNames_
               [
                   solidModel::solutionAlgorithm::EXPLICIT
               ]
            << endl;
    }

    // Keep compiler happy
    return true;
}


#ifdef USE_PETSC

label linGeomTotalDispSolid::initialiseJacobian(Mat& jac)
{
    if (highOrderJacobian())
    {
        return hofvm::initialiseJacobian
        (
            jac,
            *this,
            displacementLeastSquares(),
            D(),
            blockSize_
        );
    }

    // Initialise based on compact stencil fvMesh
    return foamPetscSnesHelper::initialiseJacobian(jac, mesh(), blockSize_);
}


label linGeomTotalDispSolid::initialiseSolution(Vec& x)
{
    // Initialise based on mesh.nCells()
    const label error =
        foamPetscSnesHelper::initialiseSolution(x, mesh(), blockSize_);

    if (error)
    {
        return error;
    }

    if
    (
        !compactVariational_
     && solidModelDict().lookupOrDefault<Switch>
        (
            "initialiseSolutionFromFields", false
        )
    )
    {
        // Research option: start SNES from the D (and p) fields of the start
        // time instead of zero, e.g. to evaluate this discretisation's
        // residual at a solution computed elsewhere (default false)
        foamPetscSnesHelper::InsertFieldComponents<vector>
        (
            D().primitiveField(),
            x,
            0,
            solidModel::twoD()
          ? makeList<label>({0, 1})
          : makeList<label>({0, 1, 2})
        );

        if (solvePressure())
        {
            foamPetscSnesHelper::InsertFieldComponents<scalar>
            (
                scalarField(p().primitiveField()/pressureUnknownScale_),
                x,
                blockSize_ - 1
            );
        }

        Info<< "initialiseSolutionFromFields: SNES starts from the D"
            << (solvePressure() ? " and p" : "") << " fields" << endl;

        return 0;
    }

    if (!compactVariational_)
    {
        return error;
    }

    foamPetscSnesHelper::InsertFieldComponents<vector>
    (
        D().primitiveField(),
        x,
        0,
        makeList<label>({0, 1})
    );

    forAll(compactCoefficients_, coeffI)
    {
        foamPetscSnesHelper::InsertFieldComponents<vector>
        (
            compactCoefficients_[coeffI],
            x,
            2*(coeffI + 1),
            makeList<label>({0, 1})
        );
    }

    if (solvePressure())
    {
        foamPetscSnesHelper::InsertFieldComponents<scalar>
        (
            scalarField(p().primitiveField()/pressureUnknownScale_),
            x,
            blockSize_ - 1
        );

        forAll(compactPressureCoefficients_, coeffI)
        {
            foamPetscSnesHelper::InsertFieldComponents<scalar>
            (
                scalarField
                (
                    compactPressureCoefficients_[coeffI]
                   /pressureUnknownScale_
                ),
                x,
                compactPressureOffset() + coeffI
            );
        }
    }

    return 0;
}


label linGeomTotalDispSolid::formResidual
(
    Vec f,
    const Vec x
)
{
    const fvMesh& mesh = this->mesh();

    // Copy x into the D field
    volVectorField& D = const_cast<volVectorField&>(this->D());
    vectorField& DI = D;
    foamPetscSnesHelper::ExtractFieldComponents<vector>
    (
        x,
        DI,
        0, // Location of first component
        solidModel::twoD()
      ? makeList<label>({0,1})
      : makeList<label>({0,1,2})
    );

    if (compactVariational_)
    {
        extractCompactCoefficients(x);
    }

    // Enforce the boundary conditions
    D.correctBoundaryConditions();

    // Unit normal vectors at the faces
    const surfaceVectorField n(mesh.Sf()/mesh.magSf());

    // Traction vectors at the faces
    surfaceVectorField traction
    (
        IOobject
        (
            "traction",
             mesh.time().timeName(),
             mesh,
             IOobject::NO_READ,
             IOobject::NO_WRITE
        ),
        mesh,
        dimensionedVector("0", dimPressure, vector::zero)
    );

    if (compactVariational_)
    {
        const compactVariationalReconstruction& reconstruction =
            compactReconstruction();

        reconstruction.cellGradients
        (
            compactCoefficients_,
            gradD().primitiveFieldRef()
        );

        reconstruction.mechanicsFaceGradients
        (
            compactCoefficients_,
            gradDQuad()
        );

        mechanical().correct(gradDQuad(), sigmaQuad());

        if (solvePressure())
        {
            // Mixed formulation: the pressure unknown replaces the
            // volumetric stress at every mechanics quadrature point
            volScalarField& p = const_cast<volScalarField&>(this->p());
            extractPressure(x, p);

            applyQuadraturePressure(p, sigmaQuad());
        }

        traction = hofvc::surfaceIntegrate(sigmaQuad(), mesh);
    }
    else if (highOrderResidual())
    {
        // Update cell-centre gradient of displacement
        // Consider switching to mechanical().grad() interface
        gradD() = displacementLeastSquares().grad(D);

        // Update gradient of displacement at face quadrature points
        mechanical().grad(D, gradDQuad());

        // Calculate sigma at quadrature points
        mechanical().correct(gradDQuad(), sigmaQuad());

        if (solvePressure())
        {
            // Mixed formulation: the pressure unknown replaces the
            // volumetric stress at every mechanics quadrature point
            volScalarField& p = const_cast<volScalarField&>(this->p());
            extractPressure(x, p);

            applyQuadraturePressure(p, sigmaQuad());
        }

        // Integration over face quadrature points to get face traction
        traction = hofvc::surfaceIntegrate(sigmaQuad(), mesh);
    }
    else
    {
        // Update gradient of displacement
        mechanical().grad(D, gradD());

        // Enforce the boundary conditions again for any conditions that
        // use gradD
        //D.correctBoundaryConditions();

        // Calculate the stress using run-time selectable mechanical law
        mechanical().correct(sigma());
    }

    // Update velocity
    U() = fvc::ddt(D);

    if (solvePressure())
    {
        // Copy x into the p field (p = scale*pHat)
        volScalarField& p = const_cast<volScalarField&>(this->p());
        extractPressure(x, p);
        setReconstructedPressureBoundaryValues(p);

        // Replace the pressure component of stress
        sigma() = dev(sigma()) - p*I;

        // Calculate the pressure gradient (we should store this!)
        const volVectorField gradp(fvc::grad(p));

        // Re-calculate the pressure stabilisation parameter
        pressureStabilisation().updateScalar(p, &gradp);

        // Dimensional consistency factor
        const dimensionedScalar one
        (
            "one", dimensionSet(-2, 4, 4, 0, 0, 0, 0), 1.0
        );

        // Compute the positive face-interpolated reciprocal of the approximate
        // momentum equation diagonal. This is the solid analogue of rAUf in
        // pressure-velocity coupling and has units of [Pa].
        {
            fvVectorMatrix approxMomJ
            (
                fvm::laplacian(impKf_, D, "laplacian(DD,D)")
              - rho()*fvm::d2dt2(D)
            );
            approxMomJ.relax();
            rAUf() = -1.0/(fvc::interpolate(approxMomJ.A())*one);
        }

        // Calculate pressure equation residual
        scalarField pressureResidual(mesh.nCells(), 0.0);

        if (highOrderResidual())
        {
            // Volumetric strain of each cell
            scalarField divD(mesh.nCells(), 0.0);

            if (compactVariational_)
            {
                // The pressure and displacement unknowns are cell averages,
                // so the volumetric strain is the exact cell average of the
                // divergence of the cell polynomial
                tensorField meanGradD(mesh.nCells(), tensor::zero);
                compactReconstruction().cellAverageGradients
                (
                    compactCoefficients_,
                    meanGradD
                );
                divD = tr(meanGradD);
            }
            else if
            (
                isA<kExactLeastSquares>(displacementLeastSquares())
             && displacementLeastSquares().polynomialOrder() >= 3
            )
            {
                // k-exact unknowns are cell averages: use the cell average
                // of the divergence of the cell polynomial. For degree >= 3
                // it differs from the cell-centre value by O(h^2)
                divD = cellPolynomialMeanDivergence(D);
            }
            else
            {
                // Divergence of the reconstructed displacement at the cell
                // centre: exact collocation for point-value unknowns (moving
                // least squares) and equal to the cell mean for a quadratic
                // cell polynomial
                divD = tr(gradD().primitiveField());
            }

            tmp<volScalarField> tStabilisation;

            if (zeroPressureStabBoundaryFlux_)
            {
                // The stabilisation flux compares the compact normal
                // gradient with the interpolated cell gradient. On a
                // boundary face the former comes from the boundary
                // condition of p (zero for zeroGradient) and the difference
                // is not a truncation error: remove it
                surfaceScalarField stabFlux
                (
                    rAUf()*mesh.magSf()*pressureStabilisation().faceScalar()
                );

                forAll(stabFlux.boundaryField(), patchI)
                {
                    if (!p.boundaryField()[patchI].fixesValue())
                    {
                        stabFlux.boundaryFieldRef()[patchI] = 0.0;
                    }
                }

                tStabilisation = fvc::div(stabFlux);
            }
            else
            {
                tStabilisation = tmp<volScalarField>
                (
                    new volScalarField
                    (
                        pressureStabilisation().cellScalar(&rAUf(), true)
                    )
                );
            }

            const volScalarField volumetric
            (
              - p*rKappa_
              + tStabilisation()*one
            );

            pressureResidual = volumetric.primitiveField() - divD;
        }
        else
        {
            const volScalarField pressureEqn
            (
              - p*rKappa_
              + pressureStabilisation().cellScalar(&rAUf(), true)*one
              - tr(gradD())
            );

            pressureResidual = pressureEqn.primitiveField();
        }

        // Make residual extensive
        pressureResidual *= mesh.V();

        if (pressureDefectStabilisation_ > 0)
        {
            // -(gamma/(2 mu_ref)) dJ_p/dp at the current pressure
            // coefficients: the gradient of the reduced (projection-defect)
            // functional, see pressureDefectStabilisation_
            scalarField defectGradient;
            compactPressureReconstruction().functionalCellAverageGradient
            (
                p.primitiveField(),
                compactPressureCoefficients_,
                defectGradient
            );
            pressureResidual -=
                (pressureDefectStabilisation_/twoMuRef_)*defectGradient;
        }

        if (pressureProjectionDefect_ > 0)
        {
            // -(gamma/(2 mu_ref)) R^T V R p: polynomial-preserving
            // projection-defect penalty (see pressureProjectionDefect_)
            pressureResidual -=
                (pressureProjectionDefect_/twoMuRef_)
               *projectionDefect().penalty(p.primitiveField());
        }

        if (pressureGauge_ == "meanZero")
        {
            // V_P*mean(p)/(2 mu_ref): pins the constant-pressure mode
            const scalar pMean =
                gSum(p.primitiveField()*mesh.V())/gSum(mesh.V());
            pressureResidual += mesh.V()*pMean/twoMuRef_;
        }

        if (!compactVariational_ && pressureEqnScale_ != 1.0)
        {
            // Physical row scaling of the pressure equation
            pressureResidual *= pressureEqnScale_;
        }

        if (compactVariational_)
        {
            // Same displacement-like scale as the other compact blocks
            pressureResidual *= compactERef_/compactFRef_;

            if (compactPressure_)
            {
                List<scalarField> pressureReconstructionResidual;
                compactPressureReconstruction().reconstructionResidual
                (
                    p.primitiveField(),
                    compactPressureCoefficients_,
                    pressureReconstructionResidual
                );

                if (pressureTractionBoundary_ > 0)
                {
                    addPressureTractionBoundaryTerm
                    (
                        p.primitiveField(),
                        pressureReconstructionResidual
                    );
                }

                forAll(pressureReconstructionResidual, coeffI)
                {
                    pressureReconstructionResidual[coeffI] /= compactFRef_;

                    foamPetscSnesHelper::InsertFieldComponents<scalar>
                    (
                        pressureReconstructionResidual[coeffI],
                        f,
                        compactPressureOffset() + coeffI
                    );
                }
            }
        }

        // Copy the pressureResidual into the f field as the 4th equation
        foamPetscSnesHelper::InsertFieldComponents<scalar>
        (
            pressureResidual, f, blockSize_ - 1
        );
    }

    // Calculate the traction at the faces. This must be placed after the
    // pressure solve so that sigma() already carries the pressure component
    // when solvePressure() is active.
    if (!highOrderResidual())
    {
        traction = (n & fvc::interpolate(sigma()));
    }

    // Add stabilisation to the traction
    // We add this before enforcing the traction condition as the
    // stabilisation is set to zero on traction boundaries
    if (!compactVariational_)
    {
        momentumStabilisation().updateVector(D, &gradD());
        traction += impKf_*momentumStabilisation().faceVector();
    }

    // Enforce traction boundary conditions
    enforceTractionBoundaries(traction, D, n);

    // The residual vector is defined as
    // F = div(sigma) + rho*g
    //     - rho*d2dt2(D) - dampingCoeff*rho*ddt(D) + stabilisationTerm
    // where, here, we roll the stabilisationTerm into the div(sigma)
    vectorField residual
    (
        fvc::div(mesh.magSf()*traction)
      + rho()
       *(
            g() - dampingCoeff()*fvc::ddt(D)
        )
    );

    if (highOrderResidual())
    {
        residual -= rho()*hofvc::d2dt2(D);
    }
    else
    {
        residual -= rho()*fvc::d2dt2(D);
    }

    // Make residual extensive as fvc operators are intensive (per unit volume)
    residual *= mesh.V();

#ifdef OPENFOAM_COM
    // Add optional fvOptions, e.g. MMS body force
    // Note that "source()" is already multiplied by the volumes
    residual -= fvOptions()(ds_, const_cast<volVectorField&>(D))().source();
#endif

    if (compactVariational_)
    {
        const scalar mechanicsNorm = sqrt(gSum(magSqr(residual)));
        residual /= compactFRef_;

        List<vectorField> reconstructionResidual;
        compactReconstruction().reconstructionResidual
        (
            D,
            compactCoefficients_,
            reconstructionResidual
        );

        scalar reconstructionNormSquared = 0.0;
        scalar scaledReconstructionNormSquared = 0.0;
        const scalar reconstructionScale = compactERef_/compactFRef_;

        forAll(reconstructionResidual, coeffI)
        {
            reconstructionNormSquared +=
                gSum(magSqr(reconstructionResidual[coeffI]));
            reconstructionResidual[coeffI] *= reconstructionScale;
            scaledReconstructionNormSquared +=
                gSum(magSqr(reconstructionResidual[coeffI]));

            foamPetscSnesHelper::InsertFieldComponents<vector>
            (
                reconstructionResidual[coeffI],
                f,
                2*(coeffI + 1),
                makeList<label>({0, 1})
            );
        }

        if (reportCompactResidualNorms_)
        {
            Info<< "Compact residual blocks: "
                << "|R_mechanics|=" << mechanicsNorm
                << ", |R_mechanics/F_ref|=" << mechanicsNorm/compactFRef_
                << ", |R_reconstruction|="
                << sqrt(reconstructionNormSquared)
                << ", |E_ref R_reconstruction/F_ref|="
                << sqrt(scaledReconstructionNormSquared) << endl;
        }
    }

    // Copy the residual into the f field
    foamPetscSnesHelper::InsertFieldComponents<vector>
    (
        residual,
        f,
        0, // Location of first component
        solidModel::twoD()
      ? makeList<label>({0,1})
      : makeList<label>({0,1,2})
    );

    return 0;
}


label linGeomTotalDispSolid::insertPressureJacobian
(
    Mat jac,
    const Vec x,
    const scalar momentumRowScale,
    const scalar pressureRowScale
)
{
    volVectorField& D = const_cast<volVectorField&>(this->D());

    // Copy x into the p field (p = scale*pHat)
    volScalarField& p = const_cast<volScalarField&>(this->p());
    extractPressure(x, p);

    // Columns of the pressure unknown carry its scale
    const scalar pScale = pressureUnknownScale_;

    {
        // Dimensional consistency factor
        const dimensionedScalar one
        (
            "one", dimensionSet(-2, 4, 4, 0, 0, 0, 0), 1.0
        );

        // Compute the positive face-interpolated reciprocal of the approximate
        // momentum equation diagonal (solid analogue of rAUf), [Pa]
        {
            fvVectorMatrix approxMomJ
            (
                fvm::laplacian(impKf_, D, "laplacian(DD,D)")
              - rho()*fvm::d2dt2(D)
            );
            approxMomJ.relax();
            rAUf() = -1.0/(fvc::interpolate(approxMomJ.A())*one);
        }

        fvScalarMatrix approxPressureJ
        (
          - fvm::Sp(rKappa_, p)
          + one*pressureStabilisation().scalarJacobian(p, &rAUf())
        );

        if (pressureDefectStabilisation_ > 0)
        {
            // Value-jump (cell-average) part of the defect stabilisation:
            // -(gamma/(2 mu_ref)) sum_f c_f (p_P - p_N), c_f = sum_q w_q d.
            // The coefficient part (through b) is left to the
            // matrix-free operator
            fvScalarMatrix defectJ
            (
                p,
                rKappa_.dimensions()*p.dimensions()*dimVolume
            );
            defectJ.upper() =
                (pressureDefectStabilisation_/twoMuRef_)
               *compactPressureReconstruction().functionalFaceWeights();
            defectJ.negSumDiag();
            approxPressureJ += defectJ;
        }

        if (pressureProjectionDefect_ > 0)
        {
            // Face-neighbour part of -(gamma/(2 mu_ref)) R^T V R (the wider
            // entries are left to the matrix-free operator)
            scalarField pdDiag;
            scalarField pdUpper;
            projectionDefect().compactPattern(pdDiag, pdUpper);
            fvScalarMatrix pdJ
            (
                p,
                rKappa_.dimensions()*p.dimensions()*dimVolume
            );
            pdJ.diag() = -(pressureProjectionDefect_/twoMuRef_)*pdDiag;
            pdJ.upper() = -(pressureProjectionDefect_/twoMuRef_)*pdUpper;
            approxPressureJ += pdJ;
        }

        if (pressureRowScale*pScale != 1.0)
        {
            approxPressureJ *= pressureRowScale*pScale;
        }

        // Insert the pressure equation
        foamPetscSnesHelper::InsertFvMatrixIntoPETScMatrix<scalar>
        (
            approxPressureJ, jac, blockSize_ - 1, blockSize_ - 1, 1
        );
    }

    // Insert D-in-p equation coeffs coming from tr(grad(D)) == div(D)
    foamPetscSnesHelper::InsertFvmDivUIntoPETScMatrix
    (
        p,
        D,
        jac,
        blockSize_ - 1,             // row offset
        0,                          // column offset
        solidModel::twoD() ? 2 : 3, // number of scalar components of D
        false,                      // flipSign
        pressureRowScale
    );

    // Insert p-in-D term
    // Insert "-grad(p)" (equivalent to "-div(p*I)") into the D equation
    if (pressureGradientJacobian_ == "Gauss")
    {
        // Face-interpolation (Gauss) stencil, consistent with the residual
        foamPetscSnesHelper::InsertFvmGradPGaussIntoPETScMatrix
        (
            p,
            jac,
            0,                          // row offset
            blockSize_ - 1,             // column offset
            solidModel::twoD() ? 2 : 3, // number of D components
            momentumRowScale*pScale
        );
    }
    else
    {
        foamPetscSnesHelper::InsertFvmGradIntoPETScMatrix
        (
            p,
            jac,
            0,                          // row offset
            blockSize_ - 1,             // column offset
            solidModel::twoD() ? 2 : 3, // number of scalar equations
            true,                       // flipSign
            momentumRowScale*pScale
        );
    }

    return 0;
}


label linGeomTotalDispSolid::formJacobian
(
    Mat jac,
    const Vec x
)
{
    // Copy x into the D field
    volVectorField& D = const_cast<volVectorField&>(this->D());
    vectorField& DI = D;
    foamPetscSnesHelper::ExtractFieldComponents<vector>
    (
        x,
        DI,
        0, // Location of first component
        solidModel::twoD()
      ? makeList<label>({0,1})
      : makeList<label>({0,1,2})
    );

    // Enforce the boundary conditions
    D.correctBoundaryConditions();

    if (compactVariational_)
    {
        // Block-diagonal Stage-1 approximation:
        // P = diag(K_DD, A_rec). K_DD is the existing compact scalar
        // Laplacian mechanics surrogate; A_rec is the exact constant
        // coefficient Hessian of the Wang functional.
        fvVectorMatrix approxMechanicsJ
        (
            fvm::laplacian(impKf_, D, "compactVariationalPreconditioner")
          - rho()*fvm::d2dt2(D)
        );

        if (dampingCoeff().value() > SMALL)
        {
            approxMechanicsJ -= dampingCoeff()*rho()*fvm::ddt(D);
        }

        approxMechanicsJ.relax();
        approxMechanicsJ *= 1.0/compactFRef_;

        foamPetscSnesHelper::InsertFvMatrixIntoPETScMatrix
        (
            approxMechanicsJ,
            jac,
            0,
            0,
            2
        );

        if (solvePressure())
        {
            // Mixed compact approximation: the existing low-order
            // displacement-pressure blocks, with the compact row scales,
            // plus the exact coefficient Hessians. The couplings between
            // the reconstruction coefficients and (D, p) are left to the
            // matrix-free operator
            insertPressureJacobian
            (
                jac,
                x,
                1.0/compactFRef_,
                compactERef_/compactFRef_
            );

            if (compactPressure_)
            {
                insertCompactCoefficientJacobian
                (
                    jac,
                    compactPressureReconstruction(),
                    compactPressureOffset(),
                    1,
                    pressureUnknownScale_/compactFRef_,
                    false
                );
            }
        }

        return insertCompactCoefficientJacobian
        (
            jac,
            compactReconstruction(),
            2,
            2,
            compactERef_/compactFRef_,
            true
        );
    }

    if (solvePressure())
    {
        insertPressureJacobian(jac, x, 1.0, pressureEqnScale_);
    }

    if (highOrderJacobian())
    {
        // Note: unlike the fallback fvVectorMatrix approxJ path below, we do
        // not currently apply matrix under-relaxation to the high-order
        // Jacobian assembled directly into PETSc. If this becomes important
        // for robustness, an equivalent relaxation step may need to be added.
        tmp<volScalarField> tK = mechanical().bulkModulus();
        const volScalarField& K = tK();

        tmp<volScalarField> tMu = (impK_ - K)*(3.0/4.0);
        const volScalarField& mu = tMu();

        tmp<volScalarField> tLambda = impK_ - 2.0*mu;
        const volScalarField& lambda = tLambda();

        const leastSquaresScheme& reconstruction =
            displacementLeastSquares();

        hofvm::laplacianIntoPETScMatrix
        (
            jac,
            *this,
            reconstruction,
            D,
            mu
        );

        hofvm::laplacianTransposeIntoPETScMatrix
        (
            jac,
            *this,
            reconstruction,
            D,
            mu
        );

        hofvm::laplacianTraceIntoPETScMatrix
        (
            jac,
            *this,
            reconstruction,
            D,
            lambda
        );

        if (momentumStabilisation().supportsHighOrderResidual())
        {
            hofvm::insertAlphaStabIntoPETScMatrix
            (
                jac,
                *this,
                reconstruction,
                D,
                impKf_,
                momentumStabilisation().scaleFactor()
            );
        }

        fvVectorMatrix transientJ
        (
          - rho()*hofvm::d2dt2(D)
        );

        if (dampingCoeff().value() > SMALL)
        {
            transientJ -= dampingCoeff()*rho()*fvmDdtVectorCompat(D);
        }

        foamPetscSnesHelper::InsertFvMatrixIntoPETScMatrix
        (
            transientJ, jac, 0, 0, solidModel::twoD() ? 2 : 3
        );
    }
    else
    {
        // Calculate a segregated approximation of the Jacobian
        fvVectorMatrix approxJ
        (
            momentumStabilisation().vectorJacobian(D, &impKf_)
          - rho()*fvm::d2dt2(D)
        );

        if (dampingCoeff().value() > SMALL)
        {
            approxJ -= dampingCoeff()*rho()*fvm::ddt(D);
        }

        // Optional: under-relaxation of the linear system
        approxJ.relax();

        // Convert fvMatrix matrix to PETSc matrix
        foamPetscSnesHelper::InsertFvMatrixIntoPETScMatrix
        (
            approxJ, jac, 0, 0, solidModel::twoD() ? 2 : 3
        );
    }

    return 0;
}


label linGeomTotalDispSolid::setUpPreconditioner(PC pc)
{
    if (compactPreconditionerPtr_.valid())
    {
        return compactPreconditionerPtr_->setUp(pc);
    }

    return 0;
}


label linGeomTotalDispSolid::preconditionWithPC(PC pc, Vec y, const Vec x)
{
    if (compactPreconditionerPtr_.valid())
    {
        return compactPreconditionerPtr_->apply(pc, x, y);
    }

    return precondition(y, x);
}


label linGeomTotalDispSolid::precondition
(
    Vec y,         // Output: y = M^{-1} x
    const Vec x    // Input: vector to be preconditioned
)
{
#ifdef OPENFOAM_COM
    // Take references
    const fvMesh& mesh = this->mesh();
    volVectorField& D = this->D();

    // Extract algebraic RHS (per-cell vector)
    vectorField rhs(mesh.nCells(), vector::zero);
    foamPetscSnesHelper::ExtractFieldComponents<vector>
    (
        x,
        rhs,
        0, // first component location
        solidModel::twoD() ? makeList<label>({0,1})
                           : makeList<label>({0,1,2})
    );

    // Unit normal vectors at the faces
    const surfaceVectorField n(mesh.Sf()/mesh.magSf());

#ifdef OPENFOAM_NOT_EXTEND
    SolverPerformance<vector>::debug = 0;
#else
    blockLduMatrix::debug = 0;
#endif

    // Build scalar Laplacian for this component
    fvVectorMatrix DEqn(fvm::laplacian(impKf_, D, "preconditionD"));

    // Overwrite the source
    DEqn.source() = rhs;

    // Solve
    DEqn.solve("preconditionD");

    // Write back to PETSc y
    foamPetscSnesHelper::InsertFieldComponents<vector>
    (
        D,
        y,
        0, // first component location
        solidModel::twoD() ? makeList<label>({0,1})
                           : makeList<label>({0,1,2})
    );

#ifdef OPENFOAM_NOT_EXTEND
    SolverPerformance<vector>::debug = 1;
#else
    blockLduMatrix::debug = 1;
#endif

#else // Not OPENFOAM_COM
    FatalErrorInFunction
        << "precondition(...) not implemented for this version of OpenFOAM"
        << exit(FatalError);
#endif

    return 0;
}

#endif // USE_PETSC


tmp<vectorField> linGeomTotalDispSolid::tractionBoundarySnGrad
(
    const vectorField& traction,
    const scalarField& pressure,
    const fvPatch& patch
) const
{
    // Patch index
    const label patchID = patch.index();

    // Patch mechanical property
    const scalarField& impK = impK_.boundaryField()[patchID];

    // Patch reciprocal implicit stiffness field
    const scalarField& rImpK = rImpK_.boundaryField()[patchID];

    // Patch gradient
    const tensorField& pGradD = gradD().boundaryField()[patchID];

    // Patch stress
    const symmTensorField& pSigma = sigma().boundaryField()[patchID];

    // Patch unit normals
    const vectorField n(patch.nf());

    // Return patch snGrad
    return tmp<vectorField>
    (
        new vectorField
        (
            (
                (traction - n*pressure)
              - (n & (pSigma - impK*pGradD))
            )*rImpK
        )
    );
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace solidModels

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

// ************************************************************************* //
