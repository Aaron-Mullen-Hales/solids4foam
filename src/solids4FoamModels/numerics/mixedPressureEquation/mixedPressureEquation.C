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

#include "mixedPressureEquation.H"
#include "compactVariationalState.H"
#include "stabilisationModel.H"
#include "kExactLeastSquares.H"
#include "emptyFvPatch.H"
#include "fvm.H"
#include "fvc.H"
#include "fvMatrices.H"

// * * * * * * * * * * * * * * Static Data Members * * * * * * * * * * * * * //

namespace Foam
{
    defineTypeNameAndDebug(mixedPressureEquation, 0);
}


// * * * * * * * * * * * * * Private Member Functions  * * * * * * * * * * * //

Foam::mixedPressureEquation::facePressureType
Foam::mixedPressureEquation::selectFacePressure
(
    const solidModel& solid,
    const compactVariationalState* compactPtr
)
{
    if (compactPtr)
    {
        return
            compactPtr->compactPressure()
          ? facePressureType::compact
          : facePressureType::linear;
    }

    if
    (
        solid.highOrderResidual()
     && solid.solidModelDict().subDict("highOrderCoeffs").found("pressure")
    )
    {
        // Moving least squares or k-exact pressure reconstruction
        return facePressureType::leastSquares;
    }

    return facePressureType::linear;
}


void Foam::mixedPressureEquation::setScaling()
{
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
        if (facePressure_ != facePressureType::compact)
        {
            FatalErrorInFunction
                << "pressureDefectStabilisation requires the compact "
                << "variational mixed formulation with a compact pressure "
                << "reconstruction (highOrderCoeffs.pressure.type "
                << "compactVariational)" << abort(FatalError);
        }

        const label lengthPower =
            compactPtr_->pressureReconstruction().functionalLengthPower();

        if (lengthPower != 1)
        {
            FatalErrorInFunction
                << "pressureDefectStabilisation requires "
                << "highOrderCoeffs.pressure.functionalLengthPower 1 "
                << "(mass-scaled functional w_q d); found "
                << lengthPower << abort(FatalError);
        }

        Info<< "Pressure-defect stabilisation: gamma = "
            << pressureDefectStabilisation_ << endl;
    }

    if (pressureProjectionDefect_ < 0)
    {
        FatalErrorInFunction
            << "pressureProjectionDefect must be non-negative, found "
            << pressureProjectionDefect_ << abort(FatalError);
    }

    // Volume-weighted average of 2*mu
    const fvMesh& mesh = solid_.mesh();
    const scalarField twoMu
    (
        2.0*solid_.mechanical().shearModulus()().primitiveField()
    );
    twoMuRef_ = gSum(twoMu*mesh.V())/gSum(mesh.V());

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
                readScalar
                (
                    solid_.solidModelDict().lookup("pressureUnknownScaleValue")
                );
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

    const word stiffness
    (
        solid_.solidModelDict().lookupOrDefault<word>
        (
            "mixedImplicitStiffness", "fourThirdsMu"
        )
    );

    Info<< "Mixed formulation: impK = "
        << (stiffness == "twoMu" ? "2" : "(4/3)") << "*mu"
        << ", pressureEqnScale = " << pressureEqnScale_
        << " (pressureScaleFactor = " << pressureScaleFactor_
        << ", pressureScaleByTwoMu = " << pressureScaleByTwoMu_
        << ", 2*mu = " << twoMuRef_ << ")" << nl
        << "PETSc pressure unknown scale = " << pressureUnknownScale_
        << " (scaleMixedPetScFields = " << scaleMixedPetScFields_
        << ", pressureUnknownScale = " << pressureUnknownScaleType_ << ")"
        << nl << "pressureGradientJacobian = " << pressureGradientJacobian_
        << ", pressureGauge = " << pressureGauge_ << endl;

    if (compactPtr_ && pressureEqnScale_ != 1.0)
    {
        Info<< "    (the compact path keeps its own row scaling E_ref/F_ref "
            << "for the pressure rows; pressureEqnScale is not applied)"
            << endl;
    }
}


Foam::scalar Foam::mixedPressureEquation::reconstructedPressure
(
    const volScalarField& p,
    const label cellI,
    const point& x
) const
{
    if (facePressure_ == facePressureType::compact)
    {
        return compactPtr_->pressureValue(p.primitiveField(), cellI, x);
    }

    // Moving least squares or k-exact: the polynomial is rebuilt from the
    // neighbouring cell pressures
    return solid_.pressureLeastSquares().valueAtPoint(p, cellI, x);
}


Foam::tmp<Foam::scalarField>
Foam::mixedPressureEquation::leastSquaresMeanDivergence
(
    const volVectorField& D
) const
{
    // (1/V) int_cell div(D_P) dV = (1/V) sum_f int_f D_P . n dGamma, with
    // D_P the reconstruction polynomial of the cell itself on all of its
    // faces (divergence theorem). The mechanics face rule (order p - 1)
    // integrates the cell polynomial exactly for p = 3
    const fvMesh& mesh = solid_.mesh();
    const leastSquaresScheme& reconstruction = solid_.displacementLeastSquares();
    const CompactListList<point>& points =
        reconstruction.quadrature().faceQuadPoints();
    const CompactListList<scalar>& weights =
        reconstruction.quadrature().faceQuadWeights();
    const labelUList& owner = mesh.owner();
    const labelUList& neighbour = mesh.neighbour();
    const vectorField& faceAreas = mesh.faceAreas();

    tmp<scalarField> tResult(new scalarField(mesh.nCells(), 0.0));
    scalarField& result = tResult.ref();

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


const Foam::pressureProjectionDefect&
Foam::mixedPressureEquation::projectionDefect() const
{
    if (!projectionDefectPtr_.valid())
    {
        const dictionary& solidDict = solid_.solidModelDict();
        const dictionary coeffs
        (
            solidDict.subOrEmptyDict("pressureProjectionDefectCoeffs")
        );

        // Defaults from the pressure reconstruction
        label order = 1;
        word method = "lowOrder";
        if (solidDict.found("highOrderCoeffs"))
        {
            const dictionary& ho = solidDict.subDict("highOrderCoeffs");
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
                solid_.mesh(),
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


// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * //

Foam::mixedPressureEquation::mixedPressureEquation
(
    const solidModel& solid,
    const foamPetscSnesHelper& petsc,
    const compactVariationalState* compactPtr,
    const label pressureIndex,
    const surfaceScalarField& impKf,
    const volScalarField& rKappa
)
:
    solid_(solid),
    petsc_(petsc),
    compactPtr_(compactPtr),
    pressureIndex_(pressureIndex),
    impKf_(impKf),
    rKappa_(rKappa),
    facePressure_(selectFacePressure(solid, compactPtr)),
    scaleMixedPetScFields_
    (
        solid.solidModelDict().lookupOrDefault<Switch>
        (
            "scaleMixedPetScFields", false
        )
    ),
    pressureUnknownScaleType_
    (
        solid.solidModelDict().lookupOrDefault<word>
        (
            "pressureUnknownScale", "twoMu"
        )
    ),
    pressureUnknownScale_(1.0),
    pressureScaleFactor_
    (
        solid.solidModelDict().lookupOrDefault<scalar>
        (
            "pressureScaleFactor", 1.0
        )
    ),
    pressureScaleByTwoMu_
    (
        solid.solidModelDict().lookupOrDefault<Switch>
        (
            "pressureScaleByTwoMu", false
        )
    ),
    twoMuRef_(1.0),
    pressureEqnScale_(1.0),
    pressureGauge_
    (
        solid.solidModelDict().lookupOrDefault<word>("pressureGauge", "none")
    ),
    pressureGradientJacobian_
    (
        solid.solidModelDict().lookupOrDefault<word>
        (
            "pressureGradientJacobian", "leastSquares"
        )
    ),
    zeroPressureStabBoundaryFlux_
    (
        solid.solidModelDict().lookupOrDefault<Switch>
        (
            "zeroPressureStabilisationBoundaryFlux", false
        )
    ),
    pressureDefectStabilisation_
    (
        solid.solidModelDict().lookupOrDefault<scalar>
        (
            "pressureDefectStabilisation", 0.0
        )
    ),
    pressureProjectionDefect_
    (
        solid.solidModelDict().lookupOrDefault<scalar>
        (
            "pressureProjectionDefect", 0.0
        )
    ),
    projectionDefectPtr_()
{
    setScaling();
}


// * * * * * * * * * * * * * * * Static Functions  * * * * * * * * * * * * * //

Foam::scalar Foam::mixedPressureEquation::implicitStiffnessFactor
(
    const dictionary& dict
)
{
    // The implicit stiffness only scales the approximate Jacobian and the
    // stabilisation terms. For the mixed formulation the default is the
    // scalar-Laplacian surrogate of div(dev(sigma)):
    //     mu*lap(D) + (1/3)*mu*grad(div(D))  ->  (4/3)*mu
    // as for tangentRequest::scalarDeviatoric in the mechanicalConstitutiveLaw
    // framework. twoMu selects 2*mu, as in the mixed paper branch
    const word stiffness
    (
        dict.lookupOrDefault<word>("mixedImplicitStiffness", "fourThirdsMu")
    );

    if (stiffness == "twoMu")
    {
        return 2.0;
    }
    else if (stiffness != "fourThirdsMu")
    {
        FatalErrorInFunction
            << "Unknown mixedImplicitStiffness " << stiffness
            << ". Valid options are fourThirdsMu and twoMu"
            << abort(FatalError);
    }

    return 4.0/3.0;
}


// * * * * * * * * * * * * * * * Member Functions  * * * * * * * * * * * * * //

void Foam::mixedPressureEquation::setBoundaryValues(volScalarField& p) const
{
    if (facePressure_ == facePressureType::linear)
    {
        return;
    }

    // Boundary-face values of the pressure are not prescribed. Replace the
    // values supplied by the boundary condition (typically zeroGradient) by
    // the one-sided trace of the cell reconstruction at the face centre, so
    // that the pressure gradient and the pressure stabilisation see a
    // boundary value of the same accuracy as the reconstruction
    const fvMesh& mesh = solid_.mesh();

    forAll(p.boundaryField(), patchI)
    {
        const fvPatch& patch = mesh.boundary()[patchI];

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


void Foam::mixedPressureEquation::replaceVolumetricStress
(
    const volScalarField& p,
    CompactListList<symmTensor>& sigmaQuad
) const
{
    const fvMesh& mesh = solid_.mesh();
    const CompactListList<point>& points =
        solid_.displacementLeastSquares().quadrature().faceQuadPoints();
    const labelUList& owner = mesh.owner();
    const labelUList& neighbour = mesh.neighbour();

    if (facePressure_ != facePressureType::linear)
    {
        // High-order face pressure: the reconstructed pressure at each
        // mechanics quadrature point. Internal faces take the mean of the
        // owner and neighbour traces; boundary faces the one-sided trace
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
        // Low-order face pressure: one linearly interpolated value for all
        // quadrature points of a face; boundary faces take the boundary
        // condition of p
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


Foam::tmp<Foam::scalarField> Foam::mixedPressureEquation::volumetricStrain
(
    const volVectorField& D,
    const volTensorField& gradD
) const
{
    // The pressure equation balances p against div(D) in each cell, so
    // div(D) must mean the same thing as the unknowns: a cell average where
    // D and p are cell averages, a centroid value where they are point values

    if (compactPtr_)
    {
        // Compact variational: exact cell average of the cell polynomial
        return compactPtr_->cellAverageDivergence();
    }

    const leastSquaresScheme& reconstruction = solid_.displacementLeastSquares();

    if
    (
        isA<kExactLeastSquares>(reconstruction)
     && reconstruction.polynomialOrder() >= 3
    )
    {
        // k-exact: cell average of div(D) of the cell polynomial. For
        // degree >= 3 it differs from the centroid value by O(h^2)
        return leastSquaresMeanDivergence(D);
    }

    // Moving least squares (point values at the centroids): exact
    // collocation at the centroid. Also used by k-exact of degree 2, where
    // the centroid value of div(D) equals its cell mean
    return tmp<scalarField>(new scalarField(tr(gradD.primitiveField())));
}


void Foam::mixedPressureEquation::updateRAUf
(
    surfaceScalarField& rAUf,
    volVectorField& D
) const
{
    // Dimensional consistency factor: makes the stabilisation term (built
    // with rAUf in [Pa]) dimensionally match the pressure equation
    const dimensionedScalar one
    (
        "one", dimensionSet(-2, 4, 4, 0, 0, 0, 0), 1.0
    );

    // Positive face-interpolated reciprocal of the approximate momentum
    // matrix diagonal, in [Pa]
    fvVectorMatrix approxMomJ
    (
        fvm::laplacian(impKf_, D, "laplacian(DD,D)")
      - solid_.rho()*fvm::d2dt2(D)
    );
    approxMomJ.relax();
    rAUf = -1.0/(fvc::interpolate(approxMomJ.A())*one);
}


Foam::tmp<Foam::scalarField> Foam::mixedPressureEquation::residual
(
    const volScalarField& p,
    const volVectorField& D,
    const volTensorField& gradD,
    const stabilisationModel& pressureStabilisation,
    const surfaceScalarField& rAUf
) const
{
    // Dimensional consistency factor: makes the stabilisation term (built
    // with rAUf in [Pa]) dimensionally match the pressure equation
    const dimensionedScalar one
    (
        "one", dimensionSet(-2, 4, 4, 0, 0, 0, 0), 1.0
    );

    const fvMesh& mesh = solid_.mesh();

    tmp<scalarField> tPressureResidual(new scalarField(mesh.nCells(), 0.0));
    scalarField& pressureResidual = tPressureResidual.ref();

    // 1. The pressure equation per unit volume:
    //        -p/kappa + stabilisation - div(D)
    if (solid_.highOrderResidual())
    {
        // Volumetric strain consistent with the displacement unknowns
        const tmp<scalarField> tDivD = volumetricStrain(D, gradD);

        tmp<volScalarField> tStabilisation;

        if (zeroPressureStabBoundaryFlux_)
        {
            // The stabilisation flux compares the compact normal gradient
            // with the interpolated cell gradient. On a boundary face the
            // former comes from the boundary condition of p (zero for
            // zeroGradient) and the difference is not a truncation error:
            // remove it
            surfaceScalarField stabFlux
            (
                rAUf*mesh.magSf()*pressureStabilisation.faceScalar()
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
                    pressureStabilisation.cellScalar(&rAUf, true)
                )
            );
        }

        const volScalarField volumetric
        (
          - p*rKappa_
          + tStabilisation()*one
        );

        pressureResidual = volumetric.primitiveField() - tDivD();
    }
    else
    {
        // Low order: the cell-centre gradient gives div(D)
        const volScalarField pressureEqn
        (
          - p*rKappa_
          + pressureStabilisation.cellScalar(&rAUf, true)*one
          - tr(gradD)
        );

        pressureResidual = pressureEqn.primitiveField();
    }

    // 2. Extensive form (per cell, like the momentum rows)
    pressureResidual *= mesh.V();

    // 3. Optional penalties, scaled by 1/(2 mu_ref) so that they are
    //    dimensionally a pressure equation term
    if (pressureDefectStabilisation_ > 0)
    {
        // -(gamma/(2 mu_ref)) dJ_p/dp: derivative of the compact pressure
        // functional with respect to the cell averages at fixed
        // coefficients (the "defect" of the pressure polynomials)
        scalarField defectGradient;
        compactPtr_->pressureReconstruction().functionalCellAverageGradient
        (
            p.primitiveField(),
            compactPtr_->pressureCoeffs(),
            defectGradient
        );
        pressureResidual -=
            (pressureDefectStabilisation_/twoMuRef_)*defectGradient;
    }

    if (pressureProjectionDefect_ > 0)
    {
        // -(gamma/(2 mu_ref)) R^T V R p: polynomial-preserving
        // projection-defect penalty (see pressureProjectionDefect)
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

    // 4. Row scaling (no effect on the converged solution)
    if (compactPtr_)
    {
        // Same displacement-like scale as the other compact rows
        pressureResidual *= compactPtr_->pressureRowScale();
    }
    else if (pressureEqnScale_ != 1.0)
    {
        pressureResidual *= pressureEqnScale_;
    }

    return tPressureResidual;
}


#ifdef USE_PETSC
void Foam::mixedPressureEquation::extract
(
    const Vec x,
    volScalarField& p
) const
{
    scalarField& pI = p;
    petsc_.ExtractFieldComponents<scalar>(x, pI, pressureIndex_);
    if (pressureUnknownScale_ != 1.0)
    {
        pI *= pressureUnknownScale_;
    }
    p.correctBoundaryConditions();
}


void Foam::mixedPressureEquation::insert
(
    const volScalarField& p,
    Vec x
) const
{
    petsc_.InsertFieldComponents<scalar>
    (
        scalarField(p.primitiveField()/pressureUnknownScale_),
        x,
        pressureIndex_
    );
}


void Foam::mixedPressureEquation::insertJacobian
(
    Mat jac,
    const Vec x,
    volScalarField& p,
    volVectorField& D,
    const stabilisationModel& pressureStabilisation,
    surfaceScalarField& rAUf,
    const scalar momentumRowScale,
    const scalar pressureRowScale
) const
{
    // Dimensional consistency factor: makes the stabilisation term (built
    // with rAUf in [Pa]) dimensionally match the pressure equation
    const dimensionedScalar one
    (
        "one", dimensionSet(-2, 4, 4, 0, 0, 0, 0), 1.0
    );

    const label nD = solid_.twoD() ? 2 : 3;

    // Pressure at the linearisation state (p = scale*pHat)
    extract(x, p);

    // Columns of the pressure unknown carry its scale
    const scalar pScale = pressureUnknownScale_;

    updateRAUf(rAUf, D);

    // 1. Pressure-pressure block: -V/kappa and the stabilisation Laplacian
    {
        fvScalarMatrix approxPressureJ
        (
          - fvm::Sp(rKappa_, p)
          + one*pressureStabilisation.scalarJacobian(p, &rAUf)
        );

        if (pressureDefectStabilisation_ > 0)
        {
            // Value-jump (cell-average) part of the defect stabilisation:
            // -(gamma/(2 mu_ref)) sum_f c_f (p_P - p_N), c_f = sum_q w_q d.
            // The coefficient part (through b) is left to the matrix-free
            // operator
            fvScalarMatrix defectJ
            (
                p,
                rKappa_.dimensions()*p.dimensions()*dimVolume
            );
            defectJ.upper() =
                (pressureDefectStabilisation_/twoMuRef_)
               *compactPtr_->pressureReconstruction().functionalFaceWeights();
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

        petsc_.InsertFvMatrixIntoPETScMatrix<scalar>
        (
            approxPressureJ, jac, pressureIndex_, pressureIndex_, 1
        );
    }

    // 2. Displacement in the pressure rows: div(D) = tr(grad(D))
    petsc_.InsertFvmDivUIntoPETScMatrix
    (
        p,
        D,
        jac,
        pressureIndex_,             // row offset
        0,                          // column offset
        nD,                         // number of scalar components of D
        false,                      // flipSign
        pressureRowScale
    );

    // 3. Pressure in the momentum rows: -grad(p) = -div(p*I)
    if (pressureGradientJacobian_ == "Gauss")
    {
        // Face-interpolation (Gauss) stencil, consistent with the residual
        petsc_.InsertFvmGradPGaussIntoPETScMatrix
        (
            p,
            jac,
            0,                          // row offset
            pressureIndex_,             // column offset
            nD,                         // number of D components
            momentumRowScale*pScale
        );
    }
    else
    {
        petsc_.InsertFvmGradIntoPETScMatrix
        (
            p,
            jac,
            0,                          // row offset
            pressureIndex_,             // column offset
            nD,                         // number of scalar equations
            true,                       // flipSign
            momentumRowScale*pScale
        );
    }
}
#endif


// ************************************************************************* //
