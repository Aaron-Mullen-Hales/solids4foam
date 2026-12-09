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

#include "compactVariationalState.H"
#include "fvm.H"
#include "fvc.H"
#include "fvMatrices.H"
#include "emptyFvPatch.H"
#include "solidTractionFvPatchVectorField.H"
#include "fixedDisplacementFvPatchVectorField.H"
#ifdef USE_PETSC
    #include "petscErrorHandling.H"
#endif

// * * * * * * * * * * * * * * Static Data Members * * * * * * * * * * * * * //

namespace Foam
{
    defineTypeNameAndDebug(compactVariationalState, 0);
}


// * * * * * * * * * * * * * Private Member Functions  * * * * * * * * * * * //

bool Foam::compactVariationalState::selectCompactPressure
(
    const solidModel& solid,
    const bool solvePressure
)
{
    if (!solvePressure)
    {
        return false;
    }

    const dictionary& hoDict =
        solid.solidModelDict().subDict("highOrderCoeffs");

    if (!hoDict.found("pressure"))
    {
        // No pressure reconstruction: the face pressure is the linear
        // interpolation of the two cell values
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


Foam::label Foam::compactVariationalState::calcBlockSize() const
{
    // [Dx Dy | a1x a1y ... aKx aKy | b1 ... bKp | p]
    label size = 2*(displacementCoeffs_.size() + 1);

    if (solvePressure_)
    {
        size += pressureCoeffs_.size();

        // The pressure itself
        ++size;
    }

    return size;
}


void Foam::compactVariationalState::writeInfo() const
{
    const compactVariationalReconstruction& reconstruction =
        displacementReconstruction();

    // Report the rules actually selected by fvMeshQuadrature: the point
    // count of the first face that has quadrature points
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
        << "    E_ref = " << ERef_ << nl
        << "    U_ref = " << URef_ << nl
        << "    F_ref = " << FRef_ << endl;

    if (solvePressure_)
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
                << pressureReconstruction().polynomialOrder()
                << ", pressure coefficients = "
                << pressureCoeffs_.size()
                << ", first offset = " << pressureCoeffOffset()
                << endl;
        }
    }
}


#ifdef USE_PETSC
Foam::label Foam::compactVariationalState::insertCoefficientHessian
(
    Mat jac,
    const compactVariationalReconstruction& reconstruction,
    const label firstOffset,
    const label nComponents,
    const scalar rowScale,
    const bool prescribedBoundaryValues
) const
{
    // The functional is a sum over faces of squared jumps between the
    // polynomials of the two neighbouring cells (value and normal
    // derivatives), so its Hessian couples a cell only to its face
    // neighbours: blocks P-P, P-N, N-P and N-N per internal face. It does
    // not depend on the unknowns and is inserted exactly.

    const fvMesh& mesh = solid_.mesh();
    const CompactListList<point>& points =
        reconstruction.variationalQuadrature().faceQuadPoints();
    const CompactListList<scalar>& weights =
        reconstruction.variationalQuadrature().faceQuadWeights();
    const labelUList& owner = mesh.owner();
    const labelUList& neighbour = mesh.neighbour();
    const vectorField& centres = mesh.C();
    const vectorField& faceCentres = mesh.faceCentres();
    const vectorField& faceAreas = mesh.faceAreas();
    const label nCoeff = reconstruction.nCoefficients();
    const label nRows = reconstruction.polynomialOrder() + 1;
    const label blockSize = blockSize_;
    const foamPetscSnesHelper& petsc = petsc_;

    // Add one nCoeff x nCoeff block, repeated for each component, to the
    // (rowCell, colCell) block of the PETSc matrix
    auto insertBlock =
    [&petsc, jac, nCoeff, rowScale, firstOffset, nComponents, blockSize]
    (
        const label rowCell,
        const label colCell,
        const List<scalar>& coefficientBlock
    )
    {
        List<PetscScalar> values(blockSize*blockSize, 0.0);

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
                    values[row*blockSize + col] = coefficient;
                }
            }
        }

        const PetscInt globalRow = petsc.globalCells().toGlobal(rowCell);
        const PetscInt globalCol = petsc.globalCells().toGlobal(colCell);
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

    for (label faceI = 0; faceI < mesh.nInternalFaces(); ++faceI)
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

                    // Sum over the value row and the length-weighted
                    // normal-derivative rows of the functional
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

    // Boundary faces with a prescribed displacement add the jump between
    // the cell polynomial and the boundary value
    const volVectorField& D = solid_.D();

    forAll(mesh.boundary(), patchI)
    {
        const fvPatch& patch = mesh.boundary()[patchI];

        if (isA<emptyFvPatch>(patch))
        {
            continue;
        }

        if (isA<solidTractionFvPatchVectorField>(D.boundaryField()[patchI]))
        {
            // No prescribed value: no boundary term in the functional
            continue;
        }

        if
        (
            !isA<fixedDisplacementFvPatchVectorField>
            (
                D.boundaryField()[patchI]
            )
        )
        {
            FatalErrorInFunction
                << compactVariationalReconstruction::typeName
                << " coefficient Jacobian supports only fixedDisplacement-"
                << "derived, solidTraction-derived and empty patches. Patch "
                << patch.name() << " has field type "
                << D.boundaryField()[patchI].type() << abort(FatalError);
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


void Foam::compactVariationalState::addPressureTractionBoundaryTerm
(
    const scalarField& pCellAverages,
    List<scalarField>& result
) const
{
    // On a traction boundary the total traction t is prescribed, so the
    // pressure there must satisfy  p = 2 mu n.dev(eps).n - n.t.  This term
    // adds the squared mismatch of that relation to the pressure functional
    // (as if the boundary were a mirrored neighbour at distance d_f), which
    // gives the pressure polynomial boundary information it otherwise
    // lacks. The mismatch is zero for any exact (u, p) pair the cell
    // polynomials reproduce, so the term keeps polynomial reproduction.

    const compactVariationalReconstruction& pRec = pressureReconstruction();
    const compactVariationalReconstruction& uRec = displacementReconstruction();
    const fvMesh& mesh = solid_.mesh();
    const volVectorField& D = solid_.D();

    // Traction data live at the mechanics face quadrature points
    const CompactListList<point>& points = uRec.quadrature().faceQuadPoints();
    const CompactListList<scalar>& weights =
        uRec.quadrature().faceQuadWeights();

    const scalarField mu(solid_.mechanical().shearModulus()().primitiveField());
    const vectorField& centres = mesh.C();
    const vectorField& faceCentres = mesh.faceCentres();
    const vectorField& faceAreas = mesh.faceAreas();

    forAll(D.boundaryField(), patchI)
    {
        if (!isA<solidTractionFvPatchVectorField>(D.boundaryField()[patchI]))
        {
            continue;
        }

        const solidTractionFvPatchVectorField& tracPatch =
            refCast<const solidTractionFvPatchVectorField>
            (
                D.boundaryField()[patchI]
            );

        // Total traction (including any pressure) at the quadrature points
        autoPtr<CompactListList<vector>> tQuad =
            tracPatch.evaluateQuadrature();
        const CompactListList<vector>& tValues = tQuad();

        const labelUList& faceCells = mesh.boundary()[patchI].faceCells();
        const label start = mesh.boundaryMesh()[patchI].start();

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
                        pressureCoeffs_,
                        cellP,
                        x
                    );

                // OpenFOAM convention (grad D)_ij = d_i D_j
                const tensor gradU =
                    uRec.polynomialGradient(displacementCoeffs_, cellP, x);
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


// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * //

Foam::compactVariationalState::compactVariationalState
(
    const solidModel& solid,
    const foamPetscSnesHelper& petsc,
    const volScalarField& impK,
    const bool solvePressure
)
:
    solid_(solid),
    petsc_(petsc),
    solvePressure_(solvePressure),
    compactPressure_(selectCompactPressure(solid, solvePressure)),
    displacementCoeffs_(displacementReconstruction().nCoefficients()),
    pressureCoeffs_
    (
        compactPressure_ ? pressureReconstruction().nCoefficients() : 0
    ),
    ERef_(gAverage(impK.primitiveField())),
    URef_
    (
        solid.solidModelDict().lookupOrDefault<scalar>
        (
            "compactVariationalURef", 1.0
        )
    ),
    FRef_(ERef_*URef_),
    pressureTractionBoundary_
    (
        solid.solidModelDict().lookupOrDefault<scalar>
        (
            "pressureTractionBoundary", 0.0
        )
    ),
    reportResidualNorms_
    (
        solid.solidModelDict().lookupOrDefault<Switch>
        (
            "reportCompactResidualNorms", false
        )
    ),
    blockSize_(calcBlockSize())
#ifdef USE_PETSC
   ,preconditionerPtr_()
#endif
{
    // Limits of the current implementation
    if (!solid_.twoD())
    {
        FatalErrorInFunction
            << compactVariationalReconstruction::typeName
            << " currently requires 2-D mechanics" << abort(FatalError);
    }

    if (solid_.highOrderJacobian())
    {
        FatalErrorInFunction
            << "highOrderJacobian must be false for the "
            << compactVariationalReconstruction::typeName
            << " block-diagonal preconditioner" << abort(FatalError);
    }

    if (solid_.solidModelDict().lookupOrDefault<Switch>("predictor", false))
    {
        FatalErrorInFunction
            << "predictor must be false for the static "
            << compactVariationalReconstruction::typeName
            << " formulation" << abort(FatalError);
    }

    if (ERef_ <= VSMALL || URef_ <= VSMALL)
    {
        FatalErrorInFunction
            << "Compact residual reference scales must be positive: "
            << "E_ref=" << ERef_ << ", U_ref=" << URef_
            << abort(FatalError);
    }

    // pressureTractionBoundary is only read by the mixed formulation (as
    // before the refactor: a displacement-only case ignores it)
    if (solvePressure_ && pressureTractionBoundary_ < 0)
    {
        FatalErrorInFunction
            << "pressureTractionBoundary must be non-negative, found "
            << pressureTractionBoundary_ << abort(FatalError);
    }

    if (solvePressure_ && pressureTractionBoundary_ > 0 && !compactPressure_)
    {
        FatalErrorInFunction
            << "pressureTractionBoundary requires the compact variational "
            << "mixed formulation with a compact pressure reconstruction "
            << "(highOrderCoeffs.pressure.type compactVariational)"
            << abort(FatalError);
    }

    // All coefficients start from zero
    const label nCells = solid_.mesh().nCells();

    forAll(displacementCoeffs_, coeffI)
    {
        displacementCoeffs_[coeffI].setSize(nCells);
        displacementCoeffs_[coeffI] = vector::zero;
    }

    forAll(pressureCoeffs_, coeffI)
    {
        pressureCoeffs_[coeffI].setSize(nCells);
        pressureCoeffs_[coeffI] = 0.0;
    }

    // Let generic users of the reconstruction interface (function objects,
    // e.g. the MMS error) evaluate the displacement polynomial
    displacementReconstruction().attachState(displacementCoeffs_);

    writeInfo();

    if (compactPressure_ && pressureTractionBoundary_ > 0)
    {
        Info<< "Pressure-reconstruction traction-boundary term: beta = "
            << pressureTractionBoundary_ << endl;
    }

#ifdef USE_PETSC
    if (solid_.solidModelDict().found("compactPreconditioner"))
    {
        // Layout [D | a | (b) | (p)]: D (fields 0, 1) and the pressure
        // (last field) are physical; everything in between is a coefficient
        labelList physical({0, 1});
        if (solvePressure_)
        {
            physical.append(blockSize_ - 1);
        }
        labelList coefficients;
        const label last = solvePressure_ ? blockSize_ - 1 : blockSize_;
        for (label fieldI = 2; fieldI < last; ++fieldI)
        {
            coefficients.append(fieldI);
        }

        preconditionerPtr_.reset
        (
            new compactMixedPreconditioner
            (
                blockSize_,
                physical,
                coefficients,
                solid_.solidModelDict().subDict("compactPreconditioner")
                   .lookupOrDefault<word>("variant", "full")
            )
        );

        Info<< "compactPreconditioner selected (use -pc_type physics)"
            << endl;
    }
#endif
}


// * * * * * * * * * * * * * * * * * Selectors * * * * * * * * * * * * * * * //

bool Foam::compactVariationalState::active(const solidModel& solid)
{
    return
        solid.highOrderResidual()
     && isA<compactVariationalReconstruction>
        (
            solid.displacementLeastSquares()
        );
}


// * * * * * * * * * * * * * * * Member Functions  * * * * * * * * * * * * * //

const Foam::compactVariationalReconstruction&
Foam::compactVariationalState::displacementReconstruction() const
{
    return refCast<const compactVariationalReconstruction>
    (
        solid_.displacementLeastSquares()
    );
}


const Foam::compactVariationalReconstruction&
Foam::compactVariationalState::pressureReconstruction() const
{
    return refCast<const compactVariationalReconstruction>
    (
        solid_.pressureLeastSquares()
    );
}


void Foam::compactVariationalState::cellGradients(tensorField& gradD) const
{
    displacementReconstruction().cellGradients(displacementCoeffs_, gradD);
}


void Foam::compactVariationalState::faceGradients
(
    CompactListList<tensor>& gradDQuad
) const
{
    displacementReconstruction().mechanicsFaceGradients
    (
        displacementCoeffs_,
        gradDQuad
    );
}


Foam::tmp<Foam::scalarField>
Foam::compactVariationalState::cellAverageDivergence() const
{
    // D and p are cell averages in this scheme, so the volumetric strain
    // that balances p is the exact cell average of div(D) of the cell
    // polynomial, not its value at the centroid
    tensorField meanGradD(solid_.mesh().nCells(), tensor::zero);
    displacementReconstruction().cellAverageGradients
    (
        displacementCoeffs_,
        meanGradD
    );

    return tmp<scalarField>(new scalarField(tr(meanGradD)));
}


Foam::scalar Foam::compactVariationalState::pressureValue
(
    const scalarField& pCellAverages,
    const label cellI,
    const point& x
) const
{
    return pressureReconstruction().polynomialValue
    (
        pCellAverages,
        pressureCoeffs_,
        cellI,
        x
    );
}


#ifdef USE_PETSC
void Foam::compactVariationalState::extract
(
    const Vec x,
    const scalar pressureUnknownScale
)
{
    // a_k occupies block fields 2(k+1) and 2(k+1)+1
    forAll(displacementCoeffs_, coeffI)
    {
        petsc_.ExtractFieldComponents<vector>
        (
            x,
            displacementCoeffs_[coeffI],
            2*(coeffI + 1),
            makeList<label>({0, 1})
        );
    }

    // b_k follow the displacement coefficients, one scalar each
    forAll(pressureCoeffs_, coeffI)
    {
        petsc_.ExtractFieldComponents<scalar>
        (
            x,
            pressureCoeffs_[coeffI],
            pressureCoeffOffset() + coeffI
        );
        if (pressureUnknownScale != 1.0)
        {
            pressureCoeffs_[coeffI] *= pressureUnknownScale;
        }
    }
}


void Foam::compactVariationalState::insert
(
    Vec x,
    const volVectorField& D,
    const volScalarField* pPtr,
    const scalar pressureUnknownScale
) const
{
    petsc_.InsertFieldComponents<vector>
    (
        D.primitiveField(),
        x,
        0,
        makeList<label>({0, 1})
    );

    forAll(displacementCoeffs_, coeffI)
    {
        petsc_.InsertFieldComponents<vector>
        (
            displacementCoeffs_[coeffI],
            x,
            2*(coeffI + 1),
            makeList<label>({0, 1})
        );
    }

    if (pPtr)
    {
        petsc_.InsertFieldComponents<scalar>
        (
            scalarField(pPtr->primitiveField()/pressureUnknownScale),
            x,
            blockSize_ - 1
        );

        forAll(pressureCoeffs_, coeffI)
        {
            petsc_.InsertFieldComponents<scalar>
            (
                scalarField(pressureCoeffs_[coeffI]/pressureUnknownScale),
                x,
                pressureCoeffOffset() + coeffI
            );
        }
    }
}


void Foam::compactVariationalState::addDisplacementRows
(
    vectorField& momentumResidual,
    const volVectorField& D,
    Vec f
) const
{
    // Momentum rows: same equation as every other scheme, divided by F_ref
    const scalar momentumNorm = sqrt(gSum(magSqr(momentumResidual)));
    momentumResidual /= FRef_;

    // Stationarity rows of a: gradient of the displacement face-jump
    // functional with respect to each coefficient
    List<vectorField> reconstructionResidual;
    displacementReconstruction().reconstructionResidual
    (
        D,
        displacementCoeffs_,
        reconstructionResidual
    );

    scalar reconstructionNormSquared = 0.0;
    scalar scaledReconstructionNormSquared = 0.0;
    const scalar reconstructionScale = ERef_/FRef_;

    forAll(reconstructionResidual, coeffI)
    {
        reconstructionNormSquared +=
            gSum(magSqr(reconstructionResidual[coeffI]));
        reconstructionResidual[coeffI] *= reconstructionScale;
        scaledReconstructionNormSquared +=
            gSum(magSqr(reconstructionResidual[coeffI]));

        petsc_.InsertFieldComponents<vector>
        (
            reconstructionResidual[coeffI],
            f,
            2*(coeffI + 1),
            makeList<label>({0, 1})
        );
    }

    if (reportResidualNorms_)
    {
        Info<< "Compact residual blocks: "
            << "|R_mechanics|=" << momentumNorm
            << ", |R_mechanics/F_ref|=" << momentumNorm/FRef_
            << ", |R_reconstruction|="
            << sqrt(reconstructionNormSquared)
            << ", |E_ref R_reconstruction/F_ref|="
            << sqrt(scaledReconstructionNormSquared) << endl;
    }
}


void Foam::compactVariationalState::addPressureRows
(
    const scalarField& pCellAverages,
    Vec f
) const
{
    if (!compactPressure_)
    {
        return;
    }

    // Stationarity rows of b: gradient of the pressure face-jump functional
    List<scalarField> pressureReconstructionResidual;
    pressureReconstruction().reconstructionResidual
    (
        pCellAverages,
        pressureCoeffs_,
        pressureReconstructionResidual
    );

    if (pressureTractionBoundary_ > 0)
    {
        // Only reached with a compact pressure (checked in the constructor)
        addPressureTractionBoundaryTerm
        (
            pCellAverages,
            pressureReconstructionResidual
        );
    }

    forAll(pressureReconstructionResidual, coeffI)
    {
        pressureReconstructionResidual[coeffI] /= FRef_;

        petsc_.InsertFieldComponents<scalar>
        (
            pressureReconstructionResidual[coeffI],
            f,
            pressureCoeffOffset() + coeffI
        );
    }
}


void Foam::compactVariationalState::insertMomentumJacobian
(
    Mat jac,
    volVectorField& D,
    const surfaceScalarField& impKf
) const
{
    // Preconditioning matrix of the momentum rows: the usual compact
    // (face-neighbour) scalar Laplacian surrogate, scaled like the rows.
    // The couplings between the coefficients and D are left to the
    // matrix-free Jacobian-vector product
    const volScalarField& rho = solid_.rho();

    fvVectorMatrix approxMechanicsJ
    (
        fvm::laplacian(impKf, D, "compactVariationalPreconditioner")
      - rho*fvm::d2dt2(D)
    );

    if (solid_.dampingCoeff().value() > SMALL)
    {
        approxMechanicsJ -= solid_.dampingCoeff()*rho*fvm::ddt(D);
    }

    approxMechanicsJ.relax();
    approxMechanicsJ *= 1.0/FRef_;

    petsc_.InsertFvMatrixIntoPETScMatrix(approxMechanicsJ, jac, 0, 0, 2);
}


Foam::label Foam::compactVariationalState::insertPressureCoeffJacobian
(
    Mat jac,
    const scalar pressureUnknownScale
) const
{
    if (!compactPressure_)
    {
        return 0;
    }

    return insertCoefficientHessian
    (
        jac,
        pressureReconstruction(),
        pressureCoeffOffset(),
        1,
        pressureUnknownScale/FRef_,
        false
    );
}


Foam::label Foam::compactVariationalState::insertDisplacementCoeffJacobian
(
    Mat jac
) const
{
    return insertCoefficientHessian
    (
        jac,
        displacementReconstruction(),
        2,
        2,
        ERef_/FRef_,
        true
    );
}
#endif


// ************************************************************************* //
