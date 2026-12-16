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
#include "processMemory.H"
#include "fvm.H"
#include "fvc.H"
#include "fvMatrices.H"
#include "emptyFvPatch.H"
#include "solidTractionFvPatchVectorField.H"
#include "fixedDisplacementFvPatchVectorField.H"
#include "emptyFvPatch.H"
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


bool Foam::compactVariationalState::selectElimination(const solidModel& solid)
{
    const word mode
    (
        solid.solidModelDict().lookupOrDefault<word>
        (
            "compactCoefficientSolve", "coupled"
        )
    );

    if (mode != "coupled" && mode != "eliminated")
    {
        FatalErrorInFunction
            << "Unknown compactCoefficientSolve " << mode
            << ". Valid options are coupled and eliminated"
            << abort(FatalError);
    }

    return mode == "eliminated";
}


Foam::label Foam::compactVariationalState::calcBlockSize() const
{
    if (eliminate_)
    {
        // Only the cell averages remain in the outer system: [D | p]
        return solvePressure_ ? nComponents_ + 1 : nComponents_;
    }

    // [D | a1 ... aK | b1 ... bKp | p], nComponents_ scalars per D and a_k
    label size = nComponents_*(displacementCoeffs_.size() + 1);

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

    if (eliminate_)
    {
        Info<< "Compact variational coefficients eliminated from the outer "
            << "system (compactCoefficientSolve eliminated): the outer cell "
            << "block is [D" << (solvePressure_ ? " p" : "")
            << "] and the coefficients are solved at every residual "
            << "evaluation" << endl;
    }

    Info<< "Compact variational algebraic cell block:" << nl
        << "    [D a1 ... a" << reconstruction.nCoefficients() << "], "
        << nComponents_ << " displacement components" << nl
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


void Foam::compactVariationalState::readOrRegisterCoefficientFields()
{
    const fvMesh& mesh = solid_.mesh();
    bool anyRead = false;

    // One field per coefficient: DCoeff1..K (vectors, the displacement
    // coefficients a) and pCoeff1..Kp (scalars, the pressure coefficients b)
    auto present = [&mesh](const word& name, const bool vectorField)
    {
        IOobject io
        (
            name,
            mesh.time().timeName(),
            mesh,
            IOobject::MUST_READ,
            IOobject::NO_WRITE,
            false
        );
#ifdef OPENFOAM_NOT_EXTEND
        return
            vectorField
          ? io.typeHeaderOk<volVectorField>(true)
          : io.typeHeaderOk<volScalarField>(true);
#else
        return io.headerOk();
#endif
    };

    auto ioObject = [&mesh](const word& name, const IOobject::readOption r)
    {
        return IOobject
        (
            name,
            mesh.time().timeName(),
            mesh,
            r,
            IOobject::NO_WRITE
        );
    };

    forAll(displacementCoeffs_, coeffI)
    {
        const word name("DCoeff" + Foam::name(coeffI + 1));
        if (present(name, true))
        {
            const volVectorField field(ioObject(name, IOobject::MUST_READ), mesh);
            displacementCoeffs_[coeffI] = field.primitiveField();
            anyRead = true;
        }
    }

    forAll(pressureCoeffs_, coeffI)
    {
        const word name("pCoeff" + Foam::name(coeffI + 1));
        if (present(name, false))
        {
            const volScalarField field(ioObject(name, IOobject::MUST_READ), mesh);
            pressureCoeffs_[coeffI] = field.primitiveField();
            anyRead = true;
        }
    }

    if (anyRead)
    {
        Info<< "Compact variational coefficients read from time "
            << mesh.time().timeName()
            << (eliminate_ ? " (not used: they are eliminated)" : "")
            << endl;
    }

    if (!writeCoefficients_)
    {
        return;
    }

    // Registered output copies, written with the other fields
    displacementCoeffFields_.setSize(displacementCoeffs_.size());
    forAll(displacementCoeffs_, coeffI)
    {
        displacementCoeffFields_.set
        (
            coeffI,
            new volVectorField
            (
                IOobject
                (
                    "DCoeff" + Foam::name(coeffI + 1),
                    mesh.time().timeName(),
                    mesh,
                    IOobject::NO_READ,
                    IOobject::AUTO_WRITE
                ),
                mesh,
                dimensionedVector("zero", dimLength, vector::zero),
                "calculated"
            )
        );
    }

    pressureCoeffFields_.setSize(pressureCoeffs_.size());
    forAll(pressureCoeffs_, coeffI)
    {
        pressureCoeffFields_.set
        (
            coeffI,
            new volScalarField
            (
                IOobject
                (
                    "pCoeff" + Foam::name(coeffI + 1),
                    mesh.time().timeName(),
                    mesh,
                    IOobject::NO_READ,
                    IOobject::AUTO_WRITE
                ),
                mesh,
                dimensionedScalar("zero", dimPressure, 0.0),
                "calculated"
            )
        );
    }

    updateCoefficientFields();
}


void Foam::compactVariationalState::updateCoefficientFields()
{
    forAll(displacementCoeffFields_, coeffI)
    {
        displacementCoeffFields_[coeffI].primitiveFieldRef() =
            displacementCoeffs_[coeffI];
    }

    forAll(pressureCoeffFields_, coeffI)
    {
        pressureCoeffFields_[coeffI].primitiveFieldRef() =
            pressureCoeffs_[coeffI];
    }
}


Foam::dictionary Foam::compactVariationalState::coefficientSolverControls()
const
{
    // compactCoefficientSolver of the solid model, plus the name of the
    // PETSc options file of the outer solve (method petsc reads its options
    // from the same place as the outer solve)
    dictionary controls
    (
        solid_.solidModelDict().subOrEmptyDict("compactCoefficientSolver")
    );
    if (!controls.found("optionsFile"))
    {
        controls.add
        (
            "optionsFile",
            solid_.solidModelDict().lookupOrDefault<fileName>
            (
                "optionsFile", "petscOptions"
            )
        );
    }
    return controls;
}


Foam::autoPtr<Foam::compactCoefficientSolver>
Foam::compactVariationalState::newDisplacementCoefficientSolver
(
    const word& name,
    const dictionary& controls
) const
{
    const fvMesh& mesh = solid_.mesh();
    const volVectorField& D = solid_.D();
    const label nCells = mesh.nCells();

    // A deterministic, non-polynomial test vector for the matrix check
    auto testValue = [](const label i, const scalar phase)
    {
        return Foam::sin(1.618*scalar(i) + phase);
    };

    // Internal faces plus the prescribed-displacement patches, exactly the
    // terms of reconstructionResidual(D, ...)
    boolList prescribed(mesh.boundary().size(), false);
    forAll(prescribed, patchI)
    {
        prescribed[patchI] =
            isA<fixedDisplacementFvPatchVectorField>
            (
                D.boundaryField()[patchI]
            );
    }

    autoPtr<compactCoefficientSolver> solverPtr
    (
        new compactCoefficientSolver
        (
            displacementReconstruction(),
            prescribed,
            name,
            controls
        )
    );
    processMemory::report
    (
        (std::string(name) + " coefficient matrix assembled").c_str()
    );
    solverPtr->factorise();
    processMemory::report
    (
        (
            std::string(name)
          + (
                solverPtr->iterative()
              ? " coefficient preconditioner set up"
              : " coefficient matrix factorised"
            )
        ).c_str()
    );

    // Check: A c == R(c) - R(0) with the residual implementation
    const label nCoeff = displacementCoeffs_.size();
    List<vectorField> c(nCoeff, vectorField(nCells, vector::zero));
    List<vectorField> zero(nCoeff, vectorField(nCells, vector::zero));
    forAll(c, coeffI)
    {
        forAll(c[coeffI], cellI)
        {
            const label i = cellI*nCoeff + coeffI;
            c[coeffI][cellI] = vector
            (
                testValue(i, 0.3),
                testValue(i, 1.1),
                nComponents_ == 3 ? testValue(i, 2.3) : 0
            );
        }
    }

    List<vectorField> Rc, R0;
    displacementReconstruction().reconstructionResidual(D, c, Rc);
    displacementReconstruction().reconstructionResidual(D, zero, R0);

    scalar worst = 0;
    forAll(components_, i)
    {
        const direction cmpt = components_[i];
        List<scalarField> cc(nCoeff), Rcc(nCoeff), R0c(nCoeff);
        forAll(cc, coeffI)
        {
            cc[coeffI] = c[coeffI].component(cmpt);
            Rcc[coeffI] = Rc[coeffI].component(cmpt);
            R0c[coeffI] = R0[coeffI].component(cmpt);
        }
        worst = max(worst, solverPtr->checkAgainst(cc, Rcc, R0c));
    }

    Info<< "    " << name << " matrix check: |A c - (R(c) - R(0))|"
        << "/|R(c) - R(0)| = " << worst << endl;

    if (worst > 1e-10)
    {
        FatalErrorInFunction
            << "The assembled displacement coefficient matrix does not "
            << "match the reconstruction residual (relative difference "
            << worst << ")" << abort(FatalError);
    }

    return solverPtr;
}


void Foam::compactVariationalState::buildCoefficientSolvers()
{
    const fvMesh& mesh = solid_.mesh();
    const volVectorField& D = solid_.D();
    const label nCells = mesh.nCells();

    Info<< "Compact coefficient elimination:" << endl;

    // A deterministic, non-polynomial test vector for the matrix checks
    auto testValue = [](const label i, const scalar phase)
    {
        return Foam::sin(1.618*scalar(i) + phase);
    };

    // Displacement: internal faces plus the prescribed-displacement patches,
    // exactly the terms of reconstructionResidual(D, ...)
    displacementSolverPtr_ =
        newDisplacementCoefficientSolver
        (
            "displacement",
            coefficientSolverControls()
        );

    if (!compactPressure_)
    {
        return;
    }

    // Pressure: internal faces only, plus the traction-boundary term, whose
    // Hessian in b is beta w_q d_f phi phi^T at the mechanics quadrature
    // points of traction patches (see addPressureTractionBoundaryTerm)
    pressureSolverPtr_.reset
    (
        new compactCoefficientSolver
        (
            pressureReconstruction(),
            boolList(mesh.boundary().size(), false),
            "pressure",
            coefficientSolverControls()
        )
    );

    if (pressureTractionBoundary_ > 0)
    {
        const compactVariationalReconstruction& pRec =
            pressureReconstruction();
        const CompactListList<point>& points =
            displacementReconstruction().quadrature().faceQuadPoints();
        const CompactListList<scalar>& weights =
            displacementReconstruction().quadrature().faceQuadWeights();
        const vectorField& centres = mesh.C();
        const vectorField& faceCentres = mesh.faceCentres();
        const vectorField& faceAreas = mesh.faceAreas();
        label nFaces = 0;

        forAll(D.boundaryField(), patchI)
        {
            if
            (
                !isA<solidTractionFvPatchVectorField>
                (
                    D.boundaryField()[patchI]
                )
            )
            {
                continue;
            }

            const labelUList& faceCells = mesh.boundary()[patchI].faceCells();
            const label start = mesh.boundaryMesh()[patchI].start();

            forAll(faceCells, patchFaceI)
            {
                const label faceI = start + patchFaceI;
                const label cellP = faceCells[patchFaceI];
                const vector n = faceAreas[faceI]/mag(faceAreas[faceI]);
                const scalar df =
                    2.0*mag((faceCentres[faceI] - centres[cellP]) & n);

                forAll(points[faceI], qI)
                {
                    pressureSolverPtr_->addCellOuterProduct
                    (
                        cellP,
                        pRec.basisValues(cellP, points[faceI][qI]),
                        pressureTractionBoundary_*weights[faceI][qI]*df
                    );
                }
                ++nFaces;
            }
        }

        Info<< "    pressure traction-boundary term on " << nFaces
            << " faces (beta = " << pressureTractionBoundary_
            << "): b depends on a, so a is solved first" << endl;
    }

    pressureSolverPtr_->factorise();

    // Check with the full pressure rows, traction-boundary term included.
    // The term reads the member coefficients, so swap the test values in
    {
        const label nCoeff = pressureCoeffs_.size();
        const scalarField pZero(nCells, 0.0);
        List<scalarField> c(nCoeff, scalarField(nCells, 0.0));
        forAll(c, coeffI)
        {
            forAll(c[coeffI], cellI)
            {
                c[coeffI][cellI] = testValue(cellI*nCoeff + coeffI, 0.7);
            }
        }

        const List<scalarField> savedB(pressureCoeffs_);
        const List<vectorField> savedA(displacementCoeffs_);
        forAll(displacementCoeffs_, coeffI)
        {
            displacementCoeffs_[coeffI] = vector::zero;
        }

        List<scalarField> Rc, R0;
        pressureCoeffs_ = c;
        pressureReconstruction().reconstructionResidual(pZero, pressureCoeffs_, Rc);
        if (pressureTractionBoundary_ > 0)
        {
            addPressureTractionBoundaryTerm(pZero, Rc);
        }

        forAll(pressureCoeffs_, coeffI)
        {
            pressureCoeffs_[coeffI] = 0.0;
        }
        pressureReconstruction().reconstructionResidual(pZero, pressureCoeffs_, R0);
        if (pressureTractionBoundary_ > 0)
        {
            addPressureTractionBoundaryTerm(pZero, R0);
        }

        pressureCoeffs_ = savedB;
        displacementCoeffs_ = savedA;

        const scalar err = pressureSolverPtr_->checkAgainst(c, Rc, R0);

        Info<< "    pressure matrix check: |A c - (R(c) - R(0))|"
            << "/|R(c) - R(0)| = " << err << endl;

        if (err > 1e-10)
        {
            FatalErrorInFunction
                << "The assembled pressure coefficient matrix does not "
                << "match the reconstruction residual (relative difference "
                << err << ")" << abort(FatalError);
        }
    }
}


#ifdef USE_PETSC
void Foam::compactVariationalState::solveCoefficients
(
    const Vec x,
    const scalar pressureUnknownScale
)
{
    const volVectorField& D = solid_.D();
    const label nCells = solid_.mesh().nCells();

    // The caller has copied the cell averages of x into D; make sure, since
    // the coefficients must belong to exactly this state
    {
        vectorField Dx(D.primitiveField());
        petsc_.ExtractFieldComponents<vector>(x, Dx, 0, components_);
        if (Dx != D.primitiveField())
        {
            FatalErrorInFunction
                << "D does not hold the cell averages of the solution "
                << "vector: extract D before the coefficients"
                << abort(FatalError);
        }
    }

    // Displacement: R_a(a) = A_a a + R_a(0), so a = -A_a^-1 R_a(0). R_a(0)
    // holds the cell averages and the prescribed boundary values
    forAll(displacementCoeffs_, coeffI)
    {
        displacementCoeffs_[coeffI] = vector::zero;
    }

    // R_a(0) from the face weights of the value jumps (with zero
    // coefficients the normal-derivative jump terms vanish); checked once
    // against the general residual implementation
    List<vectorField> Ra0;
    displacementReconstruction().reconstructionResidualAtZero(D, Ra0);

    // (the first call with a non-zero R(0); at D = 0 both are zero)
    static bool checked = false;
    if (!checked)
    {
        List<vectorField> RaRef;
        displacementReconstruction().reconstructionResidual
        (
            D,
            displacementCoeffs_,
            RaRef
        );
        scalar diff = 0, ref = 0;
        forAll(Ra0, coeffI)
        {
            diff += gSum(magSqr(Ra0[coeffI] - RaRef[coeffI]));
            ref += gSum(magSqr(RaRef[coeffI]));
        }
        checked = ref > 0;
        const scalar relative = ref > 0 ? sqrt(diff/ref) : sqrt(diff);
        Info<< "Compact coefficient elimination: R(0) from the face weights "
            << "vs the general residual, relative difference " << relative
            << endl;
        if (relative > 1e-10)
        {
            FatalErrorInFunction
                << "R(0) from the face weights differs from the general "
                << "residual by " << relative << abort(FatalError);
        }
    }

#ifdef USE_PETSC
    if (displacementSolverPtr_->relaxPerturbed())
    {
        SNES snes = const_cast<foamPetscSnesHelper&>(petsc_).snes();
        if (snes)
        {
            KSP ksp = nullptr;
            SNESGetKSP(snes, &ksp);
            compactCoefficientSolver::installOuterKrylovHooks(ksp);
        }
    }
#endif
    displacementSolverPtr_->solve(Ra0, displacementCoeffs_, components_);

    if (!compactPressure_)
    {
        return;
    }

    // Pressure cell averages, p = scale*pHat as in mixedPressureEquation
    scalarField p(nCells, 0.0);
    petsc_.ExtractFieldComponents<scalar>(x, p, blockSize_ - 1);
    if (pressureUnknownScale != 1.0)
    {
        p *= pressureUnknownScale;
    }

    // Pressure: R_b(b) = A_b b + R_b(0), with R_b(0) evaluated at the a
    // just solved for (traction-boundary term)
    forAll(pressureCoeffs_, coeffI)
    {
        pressureCoeffs_[coeffI] = 0.0;
    }

    List<scalarField> Rb0;
    pressureReconstruction().reconstructionResidual(p, pressureCoeffs_, Rb0);
    if (pressureTractionBoundary_ > 0)
    {
        addPressureTractionBoundaryTerm(p, Rb0);
    }

    pressureSolverPtr_->solve(Rb0, pressureCoeffs_);
}
#endif


void Foam::compactVariationalState::report() const
{
    if (!eliminate_)
    {
        return;
    }

    scalar setup = 0;
    scalar solves = 0;
    label n = 0;
    scalar worst = 0;
    bool iterative = false;
    word method = "direct";
    label iterations = 0;
    label maxIterations = 0;
    label notConverged = 0;
    double storage = 0;

    for
    (
        const compactCoefficientSolver* s :
        {displacementSolverPtr_.get(), pressureSolverPtr_.get()}
    )
    {
        if (s)
        {
            setup += s->setupSeconds();
            solves += s->solveSeconds();
            n += s->nSolves();
            worst = max(worst, s->maxRelativeResidual());
            iterative = iterative || s->iterative();
            method = s->method();
            iterations += s->nIterations();
            maxIterations = max(maxIterations, s->maxIterations());
            notConverged += s->nNotConverged();
            storage += s->storageBytes();
        }
    }

    Info<< "Compact coefficient elimination: setup (assembly + "
        << "factorisation) wall time = " << setup << " s, "
        << n << " component solves, solve wall time = " << solves
        << " s, max relative solve residual = " << worst << endl;

    Info<< "Compact coefficient elimination: "
        << method << " solve, matrix and "
        << (iterative ? "preconditioner" : "factor") << " storage "
        << storage/1048576.0 << " MB";
    if (iterative)
    {
        Info<< ", conjugate-gradient iterations: total " << iterations
            << ", mean " << (n > 0 ? scalar(iterations)/n : 0)
            << ", max " << maxIterations << " per component solve, "
            << notConverged << " solves above the tolerance";
    }
    Info<< endl;

    for
    (
        const compactCoefficientSolver* s :
        {displacementSolverPtr_.get(), pressureSolverPtr_.get()}
    )
    {
        if (s && s->fused())
        {
            Info<< "Compact coefficient elimination: fused solve time in "
                << "products with A " << s->fusedSpmmSeconds()
                << " s, ILU solves " << s->fusedPcSeconds()
                << " s, vector updates " << s->fusedVectorSeconds()
                << " s" << endl;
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
    nComponents_(solid.twoD() ? 2 : 3),
    components_
    (
        solid.twoD() ? makeList<label>({0, 1}) : makeList<label>({0, 1, 2})
    ),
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
    eliminate_(selectElimination(solid)),
    momentumStabilisation_
    (
        solid.solidModelDict().lookupOrDefault<Switch>
        (
            "compactMomentumStabilisation", false
        )
    ),
    sparsePreconditioningMatrix_
    (
        solid.solidModelDict().lookupOrDefault<Switch>
        (
            "compactSparsePreconditioningMatrix", false
        )
    ),
    displacementSolverPtr_(),
    pressureSolverPtr_(),
    preconditionerCoeffSolverPtr_(),
    writeCoefficients_
    (
        solid.solidModelDict().lookupOrDefault<Switch>
        (
            "writeCompactCoefficients", false
        )
    ),
    displacementCoeffFields_(),
    pressureCoeffFields_(),
    blockSize_(calcBlockSize())
#ifdef USE_PETSC
   ,preconditionerPtr_()
#endif
{
    processMemory::report("compact state: construction starts");

    // Degree 1 needs the momentum stabilisation: the face gradient of linear
    // cell polynomials (mean of the two cell gradients) is zero for the
    // odd-even displacement mode, whose minimising coefficients alternate
    // in sign, so the momentum rows alone do not control that mode
    if
    (
        displacementReconstruction().polynomialOrder() == 1
     && !momentumStabilisation_
    )
    {
        FatalErrorInFunction
            << compactVariationalReconstruction::typeName
            << " with polynomialOrder 1 requires "
            << "compactMomentumStabilisation yes (and a positive "
            << "stabilisation.momentum scaleFactor, e.g. alpha 0.1): linear "
            << "cell polynomials leave the odd-even displacement mode without "
            << "a face traction" << abort(FatalError);
    }

    if (momentumStabilisation_)
    {
        Info<< "Compact variational: the momentum stabilisation of the "
            << "solid model is applied (compactMomentumStabilisation)"
            << endl;
    }

    // Limits of the current implementation
    if (solid_.highOrderJacobian())
    {
        FatalErrorInFunction
            << "highOrderJacobian must be false for the "
            << compactVariationalReconstruction::typeName
            << " block-diagonal preconditioner" << abort(FatalError);
    }

    // Compact 2 recomputes the coefficients from the cell averages at every
    // residual, so the displacement predictor (which only sets D) applies;
    // Compact 1 would also need predicted coefficients
    if
    (
        !eliminate_
     && solid_.solidModelDict().lookupOrDefault<Switch>("predictor", false)
    )
    {
        FatalErrorInFunction
            << "predictor must be false for the coupled (Compact 1) "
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

    // Coefficient fields present at the start time (written by an earlier
    // run with writeCompactCoefficients) become the initial coefficients
    readOrRegisterCoefficientFields();

    // Let generic users of the reconstruction interface (function objects,
    // e.g. the MMS error) evaluate the displacement polynomial
    displacementReconstruction().attachState(displacementCoeffs_);

    writeInfo();

    if (eliminate_)
    {
        // The coefficient matrices couple neighbouring cells across every
        // internal face; processor faces are not assembled
        if (Pstream::parRun())
        {
            FatalErrorInFunction
                << "compactCoefficientSolve eliminated is serial only"
                << abort(FatalError);
        }

        buildCoefficientSolvers();
    }

    if (compactPressure_ && pressureTractionBoundary_ > 0)
    {
        Info<< "Pressure-reconstruction traction-boundary term: beta = "
            << pressureTractionBoundary_ << endl;
    }

#ifdef USE_PETSC
    if (eliminate_ && solid_.solidModelDict().found("compactPreconditioner"))
    {
        FatalErrorInFunction
            << "compactPreconditioner acts on the coefficient unknowns and "
            << "cannot be used with compactCoefficientSolve eliminated"
            << abort(FatalError);
    }

    if (solid_.solidModelDict().found("compactPreconditioner"))
    {
        // Layout [D | a | (b) | (p)]: D (the first nComponents_ fields) and
        // the pressure (last field) are physical; everything in between is a
        // coefficient
        labelList physical(components_);
        if (solvePressure_)
        {
            physical.append(blockSize_ - 1);
        }
        labelList coefficients;
        const label last = solvePressure_ ? blockSize_ - 1 : blockSize_;
        for (label fieldI = nComponents_; fieldI < last; ++fieldI)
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

        // Optional: the coefficient block H of the preconditioner from the
        // scalar Hessian A (one nCoeff x nCoeff block per cell and face, as
        // in Compact 2) instead of the assembled preconditioning matrix. H
        // is (E_ref/F_ref)*(A (x) I_nComponents) exactly (see
        // insertCoefficientHessian); the coefficient rows of the
        // preconditioning matrix are then left empty, which removes its
        // largest block and the copy extracted from it
        const word coefficientBlock
        (
            solid_.solidModelDict().subDict("compactPreconditioner")
               .lookupOrDefault<word>("coefficientBlock", "assembled")
        );

        if (coefficientBlock == "scalar")
        {
            if (solvePressure_ || compactPressure_ || Pstream::parRun())
            {
                FatalErrorInFunction
                    << "compactPreconditioner { coefficientBlock scalar; } "
                    << "is implemented for the serial displacement-only "
                    << "coupled formulation" << abort(FatalError);
            }

            dictionary controls(coefficientSolverControls());
            controls.set("method", word("petsc"));
            preconditionerCoeffSolverPtr_ =
                newDisplacementCoefficientSolver
                (
                    "displacementPreconditioner",
                    controls
                );

            preconditionerPtr_->setScalarCoefficientMatrix
            (
                preconditionerCoeffSolverPtr_->petscMatrix(),
                nComponents_,
                ERef_/FRef_,
                &preconditionerCoeffSolverPtr_()
            );

            Info<< "compactPreconditioner: coefficient block from the "
                << "scalar Hessian (coefficientBlock scalar)" << endl;
        }
        else if (coefficientBlock != "assembled")
        {
            FatalErrorInFunction
                << "compactPreconditioner coefficientBlock "
                << coefficientBlock << ": use assembled or scalar"
                << abort(FatalError);
        }
    }
#endif

    processMemory::report("compact state: constructed");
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
    if (eliminate_)
    {
        // Compact 2: the coefficients are not in x; solve for them at the
        // cell averages of x
        solveCoefficients(x, pressureUnknownScale);
        updateCoefficientFields();
        return;
    }

    // a_k occupies the nComponents_ block fields from
    // displacementCoeffOffset(k)
    forAll(displacementCoeffs_, coeffI)
    {
        petsc_.ExtractFieldComponents<vector>
        (
            x,
            displacementCoeffs_[coeffI],
            displacementCoeffOffset(coeffI),
            components_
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

    updateCoefficientFields();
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
        components_
    );

    if (eliminate_)
    {
        // Compact 2: only the cell averages are unknowns
        if (pPtr)
        {
            petsc_.InsertFieldComponents<scalar>
            (
                scalarField(pPtr->primitiveField()/pressureUnknownScale),
                x,
                blockSize_ - 1
            );
        }
        return;
    }

    forAll(displacementCoeffs_, coeffI)
    {
        petsc_.InsertFieldComponents<vector>
        (
            displacementCoeffs_[coeffI],
            x,
            displacementCoeffOffset(coeffI),
            components_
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

    if (eliminate_)
    {
        // Compact 2: the stationarity rows are satisfied by construction
        // and are not part of the outer system. Optionally show it with
        // the residual implementation
        if (reportResidualNorms_)
        {
            List<vectorField> Ra;
            displacementReconstruction().reconstructionResidual
            (
                D,
                displacementCoeffs_,
                Ra
            );
            scalar normSquared = 0;
            forAll(Ra, coeffI)
            {
                normSquared += gSum(magSqr(Ra[coeffI]));
            }

            Info<< "Compact residual blocks: "
                << "|R_mechanics|=" << momentumNorm
                << ", |R_mechanics/F_ref|=" << momentumNorm/FRef_
                << ", |R_reconstruction| (eliminated)="
                << sqrt(normSquared) << endl;
        }
        return;
    }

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
            displacementCoeffOffset(coeffI),
            components_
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

    if (eliminate_)
    {
        // Compact 2: b solves these rows already; nothing is added
        if (reportResidualNorms_)
        {
            List<scalarField> Rb;
            pressureReconstruction().reconstructionResidual
            (
                pCellAverages,
                pressureCoeffs_,
                Rb
            );
            if (pressureTractionBoundary_ > 0)
            {
                addPressureTractionBoundaryTerm(pCellAverages, Rb);
            }
            scalar normSquared = 0;
            forAll(Rb, coeffI)
            {
                normSquared += gSum(sqr(Rb[coeffI]));
            }
            Info<< "Compact pressure reconstruction residual "
                << "(eliminated) = " << sqrt(normSquared) << endl;
        }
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

    petsc_.InsertFvMatrixIntoPETScMatrix
    (
        approxMechanicsJ, jac, 0, 0, nComponents_
    );
}


Foam::label Foam::compactVariationalState::insertPressureCoeffJacobian
(
    Mat jac,
    const scalar pressureUnknownScale
) const
{
    if (!compactPressure_ || eliminate_)
    {
        // No pressure coefficient unknowns in the outer system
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
    if (eliminate_ || scalarCoefficientBlock())
    {
        // No coefficient unknowns in the outer system, or the coefficient
        // block of the preconditioner is the scalar Hessian
        // (compactPreconditioner { coefficientBlock scalar; })
        return 0;
    }

    return insertCoefficientHessian
    (
        jac,
        displacementReconstruction(),
        displacementCoeffOffset(0),
        nComponents_,
        ERef_/FRef_,
        true
    );
}
#endif


// ************************************************************************* //
