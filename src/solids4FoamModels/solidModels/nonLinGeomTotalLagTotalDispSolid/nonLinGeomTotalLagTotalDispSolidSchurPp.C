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

Description
    RESEARCH (land-schur phase 5, opt-in): direct assembly of the exact
    pressure-pressure block C_J of the residual Jacobian of
    nonLinGeomTotalLagTotalDispSolid, used by numerics/schurJpp to build the
    user Schur preconditioning matrix Sp = C_J - gamma*W
    (S4F_SCHUR_JPP_ASSEMBLE). Nothing here is called unless that switch is
    set; the residual, the assembled Pmat and the discretisation are
    unchanged.

    The pressure row of the residual (formResidual) is
        F_p = s_eq*V*(-kappa*p + c(p) - 0.5*(J^2 - 1)/J),   p = s_u*pHat,
    with c(p) = pressureStabilisation().cellScalar(&rAUf(), true). For the
    generalisedEvenOrderLaplacian model of power m >= 1
    (generalisedEvenOrderLaplacianStabTemplates.H, computeDiffStencil):
        L_0 = p,  L_{k+1} = fvc::div(snGradOrth(L_k)*|Sf|),
        phi_f = sgn*s_eff*(1/delta_f^2)^m * snGradOrth(L_m)_f,
        c = fvc::div(rAUf*|Sf|*phi),
    so that, with the face Laplacian (L_w psi)_i = sum_f w_f delta_f
    (psi_nb - psi_i) (+ w_f*gamma_f*psi_i on non-coupled boundary faces,
    gamma_f = gradientInternalCoeffs of the field's boundary condition),
        C_J = s_eq*s_u*( -diag(V*kappa)
              + sgn*s_eff * L_{rAUf|Sf|delta^-2m} (V^-1 L_|Sf|)^(m-1)
                            V^-1 L^(p)_|Sf| ).
    Boundary closure: the innermost snGrad uses p's boundary condition
    (zeroGradient: gamma = 0); the intermediate fields L_k come from
    fvc::div (extrapolatedCalculated patches), whose snGrad is exactly 0,
    and the outer flux on a non-coupled boundary face is therefore 0.
    Coupled (processor/cyclic) faces use the neighbour cell, as snGrad does.
    See reports/phase5/IMPL.md section 1.

\*---------------------------------------------------------------------------*/

#ifdef USE_PETSC

#include "nonLinGeomTotalLagTotalDispSolid.H"
#include "fvc.H"
#include "petscErrorHandling.H"
#include <petscmat.h>
#include <vector>

// * * * * * * * * * * * * * * * Local Functions * * * * * * * * * * * * * * //

namespace
{

// Assemble the face Laplacian L_w (see the file header) as an AIJ matrix on
// the global cell numbering. bndGamma (optional): per non-coupled patch, the
// gradientInternalCoeffs of the field the innermost snGrad acts on.
PetscErrorCode s4fFaceLaplacian
(
    const Foam::fvMesh& mesh,
    const Foam::globalIndex& gCells,
    const Foam::surfaceScalarField& w,
    const Foam::PtrList<Foam::scalarField>* bndGamma,
    const Foam::PtrList<Foam::scalarField>& nbrGlobal,
    Mat* L
)
{
    using namespace Foam;

    PetscFunctionBeginUser;

    const label nCells = mesh.nCells();
    const label start = gCells.toGlobal(0);
    const labelUList& own = mesh.owner();
    const labelUList& nei = mesh.neighbour();
    const scalarField& delta = mesh.deltaCoeffs().primitiveField();
    const scalarField& wI = w.primitiveField();

    // Preallocation
    std::vector<PetscInt> dnnz(nCells, 1), onnz(nCells, 0);
    forAll(own, faceI)
    {
        dnnz[own[faceI]]++;
        dnnz[nei[faceI]]++;
    }
    forAll(mesh.boundary(), patchI)
    {
        const fvPatch& fp = mesh.boundary()[patchI];
        if (fp.coupled())
        {
            const labelUList& fc = fp.faceCells();
            const scalarField& nbr = nbrGlobal[patchI];
            forAll(fc, i)
            {
                const label gN = label(nbr[i] + 0.5);
                if (gCells.isLocal(gN)) dnnz[fc[i]]++;
                else onnz[fc[i]]++;
            }
        }
    }

    PetscCall(MatCreate(PETSC_COMM_WORLD, L));
    PetscCall(MatSetSizes(*L, nCells, nCells, PETSC_DETERMINE, PETSC_DETERMINE));
    PetscCall(MatSetType(*L, MATAIJ));
    PetscCall(MatSeqAIJSetPreallocation(*L, 0, dnnz.data()));
    PetscCall(MatMPIAIJSetPreallocation(*L, 0, dnnz.data(), 0, onnz.data()));
    PetscCall(MatSetOption(*L, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_TRUE));

    // Internal faces: snGrad = delta*(psi_N - psi_P), flux w*snGrad enters
    // the owner with + and the neighbour with -
    forAll(own, faceI)
    {
        const PetscInt P = start + own[faceI];
        const PetscInt N = start + nei[faceI];
        const PetscScalar c = wI[faceI]*delta[faceI];
        PetscCall(MatSetValue(*L, P, N, c, ADD_VALUES));
        PetscCall(MatSetValue(*L, P, P, -c, ADD_VALUES));
        PetscCall(MatSetValue(*L, N, P, c, ADD_VALUES));
        PetscCall(MatSetValue(*L, N, N, -c, ADD_VALUES));
    }

    // Boundary faces
    forAll(mesh.boundary(), patchI)
    {
        const fvPatch& fp = mesh.boundary()[patchI];
        const labelUList& fc = fp.faceCells();
        const scalarField& wP = w.boundaryField()[patchI];

        if (fp.coupled())
        {
            // coupledFvPatchField::snGrad(deltaCoeffs)
            //   = deltaCoeffs*(patchNeighbourField - patchInternalField)
            const scalarField& dP = mesh.deltaCoeffs().boundaryField()[patchI];
            const scalarField& nbr = nbrGlobal[patchI];
            forAll(fc, i)
            {
                const PetscInt P = start + fc[i];
                const PetscInt N = label(nbr[i] + 0.5);
                const PetscScalar c = wP[i]*dP[i];
                PetscCall(MatSetValue(*L, P, N, c, ADD_VALUES));
                PetscCall(MatSetValue(*L, P, P, -c, ADD_VALUES));
            }
        }
        else if (bndGamma && bndGamma->set(patchI))
        {
            const scalarField& g = (*bndGamma)[patchI];
            forAll(fc, i)
            {
                const PetscInt P = start + fc[i];
                PetscCall(MatSetValue(*L, P, P, wP[i]*g[i], ADD_VALUES));
            }
        }
        // else: zero-flux closure (extrapolatedCalculated intermediate
        // fields, or the outer flux of the stencil): no contribution
    }

    // Every row has its diagonal (needed by MatDiagonalSet later)
    for (label i = 0; i < nCells; ++i)
    {
        PetscCall(MatSetValue(*L, start + i, start + i, 0.0, ADD_VALUES));
    }

    PetscCall(MatAssemblyBegin(*L, MAT_FINAL_ASSEMBLY));
    PetscCall(MatAssemblyEnd(*L, MAT_FINAL_ASSEMBLY));

    PetscFunctionReturn(PETSC_SUCCESS);
}


PetscErrorCode s4fLocalVec(const Foam::scalarField& f, Vec* v)
{
    PetscFunctionBeginUser;
    PetscCall(VecCreateMPI(PETSC_COMM_WORLD, f.size(), PETSC_DETERMINE, v));
    PetscScalar* a;
    PetscCall(VecGetArray(*v, &a));
    forAll(f, i)
    {
        a[i] = f[i];
    }
    PetscCall(VecRestoreArray(*v, &a));
    PetscFunctionReturn(PETSC_SUCCESS);
}

} // End anonymous namespace


// * * * * * * * * * * * * * * * Member Functions  * * * * * * * * * * * * * //

Foam::label
Foam::solidModels::nonLinGeomTotalLagTotalDispSolid::
assemblePressureJacobianBlock(Mat* CJ, Vec* massDiag) const
{
    if (!solvePressure())
    {
        FatalErrorInFunction
            << "S4F_SCHUR_JPP_ASSEMBLE requires solvePressure true"
            << abort(FatalError);
    }

    const stabilisationModel& stab = pressureStabilisation();
    if (stab.type() != "generalisedEvenOrderLaplacian")
    {
        FatalErrorInFunction
            << "S4F_SCHUR_JPP_ASSEMBLE: pressure stabilisation type "
            << stab.type() << " is not supported; only "
            << "generalisedEvenOrderLaplacian (laplacianPower >= 1)"
            << abort(FatalError);
    }

    // Same dictionary entries as generalisedEvenOrderLaplacianStab reads
    const scalar scaleFactor = readScalar(stab.dict().lookup("scaleFactor"));
    const label m = readInt(stab.dict().lookup("laplacianPower"));
    if (m < 1)
    {
        FatalErrorInFunction
            << "S4F_SCHUR_JPP_ASSEMBLE: laplacianPower " << m
            << " < 1 is not supported" << abort(FatalError);
    }
    const scalar sEff = scaleFactor*stab.nyquistNormalisation(m + 1);
    const scalar sgn = (m % 2 == 0) ? 1.0 : -1.0;

    const fvMesh& mesh = this->mesh();
    const volScalarField& p = this->p();
    const globalIndex& gCells = foamPetscSnesHelper::globalCells();

    // Global cell ids of the neighbour cells across coupled patches
    PtrList<scalarField> nbrGlobal(mesh.boundary().size());
    {
        volScalarField gid
        (
            IOobject
            (
                "s4fSchurJppGlobalCellID",
                mesh.time().timeName(),
                mesh,
                IOobject::NO_READ,
                IOobject::NO_WRITE,
                false
            ),
            mesh,
            dimensionedScalar("0", dimless, 0.0)
        );
        forAll(gid, cellI)
        {
            gid[cellI] = scalar(gCells.toGlobal(cellI));
        }
        gid.correctBoundaryConditions();
        forAll(mesh.boundary(), patchI)
        {
            if (mesh.boundary()[patchI].coupled())
            {
                nbrGlobal.set
                (
                    patchI,
                    gid.boundaryField()[patchI].patchNeighbourField().ptr()
                );
            }
        }
    }

    // Innermost closure: linearisation of p's boundary snGrad
    PtrList<scalarField> pGamma(mesh.boundary().size());
    forAll(mesh.boundary(), patchI)
    {
        if (!mesh.boundary()[patchI].coupled())
        {
            pGamma.set
            (
                patchI,
                p.boundaryField()[patchI].gradientInternalCoeffs().ptr()
            );
        }
    }

    // Face weights: |Sf| for the inner Laplacians,
    // rAUf*|Sf|*(1/delta^2)^m for the outer one (as computeDiffStencil and
    // cellScalar form them)
    const surfaceScalarField& magSf = mesh.magSf();
    const surfaceScalarField wOut
    (
        "s4fSchurJppWout",
        rAUf()*magSf*pow(1.0/sqr(mesh.deltaCoeffs()), m)
    );

    scalarField rV(1.0/mesh.V().field());

    Vec vInv;
    AssertPETSc(s4fLocalVec(rV, &vInv));

    // M = V^-1 L^(p)_|Sf|
    Mat M;
    AssertPETSc(s4fFaceLaplacian(mesh, gCells, magSf, &pGamma, nbrGlobal, &M));
    AssertPETSc(MatDiagonalScale(M, vInv, nullptr));

    // M <- V^-1 L_|Sf| M, (m - 1) times
    for (label k = 1; k < m; ++k)
    {
        Mat Lk, Mn;
        AssertPETSc
        (
            s4fFaceLaplacian(mesh, gCells, magSf, nullptr, nbrGlobal, &Lk)
        );
        AssertPETSc(MatDiagonalScale(Lk, vInv, nullptr));
        AssertPETSc
        (
            MatMatMult(Lk, M, MAT_INITIAL_MATRIX, PETSC_DETERMINE, &Mn)
        );
        AssertPETSc(MatDestroy(&Lk));
        AssertPETSc(MatDestroy(&M));
        M = Mn;
    }

    // C = L_out M
    Mat Lout;
    AssertPETSc(s4fFaceLaplacian(mesh, gCells, wOut, nullptr, nbrGlobal, &Lout));
    AssertPETSc(MatMatMult(Lout, M, MAT_INITIAL_MATRIX, PETSC_DETERMINE, CJ));
    AssertPETSc(MatDestroy(&Lout));
    AssertPETSc(MatDestroy(&M));
    AssertPETSc(VecDestroy(&vInv));

    // Scales and the compressibility diagonal
    const scalar sEqSu = pressureEqnScale_*pressureUnknownScale_;
    AssertPETSc(MatScale(*CJ, sEqSu*sgn*sEff));

    scalarField mass(-sEqSu*mesh.V().field()*rKappa().primitiveField());
    Vec dm;
    AssertPETSc(s4fLocalVec(mass, &dm));
    AssertPETSc(MatDiagonalSet(*CJ, dm, ADD_VALUES));

    if (massDiag)
    {
        *massDiag = dm;
    }
    else
    {
        AssertPETSc(VecDestroy(&dm));
    }

    return 0;
}


Foam::label
Foam::solidModels::nonLinGeomTotalLagTotalDispSolid::
pressureBlockActionByResidualCode
(
    const scalarField& qHat,
    scalarField& y
) const
{
    const fvMesh& mesh = this->mesh();
    const volScalarField& p = this->p();

    // q with p's boundary-condition types and zero boundary data
    // (homogeneous: the derivative of an affine boundary condition)
    volScalarField q
    (
        IOobject
        (
            "s4fSchurJppProbe",
            mesh.time().timeName(),
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE,
            false
        ),
        mesh,
        dimensionedScalar("0", p.dimensions(), 0.0),
        p.boundaryField().types()
    );
    q.primitiveFieldRef() = pressureUnknownScale_*qHat;
    q.correctBoundaryConditions();

    // The residual code path (formResidual, pressure rows), minus the
    // D-only volumetric term
    pressureStabilisation().updateScalar(q);
    const volScalarField& c = pressureStabilisation().cellScalar(&rAUf(), true);
    y = -q.primitiveField()*rKappa().primitiveField() + c.primitiveField();
    y *= mesh.V().field();
    y *= pressureEqnScale_;

    // Restore the stabilisation cache to the current p (formResidual always
    // recomputes it before use; this keeps any other reader consistent)
    pressureStabilisation().updateScalar(p);
    pressureStabilisation().cellScalar(&rAUf(), true);

    return 0;
}


Foam::tmp<Foam::scalarField>
Foam::solidModels::nonLinGeomTotalLagTotalDispSolid::
pressureJacobianInputs() const
{
    const fvMesh& mesh = this->mesh();
    const volScalarField& p = this->p();
    const surfaceScalarField& rAUf = this->rAUf();

    DynamicList<scalar> v(4*mesh.nFaces() + 3*mesh.nCells());
    v.append(pressureEqnScale_);
    v.append(pressureUnknownScale_);
    v.append(mesh.V().field());
    v.append(rKappa().primitiveField());
    v.append(rAUf.primitiveField());
    v.append(mesh.magSf().primitiveField());
    v.append(mesh.deltaCoeffs().primitiveField());
    forAll(mesh.boundary(), patchI)
    {
        v.append(rAUf.boundaryField()[patchI]);
        v.append(mesh.magSf().boundaryField()[patchI]);
        v.append(mesh.deltaCoeffs().boundaryField()[patchI]);
        if (!mesh.boundary()[patchI].coupled())
        {
            v.append(p.boundaryField()[patchI].gradientInternalCoeffs()());
        }
    }

    return tmp<scalarField>(new scalarField(std::move(v)));
}


Foam::scalar
Foam::solidModels::nonLinGeomTotalLagTotalDispSolid::
pressureMassWeight() const
{
    const scalarField& V = mesh().V().field();
    const scalar KV = gSum(V/rKappa().primitiveField());
    const scalar Vtot = gSum(V);
    const scalar Kref = KV/Vtot;
    const scalar muRef = 0.5*twoMuRef_;
    return 3.0*Kref/(4.0*muRef);
}

#endif // USE_PETSC

// ************************************************************************* //
