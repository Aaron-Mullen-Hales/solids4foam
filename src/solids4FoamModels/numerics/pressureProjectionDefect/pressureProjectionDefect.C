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

#include "pressureProjectionDefect.H"
#include "fvMeshQuadrature.H"
#include "emptyPolyPatch.H"
#include <Eigen/Dense>

// * * * * * * * * * * * * Private Member Functions  * * * * * * * * * * * * //

Foam::label Foam::pressureProjectionDefect::nMonomials() const
{
    // Degree <= order_ in nDims() variables
    if (nDims() == 3)
    {
        return (order_ + 1)*(order_ + 2)*(order_ + 3)/6;
    }
    return (order_ + 1)*(order_ + 2)/2;
}


Foam::label Foam::pressureProjectionDefect::nDims() const
{
    return mesh_.nSolutionD();
}


Foam::direction Foam::pressureProjectionDefect::emptyDirection() const
{
    const Vector<label>& sol = mesh_.solutionD();
    for (direction cmpt = 0; cmpt < vector::nComponents; ++cmpt)
    {
        if (sol[cmpt] == -1)
        {
            return cmpt;
        }
    }

    FatalErrorInFunction
        << "No empty direction: the mesh is not 2-D"
        << abort(FatalError);

    return 0;
}


void Foam::pressureProjectionDefect::calcOperator()
{
    // Solution directions (2 or 3) and monomial exponents, ordered by
    // degree and, within a degree, lexicographically decreasing (in 2-D:
    // (deg,0), (deg-1,1), ..., (0,deg), as before)
    const bool threeD = (nDims() == 3);
    if (!threeD && nDims() != 2)
    {
        FatalErrorInFunction
            << "pressureProjectionDefect needs a 2-D or 3-D mesh"
            << abort(FatalError);
    }
    const direction emptyCmpt = threeD ? direction(0) : emptyDirection();
    FixedList<direction, 3> dirs(direction(0));
    {
        label i = 0;
        for (direction cmpt = 0; cmpt < vector::nComponents; ++cmpt)
        {
            if (threeD || cmpt != emptyCmpt)
            {
                dirs[i++] = cmpt;
            }
        }
    }
    const label nD = threeD ? 3 : 2;

    const label nM = nMonomials();
    List<FixedList<label, 3>> mons(nM);
    {
        label i = 0;
        for (label deg = 0; deg <= order_; ++deg)
        {
            for (label a = deg; a >= 0; --a)
            {
                if (threeD)
                {
                    for (label b = deg - a; b >= 0; --b)
                    {
                        FixedList<label, 3> m;
                        m[0] = a; m[1] = b; m[2] = deg - a - b;
                        mons[i++] = m;
                    }
                }
                else
                {
                    FixedList<label, 3> m;
                    m[0] = a; m[1] = deg - a; m[2] = 0;
                    mons[i++] = m;
                }
            }
        }
    }
    auto monomial = [&](const vector& d, const label i)
    {
        scalar v = 1;
        for (label k = 0; k < nD; ++k)
        {
            v *= pow(d[dirs[k]], mons[i][k]);
        }
        return v;
    };

    const vectorField& C = mesh_.C().primitiveField();
    const scalarField& V = mesh_.V().field();
    const scalar depth = threeD ? 1.0 : mesh_.bounds().span()[emptyCmpt];
    const labelListList& cellCells = mesh_.cellCells();

    // Boundary cells: a face on a non-empty patch
    boolList boundaryCell(mesh_.nCells(), false);
    forAll(mesh_.boundaryMesh(), patchI)
    {
        const polyPatch& pp = mesh_.boundaryMesh()[patchI];
        if (!isA<emptyPolyPatch>(pp))
        {
            forAll(pp.faceCells(), i)
            {
                boundaryCell[pp.faceCells()[i]] = true;
            }
        }
    }

    // Cell quadrature for the "average" kind
    autoPtr<fvMeshQuadrature> quadPtr;
    if (kind_ == "average")
    {
        quadPtr.reset(new fvMeshQuadrature(mesh_, order_ + 1, order_ + 1));
    }

    // Row of monomial values for cell j about centre x0 with scale h
    auto vanderRow = [&](const label cellJ, const vector& x0, const scalar h)
    {
        scalarList row(nM, 0.0);
        if (kind_ == "point")
        {
            const vector d = (C[cellJ] - x0)/h;
            forAll(mons, i)
            {
                row[i] = monomial(d, i);
            }
        }
        else
        {
            const CompactListList<point>& qp = quadPtr().cellQuadPoints();
            const CompactListList<scalar>& qw = quadPtr().cellQuadWeights();
            const UList<point> pts = qp[cellJ];
            const UList<scalar> wts = qw[cellJ];
            scalar wSum = 0;
            forAll(pts, q)
            {
                const vector d = (pts[q] - x0)/h;
                forAll(mons, i)
                {
                    row[i] += wts[q]*monomial(d, i);
                }
                wSum += wts[q];
            }
            forAll(row, i)
            {
                row[i] /= wSum;
            }
        }
        return row;
    };

    // Defect rows
    DynamicList<label> rowCells(mesh_.nCells());
    forAll(boundaryCell, cellI)
    {
        if (rows_ == "all" || boundaryCell[cellI])
        {
            rowCells.append(cellI);
        }
    }
    rowCells_.transfer(rowCells);
    stencil_.setSize(rowCells_.size());
    weights_.setSize(rowCells_.size());
    maxCondition_ = 0;

    labelList mark(mesh_.nCells(), -1);
    forAll(rowCells_, rowI)
    {
        const label cellP = rowCells_[rowI];
        const scalar h =
            threeD ? Foam::cbrt(mag(V[cellP])) : Foam::sqrt(mag(V[cellP]/depth));
        const vector& x0 = C[cellP];

        DynamicList<label> seen;
        seen.append(cellP);
        mark[cellP] = rowI;
        DynamicList<label> front(1, cellP);
        labelList S;
        Eigen::MatrixXd Vm;
        Eigen::JacobiSVD<Eigen::MatrixXd> svd;
        bool ok = false;
        for (label radius = 1; radius <= 12; ++radius)
        {
            DynamicList<label> next;
            forAll(front, i)
            {
                const labelList& nbrs = cellCells[front[i]];
                forAll(nbrs, j)
                {
                    const label c = nbrs[j];
                    if (mark[c] != rowI)
                    {
                        mark[c] = rowI;
                        seen.append(c);
                        next.append(c);
                    }
                }
            }
            front.transfer(next);

            DynamicList<label> patch;
            forAll(seen, i)
            {
                const label c = seen[i];
                if
                (
                    c != cellP
                 && !(patchCells_ == "interior" && boundaryCell[c])
                )
                {
                    patch.append(c);
                }
            }
            if (patch.size() < ratio_*nM && radius < 12)
            {
                continue;
            }

            Vm.resize(patch.size(), nM);
            forAll(patch, i)
            {
                const scalarList row(vanderRow(patch[i], x0, h));
                for (label k = 0; k < nM; ++k)
                {
                    Vm(i, k) = row[k];
                }
            }
            svd.compute(Vm, Eigen::ComputeThinU | Eigen::ComputeThinV);
            const Eigen::VectorXd& s = svd.singularValues();
            if (s.size() == nM && s(nM - 1) > 1e-8*s(0))
            {
                S.transfer(patch);
                maxCondition_ = max(maxCondition_, s(0)/s(nM - 1));
                ok = true;
                break;
            }
        }

        if (!ok)
        {
            FatalErrorInFunction
                << "No unisolvent degree-" << order_ << " patch found for "
                << "cell " << cellP << abort(FatalError);
        }

        // Prediction weights w = U S^-1 V^T ell_P
        const scalarList ellList(vanderRow(cellP, x0, h));
        Eigen::VectorXd ell(nM);
        for (label k = 0; k < nM; ++k)
        {
            ell(k) = ellList[k];
        }
        const Eigen::VectorXd y =
            svd.singularValues().cwiseInverse().asDiagonal()
           *(svd.matrixV().transpose()*ell);
        const Eigen::VectorXd w = svd.matrixU()*y;

        stencil_[rowI] = S;
        weights_[rowI].setSize(S.size());
        forAll(S, j)
        {
            weights_[rowI][j] = w(j);
        }
    }
}


// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * //

Foam::pressureProjectionDefect::pressureProjectionDefect
(
    const fvMesh& mesh,
    const label order,
    const word& kind,
    const scalar ratio,
    const word& rows,
    const word& patchCells
)
:
    mesh_(mesh),
    order_(order),
    kind_(kind),
    ratio_(ratio),
    rows_(rows),
    patchCells_(patchCells),
    rowCells_(),
    stencil_(),
    weights_(),
    maxCondition_(0)
{
    if (kind_ != "point" && kind_ != "average")
    {
        FatalErrorInFunction
            << "Unknown kind " << kind_ << ", valid: point average"
            << abort(FatalError);
    }
    if (rows_ != "all" && rows_ != "boundary")
    {
        FatalErrorInFunction
            << "Unknown rows " << rows_ << ", valid: all boundary"
            << abort(FatalError);
    }
    if (patchCells_ != "all" && patchCells_ != "interior")
    {
        FatalErrorInFunction
            << "Unknown patchCells " << patchCells_ << ", valid: all interior"
            << abort(FatalError);
    }
    if (order_ < 0 || ratio_ < 1)
    {
        FatalErrorInFunction
            << "Invalid order " << order_ << " or ratio " << ratio_
            << abort(FatalError);
    }
    if (Pstream::parRun())
    {
        FatalErrorInFunction
            << "pressureProjectionDefect is serial only (cell patches do not "
            << "cross processor boundaries)" << abort(FatalError);
    }

    calcOperator();
}


// * * * * * * * * * * * * * * * Member Functions  * * * * * * * * * * * * * //

Foam::tmp<Foam::scalarField> Foam::pressureProjectionDefect::defect
(
    const scalarField& p
) const
{
    tmp<scalarField> tresult(new scalarField(rowCells_.size(), 0.0));
    scalarField& result = tresult.ref();
    forAll(rowCells_, rowI)
    {
        scalar d = p[rowCells_[rowI]];
        const labelList& S = stencil_[rowI];
        const scalarList& w = weights_[rowI];
        forAll(S, j)
        {
            d -= w[j]*p[S[j]];
        }
        result[rowI] = d;
    }
    return tresult;
}


Foam::tmp<Foam::scalarField> Foam::pressureProjectionDefect::penalty
(
    const scalarField& p
) const
{
    const scalarField d(defect(p));
    const scalarField& V = mesh_.V().field();
    tmp<scalarField> tresult(new scalarField(mesh_.nCells(), 0.0));
    scalarField& result = tresult.ref();
    forAll(rowCells_, rowI)
    {
        const label cellP = rowCells_[rowI];
        const scalar vd = V[cellP]*d[rowI];
        result[cellP] += vd;
        const labelList& S = stencil_[rowI];
        const scalarList& w = weights_[rowI];
        forAll(S, j)
        {
            result[S[j]] -= w[j]*vd;
        }
    }
    return tresult;
}


void Foam::pressureProjectionDefect::compactPattern
(
    scalarField& diag,
    scalarField& upper
) const
{
    diag.setSize(mesh_.nCells());
    diag = 0;
    upper.setSize(mesh_.nInternalFaces());
    upper = 0;

    const scalarField& V = mesh_.V().field();
    const labelUList& own = mesh_.owner();
    const labelUList& nei = mesh_.neighbour();
    const cellList& cells = mesh_.cells();

    // Internal face between two cells, or -1
    auto faceBetween = [&](const label a, const label b)
    {
        const cell& c = cells[a];
        forAll(c, i)
        {
            const label faceI = c[i];
            if (faceI < mesh_.nInternalFaces())
            {
                if
                (
                    (own[faceI] == a && nei[faceI] == b)
                 || (own[faceI] == b && nei[faceI] == a)
                )
                {
                    return faceI;
                }
            }
        }
        return label(-1);
    };

    forAll(rowCells_, rowI)
    {
        const label cellP = rowCells_[rowI];
        const labelList& S = stencil_[rowI];
        const scalarList& w = weights_[rowI];
        const label n = S.size() + 1;
        labelList cl(n);
        scalarList cf(n);
        cl[0] = cellP;
        cf[0] = 1.0;
        forAll(S, j)
        {
            cl[j + 1] = S[j];
            cf[j + 1] = -w[j];
        }
        for (label i = 0; i < n; ++i)
        {
            diag[cl[i]] += V[cellP]*cf[i]*cf[i];
            for (label j = i + 1; j < n; ++j)
            {
                const label faceI = faceBetween(cl[i], cl[j]);
                if (faceI >= 0)
                {
                    upper[faceI] += V[cellP]*cf[i]*cf[j];
                }
            }
        }
    }
}


Foam::label Foam::pressureProjectionDefect::minStencil() const
{
    label m = labelMax;
    forAll(stencil_, i)
    {
        m = min(m, stencil_[i].size());
    }
    return m;
}


Foam::label Foam::pressureProjectionDefect::maxStencil() const
{
    label m = 0;
    forAll(stencil_, i)
    {
        m = max(m, stencil_[i].size());
    }
    return m;
}


// ************************************************************************* //
