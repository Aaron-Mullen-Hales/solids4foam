/*---------------------------------------------------------------------------*\
License
    This file is part of solids4foam (GPL v3 or later).

Description
    RESEARCH: GMRES-SDR numerical core, see gmresSdrCore.H.

\*---------------------------------------------------------------------------*/

#include "gmresSdrCore.H"
#include <cmath>
#include <algorithm>
#include <complex>
#include <Eigen/SVD>
#include <Eigen/Eigenvalues>
#include <Eigen/QR>

namespace Foam
{
namespace gmresSdr
{

PetscLogEvent Solver::evOrth_ = 0;
PetscLogEvent Solver::evSketch_ = 0;
PetscLogEvent Solver::evLsq_ = 0;
PetscLogEvent Solver::evRestart_ = 0;
PetscLogEvent Solver::evCheck_ = 0;
bool Solver::eventsRegistered_ = false;


// * * * * * * * * * * * * * * * Sparse sign sketch * * * * * * * * * * * * //

static inline unsigned long long splitmix64(unsigned long long x)
{
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30))*0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27))*0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}


void SparseSignSketch::setUp
(
    PetscInt s,
    PetscInt zeta,
    unsigned long long seed,
    PetscInt rstart,
    PetscInt nLocal
)
{
    s_ = s;
    zeta_ = std::min(zeta, s);
    rows_.assign(size_t(nLocal)*zeta_, 0);
    vals_.assign(size_t(nLocal)*zeta_, 0.0);
    const double scale = 1.0/std::sqrt(double(zeta_));

    for (PetscInt i = 0; i < nLocal; ++i)
    {
        const unsigned long long g = (unsigned long long)(rstart + i);
        unsigned long long h = splitmix64(seed*0x100000001B3ULL ^ splitmix64(g));
        PetscInt nSet = 0;
        while (nSet < zeta_)
        {
            h = splitmix64(h);
            const PetscInt row = PetscInt(h % (unsigned long long)s_);
            bool dup = false;
            for (PetscInt l = 0; l < nSet; ++l)
            {
                if (rows_[size_t(i)*zeta_ + l] == row) { dup = true; break; }
            }
            if (dup) continue;
            rows_[size_t(i)*zeta_ + nSet] = row;
            vals_[size_t(i)*zeta_ + nSet] = ((h >> 63) ? scale : -scale);
            ++nSet;
        }
    }
}


void SparseSignSketch::applyLocal(const PetscScalar* x, double* out) const
{
    const size_t n = rows_.size()/std::max<PetscInt>(zeta_, 1);
    const PetscInt* r = rows_.data();
    const double* v = vals_.data();
    for (size_t i = 0; i < n; ++i)
    {
        const double xi = PetscRealPart(x[i]);
        for (PetscInt l = 0; l < zeta_; ++l)
        {
            out[r[l]] += v[l]*xi;
        }
        r += zeta_;
        v += zeta_;
    }
}


void SparseSignSketch::localEntries
(
    std::vector<PetscInt>& r,
    std::vector<PetscInt>& c,
    std::vector<double>& v
) const
{
    r.clear(); c.clear(); v.clear();
    const size_t n = rows_.size()/std::max<PetscInt>(zeta_, 1);
    for (size_t i = 0; i < n; ++i)
    {
        for (PetscInt l = 0; l < zeta_; ++l)
        {
            r.push_back(rows_[i*zeta_ + l]);
            c.push_back(PetscInt(i));
            v.push_back(vals_[i*zeta_ + l]);
        }
    }
}


// * * * * * * * * * * * * * * * * Solver  * * * * * * * * * * * * * * * * //

Solver::~Solver()
{
    for (Vec& v : V_) VecDestroy(&v);
    for (Vec& v : U_) VecDestroy(&v);
    for (Vec& v : Unew_) VecDestroy(&v);
    VecDestroy(&e_);
    VecDestroy(&Ae_);
    VecDestroy(&rTrial_);
}


PetscErrorCode Solver::setUp(Vec templ, const Params& p)
{
    PetscFunctionBeginUser;
    p_ = p;
    PetscCheck(p_.m >= 1 && p_.t >= 1 && p_.k >= 0, PETSC_COMM_SELF,
               PETSC_ERR_ARG_OUTOFRANGE, "GMRES-SDR: need m >= 1, t >= 1, k >= 0");
    s_ = (p_.s > 0) ? p_.s : 4*(p_.m + p_.k);

    if (!eventsRegistered_)
    {
        PetscClassId cid;
        PetscCall(PetscClassIdRegister("GMRES-SDR", &cid));
        PetscCall(PetscLogEventRegister("SDR_Orthog", cid, &evOrth_));
        PetscCall(PetscLogEventRegister("SDR_Sketch", cid, &evSketch_));
        PetscCall(PetscLogEventRegister("SDR_LSQR", cid, &evLsq_));
        PetscCall(PetscLogEventRegister("SDR_Restart", cid, &evRestart_));
        PetscCall(PetscLogEventRegister("SDR_Check", cid, &evCheck_));
        eventsRegistered_ = true;
    }

    PetscCall(PetscObjectGetComm((PetscObject)templ, &comm_));
    PetscInt rstart, rend, N;
    PetscCall(VecGetOwnershipRange(templ, &rstart, &rend));
    PetscCall(VecGetSize(templ, &N));
    S_.setUp(s_, p_.zeta, p_.seed, rstart, rend - rstart);
    sbuf_.assign(size_t(s_) + 1, 0.0);

    for (Vec& v : V_) PetscCall(VecDestroy(&v));
    for (Vec& v : U_) PetscCall(VecDestroy(&v));
    for (Vec& v : Unew_) PetscCall(VecDestroy(&v));
    V_.assign(size_t(p_.m) + 1, nullptr);
    U_.assign(size_t(p_.k) + 1, nullptr);
    Unew_.assign(size_t(p_.k) + 1, nullptr);
    for (Vec& v : V_) PetscCall(VecDuplicate(templ, &v));
    if (p_.deflate && p_.k > 0)
    {
        for (Vec& v : U_) PetscCall(VecDuplicate(templ, &v));
        for (Vec& v : Unew_) PetscCall(VecDuplicate(templ, &v));
    }
    PetscCall(VecDestroy(&e_));
    PetscCall(VecDestroy(&Ae_));
    PetscCall(VecDestroy(&rTrial_));
    PetscCall(VecDuplicate(templ, &e_));
    PetscCall(VecDuplicate(templ, &Ae_));
    PetscCall(VecDuplicate(templ, &rTrial_));
    nU_ = 0;
    PetscFunctionReturn(PETSC_SUCCESS);
}


PetscErrorCode Solver::sketchAndNorm
(
    Vec v,
    Eigen::VectorXd& Sv,
    PetscReal& nrm
)
{
    PetscFunctionBeginUser;
    PetscCall(PetscLogEventBegin(evSketch_, 0, 0, 0, 0));
    std::fill(sbuf_.begin(), sbuf_.end(), 0.0);
    const PetscScalar* a;
    PetscInt nl;
    PetscCall(VecGetLocalSize(v, &nl));
    PetscCall(VecGetArrayRead(v, &a));
    S_.applyLocal(a, sbuf_.data());
    double ss = 0;
    for (PetscInt i = 0; i < nl; ++i) ss += PetscRealPart(a[i]*PetscConj(a[i]));
    sbuf_[s_] = ss;
    PetscCall(VecRestoreArrayRead(v, &a));
    PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, sbuf_.data(), int(s_ + 1), MPI_DOUBLE, MPI_SUM, comm_));
    Sv = Eigen::Map<Eigen::VectorXd>(sbuf_.data(), s_);
    nrm = std::sqrt(std::max(sbuf_[s_], 0.0));
    stats_.sketches++;
    stats_.fusedReductions++;
    PetscCall(PetscLogFlops(2.0*nl*(p_.zeta + 1)));
    PetscCall(PetscLogEventEnd(evSketch_, 0, 0, 0, 0));
    PetscFunctionReturn(PETSC_SUCCESS);
}


namespace
{
// Append column c to the thin QR (Q: s x n, R: n x n), CGS with one
// reorthogonalisation. Returns the new diagonal entry.
double qrAppend
(
    Eigen::MatrixXd& Q,
    Eigen::MatrixXd& R,
    Eigen::Index n,
    const Eigen::VectorXd& c
)
{
    Eigen::VectorXd q = c;
    for (int pass = 0; pass < 2; ++pass)
    {
        if (n > 0)
        {
            const Eigen::VectorXd h = Q.leftCols(n).transpose()*q;
            q.noalias() -= Q.leftCols(n)*h;
            R.col(n).head(n) += h;
        }
    }
    const double rnn = q.norm();
    R(n, n) = rnn;
    if (rnn > 0)
    {
        Q.col(n) = q/rnn;
    }
    else
    {
        Q.col(n).setZero();
    }
    return rnn;
}
}


PetscErrorCode Solver::cycle
(
    Operator& A,
    Vec r,
    Vec x,
    PetscReal ttol,
    PetscInt maxIts,
    PetscInt& its,
    PetscReal& safety,
    const CheckFn& check,
    const MonitorFn& monitor,
    int& reason
)
{
    PetscFunctionBeginUser;
    const PetscInt m = p_.m;
    const PetscInt t = p_.t;
    const PetscInt kh = nU_;
    stats_.cycles++;

    // Sketch and norm of r0, fused (one reduction)
    Eigen::VectorXd Sr0;
    PetscReal beta;
    PetscCall(sketchAndNorm(r, Sr0, beta));
    if (beta == 0)
    {
        PetscCall(check(its, 0.0, reason));
        PetscFunctionReturn(PETSC_SUCCESS);
    }

    PetscCall(VecCopy(r, V_[0]));
    PetscCall(VecScale(V_[0], 1.0/beta));

    Eigen::MatrixXd SV(s_, m + 1), SAV(s_, m);
    SV.col(0) = Sr0/beta;
    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(m + 1, m);
    Eigen::MatrixXd Q(s_, kh + m), R = Eigen::MatrixXd::Zero(kh + m, kh + m);
    Eigen::VectorXd qtb(kh + m);
    const double sr0sq = Sr0.squaredNorm();
    Eigen::Index n = 0;

    PetscCall(PetscLogEventBegin(evLsq_, 0, 0, 0, 0));
    for (PetscInt c = 0; c < kh; ++c)
    {
        qrAppend(Q, R, n, SAU_.col(c));
        qtb(n) = Q.col(n).dot(Sr0);
        ++n;
    }
    PetscCall(PetscLogEventEnd(evLsq_, 0, 0, 0, 0));

    std::vector<PetscScalar> hwin(static_cast<size_t>(t));
    PetscInt nArn = 0;
    bool done = false;

    for (PetscInt j = 0; j < m && !done; ++j)
    {
        Vec w = V_[j + 1];
        PetscCall(A.apply(V_[j], w));
        ++its;
        stats_.arnoldiIts++;

        // Truncated orthogonalisation against V_{i0..j}
        PetscCall(PetscLogEventBegin(evOrth_, 0, 0, 0, 0));
        const PetscInt i0 = std::max<PetscInt>(0, j - t + 1);
        const PetscInt nw = j - i0 + 1;
        if (p_.windowCGS)
        {
            PetscCall(VecMDot(w, nw, &V_[i0], hwin.data()));
            for (PetscInt i = 0; i < nw; ++i) hwin[i] = -hwin[i];
            PetscCall(VecMAXPY(w, nw, hwin.data(), &V_[i0]));
            for (PetscInt i = 0; i < nw; ++i) H(i0 + i, j) = -PetscRealPart(hwin[i]);
            stats_.orthReductions++;
        }
        else
        {
            for (PetscInt i = i0; i <= j; ++i)
            {
                PetscScalar hij;
                PetscCall(VecDot(w, V_[i], &hij));
                PetscCall(VecAXPY(w, -hij, V_[i]));
                H(i, j) = PetscRealPart(hij);
                stats_.orthReductions++;
            }
        }
        PetscCall(PetscLogEventEnd(evOrth_, 0, 0, 0, 0));

        // Norm and sketch of w, fused (one reduction)
        Eigen::VectorXd Sw;
        PetscReal hn;
        PetscCall(sketchAndNorm(w, Sw, hn));
        H(j + 1, j) = hn;
        const bool breakdown = !(hn > 0);
        if (!breakdown)
        {
            PetscCall(VecScale(w, 1.0/hn));
            SV.col(j + 1) = Sw/hn;
        }
        else
        {
            SV.col(j + 1).setZero();
        }

        // S A v_j = S V_{j+1} H(:, j) (banded)
        PetscCall(PetscLogEventBegin(evLsq_, 0, 0, 0, 0));
        SAV.col(j).setZero();
        for (PetscInt i = i0; i <= j + 1; ++i)
        {
            SAV.col(j) += H(i, j)*SV.col(i);
        }
        const double rnn = qrAppend(Q, R, n, SAV.col(j));
        qtb(n) = Q.col(n).dot(Sr0);
        ++n;
        const double sres =
            std::sqrt(std::max(sr0sq - qtb.head(n).squaredNorm(), 0.0));
        PetscCall(PetscLogFlops(4.0*s_*n + 2.0*s_*(t + 1)));
        PetscCall(PetscLogEventEnd(evLsq_, 0, 0, 0, 0));
        PetscCall(monitor(its, sres));

        const bool rankLoss = !(rnn > 1e-14*SAV.col(j).norm());
        const bool last = (j == m - 1) || its >= maxIts || breakdown || rankLoss;

        if (sres < ttol/safety || last)
        {
            nArn = j + 1;
            PetscCall(PetscLogEventBegin(evCheck_, 0, 0, 0, 0));
            // y = R^{-1} Q^T S r0 (drop a rank-deficient last column)
            Eigen::Index nn = n;
            if (rankLoss) --nn;
            Eigen::VectorXd y =
                R.topLeftCorner(nn, nn).triangularView<Eigen::Upper>()
                .solve(qtb.head(nn));
            std::vector<PetscScalar> yc(y.data(), y.data() + nn);
            PetscCall(VecSet(e_, 0.0));
            const PetscInt nUy = std::min<PetscInt>(kh, PetscInt(nn));
            if (nUy > 0) PetscCall(VecMAXPY(e_, nUy, yc.data(), U_.data()));
            const PetscInt nVy = PetscInt(nn) - nUy;
            if (nVy > 0) PetscCall(VecMAXPY(e_, nVy, yc.data() + nUy, V_.data()));
            PetscCall(PetscLogEventEnd(evCheck_, 0, 0, 0, 0));

            PetscCall(A.apply(e_, Ae_));
            stats_.checkApplies++;
            stats_.checks++;

            PetscCall(PetscLogEventBegin(evCheck_, 0, 0, 0, 0));
            PetscCall(VecWAXPY(rTrial_, -1.0, Ae_, r));
            PetscReal rn;
            PetscCall(VecNorm(rTrial_, NORM_2, &rn));
            PetscCall(PetscLogEventEnd(evCheck_, 0, 0, 0, 0));

            PetscCall(check(its, rn, reason));
            if (reason != 0 || last)
            {
                PetscCall(VecAXPY(x, 1.0, e_));
                PetscCall(VecCopy(rTrial_, r));
                done = true;
            }
            else
            {
                stats_.failedChecks++;
                if (sres > 0) safety = std::max(safety, rn/sres);
                stats_.maxSafety = std::max(stats_.maxSafety, safety);
            }
        }
    }

    // ---- deflated restart: update U, SU, SAU from the sketched pencil ----
    if (reason == 0 && p_.deflate && p_.k > 0 && its < maxIts)
    {
        PetscCall(PetscLogEventBegin(evRestart_, 0, 0, 0, 0));
        const Eigen::Index nW = kh + nArn;
        Eigen::MatrixXd SAW(s_, nW), SW(s_, nW);
        if (kh > 0)
        {
            SAW.leftCols(kh) = SAU_;
            SW.leftCols(kh) = SU_;
        }
        SAW.rightCols(nArn) = SAV.leftCols(nArn);
        SW.rightCols(nArn) = SV.leftCols(nArn);

        Eigen::BDCSVD<Eigen::MatrixXd> svd(SAW, Eigen::ComputeThinU | Eigen::ComputeThinV);
        const Eigen::VectorXd sig = svd.singularValues();
        Eigen::Index l = 0;
        while (l < sig.size() && sig(l) > p_.svdTol*sig(0)) ++l;

        if (l > 0)
        {
            const Eigen::MatrixXd Uh = svd.matrixU().leftCols(l);
            const Eigen::MatrixXd Vh = svd.matrixV().leftCols(l);
            const Eigen::MatrixXd M = Uh.transpose()*SW*Vh;
            const Eigen::MatrixXd B = sig.head(l).cwiseInverse().asDiagonal()*M;
            Eigen::EigenSolver<Eigen::MatrixXd> es(B, true);
            const Eigen::VectorXcd lam = es.eigenvalues();
            const Eigen::MatrixXcd evec = es.eigenvectors();
            std::vector<Eigen::Index> idx(static_cast<size_t>(l));
            for (Eigen::Index i = 0; i < l; ++i) idx[size_t(i)] = i;
            std::stable_sort(idx.begin(), idx.end(),
                [&](Eigen::Index a, Eigen::Index b) { return std::abs(lam(a)) > std::abs(lam(b)); });

            // Real basis of the selected invariant subspace (pairs together)
            std::vector<Eigen::VectorXd> cols;
            const Eigen::Index kWant = std::min<Eigen::Index>(p_.k, l);
            std::vector<bool> used(static_cast<size_t>(l), false);
            for (Eigen::Index ii = 0; ii < l && Eigen::Index(cols.size()) < kWant; ++ii)
            {
                const Eigen::Index a = idx[size_t(ii)];
                if (used[size_t(a)]) continue;
                used[size_t(a)] = true;
                if (std::abs(lam(a).imag()) <= 1e-12*std::abs(lam(a)))
                {
                    cols.push_back(evec.col(a).real());
                }
                else
                {
                    // mark the conjugate partner as used
                    for (Eigen::Index b = 0; b < l; ++b)
                    {
                        if (!used[size_t(b)] && std::abs(lam(b) - std::conj(lam(a))) <= 1e-10*std::abs(lam(a)))
                        {
                            used[size_t(b)] = true;
                            break;
                        }
                    }
                    cols.push_back(evec.col(a).real());
                    cols.push_back(evec.col(a).imag());
                }
            }
            const Eigen::Index kk = std::min<Eigen::Index>(Eigen::Index(cols.size()), p_.k + 1);
            Eigen::MatrixXd Z(l, kk);
            for (Eigen::Index c = 0; c < kk; ++c) Z.col(c) = cols[size_t(c)];
            Eigen::HouseholderQR<Eigen::MatrixXd> qr(Z);
            const Eigen::MatrixXd Zq = qr.householderQ()*Eigen::MatrixXd::Identity(l, kk);
            const Eigen::MatrixXd JZ = Vh*Zq;   // nW x kk

            // U_new = [U, V_1..nArn] JZ
            std::vector<PetscScalar> coef(static_cast<size_t>(nW));
            for (Eigen::Index c = 0; c < kk; ++c)
            {
                for (Eigen::Index i = 0; i < nW; ++i) coef[size_t(i)] = JZ(i, c);
                PetscCall(VecSet(Unew_[c], 0.0));
                if (kh > 0) PetscCall(VecMAXPY(Unew_[c], kh, coef.data(), U_.data()));
                PetscCall(VecMAXPY(Unew_[c], nArn, coef.data() + kh, V_.data()));
            }
            for (Eigen::Index c = 0; c < kk; ++c) std::swap(U_[c], Unew_[c]);
            SU_ = SW*JZ;
            SAU_ = SAW*JZ;
            nU_ = PetscInt(kk);
            stats_.lastK = nU_;
            stats_.restartsDeflated++;
        }
        PetscCall(PetscLogEventEnd(evRestart_, 0, 0, 0, 0));
    }
    PetscFunctionReturn(PETSC_SUCCESS);
}


PetscErrorCode Solver::solve
(
    Operator& A,
    Vec r,
    Vec x,
    PetscReal ttol,
    PetscInt maxIts,
    PetscInt& its,
    const CheckFn& check,
    const MonitorFn& monitor,
    int& reason
)
{
    PetscFunctionBeginUser;
    reason = 0;
    PetscReal safety = p_.safety0;
    stats_.maxSafety = std::max(stats_.maxSafety, safety);
    while (reason == 0 && its < maxIts)
    {
        PetscCall(cycle(A, r, x, ttol, maxIts, its, safety, check, monitor, reason));
    }
    PetscFunctionReturn(PETSC_SUCCESS);
}

} // End namespace gmresSdr
} // End namespace Foam
