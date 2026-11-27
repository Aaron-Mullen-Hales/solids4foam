/*---------------------------------------------------------------------------*\
License
    This file is part of solids4foam.

    solids4foam is free software: you can redistribute it and/or modify it
    under the terms of the GNU General Public License as published by the
    Free Software Foundation, either version 3 of the License, or (at your
    option) any later version.

Description
    RESEARCH (opt-in, experimental): numerical core of GMRES-SDR, GMRES with
    randomized sketching and deflated restarting,

        L. Burke, S. Guettel, K. M. Soodhalter, SIAM J. Matrix Anal. Appl.
        (2025), doi:10.1137/23M1619472 (arXiv:2311.14206, Algorithm 3.1).

    Written from the paper (clean-room); the authors' MATLAB code has no
    licence and was only used as a behavioural reference.

    One cycle (Algorithm 3.1), for A e = r0 with recycling space U:
      - truncated Arnoldi: each new vector is orthogonalised against the
        previous t basis vectors only (modified GS, or classical GS in the
        window = one reduction);
      - every new basis vector is sketched, S v_{j+1}; S A V_j is formed from
        the banded Hessenberg relation A V_j = V_{j+1} H_j (no extra sketch);
      - sketched least squares  y = argmin || S r0 - S A [U V_j] y ||, via an
        incrementally updated QR (classical GS with one reorthogonalisation)
        of S A W = [S A U, S A V_j];
      - the sketched residual decides when to form x~ = [U V_j] y and check
        the true residual r0 - A x~ (one extra operator application); the
        safety factor is raised to ||r||/||S r~|| when a check fails;
      - deflated restart: truncated SVD S A W = U_l Sigma_l Vh_l^T,
        M_l = U_l^T S W Vh_l, the k eigenvalues of the pencil (M_l, Sigma_l)
        of largest modulus (smallest sketched harmonic Ritz values); the
        selected invariant subspace is orthonormalised in coefficient space
        (Z), U <- W Vh_l Z, S U <- S W Vh_l Z, S A U <- S A W Vh_l Z
        (implicit updates, no new sketches, A U is never formed).
      Paper's ordered QZ is replaced by eigenvectors of Sigma_l^{-1} M_l and
      a QR of their real basis: the same invariant subspace (iterates depend
      only on span(U)); complex pairs are kept together (k may become k+1).

    Sketch: sparse sign embedding (not the paper's subsampled randomized
    DCT): column g of S has zeta nonzeros +-1/sqrt(zeta) in rows drawn by a
    hash of (seed, global index), so S is independent of the decomposition
    and needs no distributed transform. Its local part is fused with the
    Arnoldi norm into one MPI_Allreduce of s+1 values per iteration.

SourceFiles
    gmresSdrCore.C

\*---------------------------------------------------------------------------*/

#ifndef gmresSdrCore_H
#define gmresSdrCore_H

#include <petscvec.h>
#include <petsclog.h>
#include <functional>
#include <vector>
#include <Eigen/Dense>

namespace Foam
{
namespace gmresSdr
{

struct Params
{
    PetscInt m = 100;           // Arnoldi steps per cycle
    PetscInt k = 20;            // recycling (deflation) dimension
    PetscInt t = 2;             // truncation: orthogonalise against t vectors
    PetscInt s = 0;             // sketch rows; 0: 4 (m + k)
    PetscInt zeta = 8;          // nonzeros per sketch column
    unsigned long long seed = 1;
    PetscReal safety0 = 1.4;    // initial safety factor (paper)
    PetscReal svdTol = 1e-15;   // relative SVD truncation in the restart
    PetscBool windowCGS = PETSC_FALSE; // classical GS in the window
    PetscBool deflate = PETSC_TRUE;    // false: sketched truncated GMRES(m)
};

struct Stats
{
    long arnoldiIts = 0;
    long checkApplies = 0;      // extra operator applications for checks
    long cycles = 0;
    long checks = 0;
    long failedChecks = 0;
    long sketches = 0;
    long fusedReductions = 0;   // sketch + norm allreduce (s+1 values)
    long orthReductions = 0;    // window inner products
    long restartsDeflated = 0;
    PetscReal maxSafety = 0;
    PetscInt lastK = 0;
    void reset() { *this = Stats(); }
};


class SparseSignSketch
{
    PetscInt s_ = 0;
    PetscInt zeta_ = 0;
    std::vector<PetscInt> rows_;
    std::vector<double> vals_;

public:

    void setUp
    (
        PetscInt s,
        PetscInt zeta,
        unsigned long long seed,
        PetscInt rstart,
        PetscInt nLocal
    );

    PetscInt s() const { return s_; }

    //- Add the local part of S x to out[0..s-1]
    void applyLocal(const PetscScalar* x, double* out) const;

    //- Explicit local block (for tests): entries (row, col-local, value)
    void localEntries
    (
        std::vector<PetscInt>& r,
        std::vector<PetscInt>& c,
        std::vector<double>& v
    ) const;
};


class Operator
{
public:
    virtual ~Operator() {}
    virtual PetscErrorCode apply(Vec x, Vec y) = 0;
};


class Solver
{
public:

    //- Called with the TRUE residual norm; set reason (0: continue)
    typedef std::function<PetscErrorCode(PetscInt, PetscReal, int&)> CheckFn;

    //- Called with the SKETCHED residual estimate after each iteration
    typedef std::function<PetscErrorCode(PetscInt, PetscReal)> MonitorFn;

private:

    Params p_;
    MPI_Comm comm_ = MPI_COMM_NULL;
    PetscInt s_ = 0;
    SparseSignSketch S_;

    std::vector<Vec> V_;        // m + 1
    std::vector<Vec> U_;        // k + 1
    std::vector<Vec> Unew_;     // k + 1
    Vec e_ = nullptr, Ae_ = nullptr, rTrial_ = nullptr;

    PetscInt nU_ = 0;
    Eigen::MatrixXd SU_, SAU_;

    Stats stats_;
    std::vector<double> sbuf_;

    static PetscLogEvent evOrth_, evSketch_, evLsq_, evRestart_, evCheck_;
    static bool eventsRegistered_;

    PetscErrorCode sketchAndNorm(Vec v, Eigen::VectorXd& Sv, PetscReal& nrm);

    //- One cycle; returns reason via argument
    PetscErrorCode cycle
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
    );

public:

    Solver() {}
    ~Solver();

    PetscErrorCode setUp(Vec templ, const Params& p);
    void resetRecycle() { nU_ = 0; }
    const Stats& stats() const { return stats_; }
    Stats& stats() { return stats_; }
    PetscInt sketchSize() const { return s_; }
    const SparseSignSketch& sketch() const { return S_; }

    //- Solve A e = r (r: initial residual, overwritten with the final true
    //  residual); x += e. ttol: absolute target on ||r||.
    PetscErrorCode solve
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
    );
};

} // End namespace gmresSdr
} // End namespace Foam

#endif
