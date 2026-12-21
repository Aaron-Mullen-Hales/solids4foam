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

Namespace
    Foam::compactBlockKernels

Description
    Kernels of the fused coefficient solve (compactCoefficientSolver
    { fused yes; }): block sparse products and block ILU triangular solves
    applied to three right-hand sides at once.

    Storage. A block matrix of block size BS is kept as blocks of BP x BS
    values, column-major, BP = BS rounded up to a multiple of 4 (the rows
    BS..BP-1 are zero). A block vector of three right-hand sides is kept
    cell by cell as [cell][rhs][BP]: the BP entries of right-hand side c of
    cell i are contiguous, and its last BP - BS entries are zero.

    Every kernel is built from one update, acc -= V t, of a BP x 3 block
    of accumulators by one BP x BS block V and one BS x 3 block t. It is
    register-blocked: eight (or four) rows of the three right-hand sides
    are kept in registers while the BS columns of V are streamed, so each
    block of the matrix is read once for the three right-hand sides.

    The matrix values may be stored in single precision (T = float); the
    products are always formed in double precision.

SourceFiles
    compactBlockKernels.H

\*---------------------------------------------------------------------------*/

#ifndef compactBlockKernels_H
#define compactBlockKernels_H

#include <cstddef>
#include <cstdint>

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{
namespace compactBlockKernels
{

//- Padded block size
constexpr int padded(const int bs)
{
    return (bs + 3)/4*4;
}

//- Block sizes with kernel instances (multiply, luSolve): the number of
//  coefficients of the 3-D reconstruction of order 1 to 4
inline bool hasKernels(const int bs)
{
    return bs == 3 || bs == 9 || bs == 19 || bs == 34;
}

//- acc(R0:R0+NR, c) -= sum_q V(R0:R0+NR, q) t(q, c), c = 0, 1, 2
template<int BS, int BP, int R0, int NR, class T>
inline void chunk
(
    double* __restrict acc,
    const T* __restrict v,
    const double* __restrict t
)
{
    double a0[NR], a1[NR], a2[NR];
    for (int r = 0; r < NR; ++r)
    {
        a0[r] = acc[R0 + r];
        a1[r] = acc[BP + R0 + r];
        a2[r] = acc[2*BP + R0 + r];
    }
    for (int q = 0; q < BS; ++q)
    {
        const T* __restrict vq = v + q*BP + R0;
        const double t0 = t[q];
        const double t1 = t[BP + q];
        const double t2 = t[2*BP + q];
        for (int r = 0; r < NR; ++r)
        {
            const double vr = double(vq[r]);
            a0[r] -= vr*t0;
            a1[r] -= vr*t1;
            a2[r] -= vr*t2;
        }
    }
    for (int r = 0; r < NR; ++r)
    {
        acc[R0 + r] = a0[r];
        acc[BP + R0 + r] = a1[r];
        acc[2*BP + R0 + r] = a2[r];
    }
}

//- acc -= V t over all BP rows, in chunks of eight (and a last four)
//  (C++14: recursion by partial specialisation on the chunk kind)
template
<
    int BS, int BP, int R0, class T,
    int Kind = (R0 + 8 <= BP ? 8 : (R0 + 4 <= BP ? 4 : 0))
>
struct updater
{
    static inline void apply
    (
        double* __restrict acc,
        const T* __restrict v,
        const double* __restrict t
    )
    {
        chunk<BS, BP, R0, 8, T>(acc, v, t);
        updater<BS, BP, R0 + 8, T>::apply(acc, v, t);
    }
};

template<int BS, int BP, int R0, class T>
struct updater<BS, BP, R0, T, 4>
{
    static inline void apply
    (
        double* __restrict acc,
        const T* __restrict v,
        const double* __restrict t
    )
    {
        chunk<BS, BP, R0, 4, T>(acc, v, t);
    }
};

template<int BS, int BP, int R0, class T>
struct updater<BS, BP, R0, T, 0>
{
    static inline void apply(double*, const T*, const double*)
    {}
};

template<int BS, int BP, int R0, class T>
inline void update
(
    double* __restrict acc,
    const T* __restrict v,
    const double* __restrict t
)
{
    updater<BS, BP, R0, T>::apply(acc, v, t);
}

//- y = A x for a block CSR matrix (row pointers ai, block columns aj)
template<int BS, class T>
void multiply
(
    const std::int64_t nRows,
    const std::int64_t* ai,
    const std::int64_t* aj,
    const T* aa,
    const double* x,
    double* y
)
{
    constexpr int BP = padded(BS);
    constexpr int BB = BP*BS;
    constexpr int W = 3*BP;
    alignas(64) double acc[W];
    for (std::int64_t i = 0; i < nRows; ++i)
    {
        for (int k = 0; k < W; ++k)
        {
            acc[k] = 0;
        }
        const T* v = aa + std::size_t(BB)*ai[i];
        for (std::int64_t k = ai[i]; k < ai[i + 1]; ++k, v += BB)
        {
            update<BS, BP, 0, T>(acc, v, x + aj[k]*W);
        }
        double* yi = y + i*W;
        for (int k = 0; k < W; ++k)
        {
            yi[k] = -acc[k];
        }
    }
}

//- x = (LU)^-1 x, in place, for a block ILU factor in PETSc's SeqBAIJ
//  layout (natural ordering): the strictly lower blocks of row i are
//  fi[i]..fi[i+1]-1 (unit diagonal), the strictly upper blocks are
//  fd[i+1]+1..fd[i]-1 and block fd[i] is the inverse of the pivot block
template<int BS, class T>
void luSolve
(
    const std::int64_t nRows,
    const std::int64_t* fi,
    const std::int64_t* fj,
    const std::int64_t* fd,
    const T* fa,
    double* x
)
{
    constexpr int BP = padded(BS);
    constexpr int BB = BP*BS;
    constexpr int W = 3*BP;
    alignas(64) double acc[W];
    alignas(64) double tmp[W];

    for (std::int64_t i = 1; i < nRows; ++i)
    {
        double* xi = x + i*W;
        for (int k = 0; k < W; ++k)
        {
            acc[k] = xi[k];
        }
        const T* v = fa + std::size_t(BB)*fi[i];
        for (std::int64_t k = fi[i]; k < fi[i + 1]; ++k, v += BB)
        {
            update<BS, BP, 0, T>(acc, v, x + fj[k]*W);
        }
        for (int k = 0; k < W; ++k)
        {
            xi[k] = acc[k];
        }
    }

    for (std::int64_t i = nRows - 1; i >= 0; --i)
    {
        double* xi = x + i*W;
        for (int k = 0; k < W; ++k)
        {
            acc[k] = xi[k];
        }
        const T* v = fa + std::size_t(BB)*(fd[i + 1] + 1);
        for (std::int64_t k = fd[i + 1] + 1; k < fd[i]; ++k, v += BB)
        {
            update<BS, BP, 0, T>(acc, v, x + fj[k]*W);
        }
        for (int k = 0; k < W; ++k)
        {
            tmp[k] = 0;
            acc[k] = -acc[k];
        }
        update<BS, BP, 0, T>(tmp, fa + std::size_t(BB)*fd[i], acc);
        for (int k = 0; k < W; ++k)
        {
            xi[k] = tmp[k];
        }
    }
}

} // End namespace compactBlockKernels
} // End namespace Foam

#endif

// ************************************************************************* //
