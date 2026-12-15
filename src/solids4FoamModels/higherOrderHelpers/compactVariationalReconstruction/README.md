---
sort: 20
---

# compactVariationalReconstruction

Compact variational reconstruction of the cell-average displacement (and,
for the mixed formulation, pressure) used by the high-order finite-volume
solid models. Each cell carries a polynomial of degree `polynomialOrder`
(1, 2 or 3) whose cell average equals the cell value; the remaining
coefficients minimise a face-jump functional that couples each cell only to
its face neighbours.

There are two ways of handling the polynomial coefficients:

- **Compact 1** (`compactCoefficientSolve coupled;`): the coefficients are
  extra unknowns of the outer Newton (PETSc SNES/JFNK) system.
- **Compact 2** (`compactCoefficientSolve eliminated;`): the coefficients are
  eliminated by a global linear solve at every residual evaluation, so the
  outer system holds the displacement only. Serial only.

Both give the same discretisation; on the finite-strain manufactured-solution
benchmark their error norms agree to about 1e-11.

---

## Usage

In the coefficients of the solid model (for example
`nonLinearGeometryTotalLagrangianTotalDisplacementCoeffs`):

```c++
solutionAlgorithm   PETScSNES;

highOrderCoeffs
{
    highOrderJacobian false;
    highOrderResidual true;

    displacement
    {
        type            compactVariational;
        polynomialOrder 3;
    }
}

compactCoefficientSolve eliminated;     // Compact 2; or: coupled (Compact 1)
```

### Compact 2: the coefficient solve

The coefficient matrix depends only on the mesh, so it is assembled once.
Three methods solve with it (sub-dictionary `compactCoefficientSolver`):

```c++
compactCoefficientSolver
{
    method      petsc;      // direct (default) | iterative | petsc
    tolerance   1e-14;      // true relative residual |A c + r|/|r|
    maxIter     2000;
}
```

- `direct`: sparse LDL^T (Eigen, AMD ordering). Exact to round-off, but the
  factor fills in strongly in 3-D (3.7 GB at 20^3 cells and cubic
  polynomials, growing faster than the mesh).
- `iterative`: conjugate gradients with a cell-block Jacobi preconditioner
  on block storage (one nCoeff x nCoeff block per cell and per internal
  face). Memory grows with the mesh only.
- `petsc`: the same conjugate gradients from PETSc: KSP `cg` with PC
  `pbjacobi` on a SeqBAIJ matrix of block size nCoeff. It stores both face
  blocks, so it uses about 60 % more memory than `iterative`, and its
  block kernels are faster. The KSP has its own options prefix
  `compact_displacement_coeff_` (read from the same PETSc options as the
  outer solve, or from `compactCoefficientSolver/petscOptions`), e.g.

  ```c++
  compact_displacement_coeff_ksp_type   cg;
  compact_displacement_coeff_pc_type    pbjacobi;
  ```

  `tolerance` and `maxIter` are always those of the dictionary.

For `iterative` and `petsc` every solve starts from zero, the true residual
is recomputed at the end, and the solve is repeated on it if needed (at most
twice more). With `petsc`, a solve that does not reach the tolerance stops
the run with an error instead of returning inaccurate coefficients.

### Compact 1: lower-memory preconditioner

The default preconditioner of the outer system (block Jacobi with LU) then
factorises the whole coupled matrix, with all coefficient unknowns. The
block preconditioner treats the displacement and the coefficient blocks
separately, and the sparse switch stores only the non-zero entries of the
preconditioning matrix:

```c++
compactPreconditioner { variant full; }
compactSparsePreconditioningMatrix yes;
```

with the PETSc options

```c++
pc_type                                 physics;
compact_uu_ksp_type                     preonly;
compact_uu_pc_type                      lu;
compact_uu_pc_factor_mat_solver_type    mumps;
compact_cc_ksp_type                     cg;
compact_cc_pc_type                      pbjacobi;
compact_cc_ksp_rtol                     "1e-12";
compact_cc_ksp_max_it                   "2000";
```

With `coefficientBlock scalar` the coefficient block of the block
preconditioner is not assembled into the coupled preconditioning matrix
(and not copied out of it). It equals (E_ref/F_ref)(A ⊗ I), with A the
scalar Hessian of the reconstruction functional (the Compact 2 coefficient
matrix), so A is assembled once as a SeqBAIJ matrix and the coefficient
solve of the preconditioner is one `compact_cc_` solve per component:

```c++
compactPreconditioner { variant full; coefficientBlock scalar; }  // default: assembled
compactSparsePreconditioningMatrix yes;
```

On the finite-strain manufactured solution (p = 3) this gives the same
iterations and error norms as `assembled`, with about a third of the peak
memory. Serial, displacement-only.

### Diagnostics

- `S4F_MEMORY_DIAGNOSTICS=1`: memory (resident set, physical footprint and
  their peaks) at named stages of the set-up and the solve.
- `S4F_COMPACT_COEFF_DUMP=<file>`: the displacement coefficients of every
  Compact 2 solve, as raw doubles (for comparing the methods).
- PETSc option `-s4f_log_view`: times of the main PETSc events after each
  load step.
