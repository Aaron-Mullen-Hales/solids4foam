# Environment of the benchmark. Copy to tools/env.sh and edit the paths:
#     cp tools/env.example.sh tools/env.sh
# Every script of the benchmark sources tools/env.sh (or this file if there is
# no env.sh). It must give: OpenFOAM v2312, PETSc (with MUMPS), the solids4foam
# build of this repository on PATH, Gmsh, Python 3 with matplotlib.

# --- cluster modules (example names: check `module avail`) -------------------
# module purge
# module load gcc/12 openmpi/4.1 python/3.11

# --- OpenFOAM v2312 ----------------------------------------------------------
# source /path/to/OpenFOAM-v2312/etc/bashrc
[ -n "${WM_PROJECT_DIR:-}" ] || echo "env: OpenFOAM is not sourced (edit tools/env.sh)" >&2

# --- PETSc 3.22 with MUMPS (the build solids4foam was compiled against) ------
# export PETSC_DIR=/path/to/petsc
# export PETSC_ARCH=arch-linux-c-opt
if [ -n "${PETSC_DIR:-}" ]; then
    export LD_LIBRARY_PATH="$PETSC_DIR/${PETSC_ARCH:-}/lib:${LD_LIBRARY_PATH:-}"
fi

# --- solids4foam: the repository this benchmark lives in ---------------------
export SOLIDS4FOAM_DIR="${SOLIDS4FOAM_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"

# --- manufactured-solution library (tools/build_mms_lib.sh builds it here) ---
export MMS_LIB_DIR="${MMS_LIB_DIR:-${FOAM_USER_LIBBIN:-$HOME/lib}}"

# --- Gmsh 4.14.1 (e.g. `python3 -m pip install --user gmsh==4.14.1`) ----------
export GMSH="${GMSH:-gmsh}"

# --- where meshes and runs go (large; not committed) -------------------------
export WORK_ROOT="${WORK_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/work}"

# --- serial: one process, one thread ------------------------------------------
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
