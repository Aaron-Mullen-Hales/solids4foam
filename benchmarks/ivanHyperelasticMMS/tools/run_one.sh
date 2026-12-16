#!/bin/bash
# Run one case of the benchmark, serial (one process, one thread, no MPI).
#     tools/run_one.sh <method> <hex|tet> <N> <p>
#   method: compact1 | compact2 | kexact | mls        p: 1 | 2 | 3
# Case: $WORK_ROOT/runs/<method>/p<p>/<mesh>/N<N>; a case with run.csv is done
# and skipped. The case is the template (case/) plus methods/<method>/
# (solidProperties with polynomialOrder p, fvSolution) and the mesh from
# tools/make_meshes.sh. Nothing else changes between methods, meshes or orders.
# Exit code: that of solids4Foam (0 = finished), 3 = no mesh, 2 = bad arguments.
set -u
. "$(cd "$(dirname "$0")" && pwd)/common.sh"
method=$1; mesh=$2; N=$3; p=$4
[ -d "$BENCH/methods/$method" ] || { echo "no methods/$method (known: $METHODS)" >&2; exit 2; }
case "$mesh" in hex|tet) ;; *) echo "mesh must be hex or tet" >&2; exit 2 ;; esac
case "$p" in 1|2|3) ;; *) echo "p must be 1, 2 or 3" >&2; exit 2 ;; esac

meshDir="$MESH_ROOT/$mesh/N$N"
polymesh_ok "$meshDir" || { echo "no mesh $meshDir: run tools/make_meshes.sh" >&2; exit 3; }
dir="$RUN_ROOT/$method/p$p/$mesh/N$N"
if [ -f "$dir/run.csv" ]; then echo "skip (done): $dir"; exit 0; fi
command -v solids4Foam > /dev/null || { echo "solids4Foam not on PATH (tools/env.sh)" >&2; exit 4; }
ls "$MMS_LIB_DIR"/libneoHookeanManufacturedSolution.* > /dev/null 2>&1 || {
    echo "no libneoHookeanManufacturedSolution in $MMS_LIB_DIR: run tools/build_mms_lib.sh" >&2; exit 4; }
export LD_LIBRARY_PATH="$MMS_LIB_DIR:${LD_LIBRARY_PATH:-}"
export DYLD_LIBRARY_PATH="$MMS_LIB_DIR:${DYLD_LIBRARY_PATH:-}"
export FOAM_LD_LIBRARY_PATH="$MMS_LIB_DIR:${FOAM_LD_LIBRARY_PATH:-}"

# A case without run.csv was interrupted (job time limit, node failure): keep it aside
[ -d "$dir" ] && mv "$dir" "$dir.incomplete.$(date +%Y%m%d-%H%M%S)"
mkdir -p "$dir/constant" "$dir/system"
cp -R "$BENCH/case/0" "$dir/"
cp "$BENCH"/case/constant/* "$dir/constant/"
cp "$BENCH"/case/system/* "$dir/system/"
sed "s/POLYNOMIAL_ORDER/$p/" "$BENCH/methods/$method/solidProperties" > "$dir/constant/solidProperties"
cp "$BENCH/methods/$method/fvSolution" "$dir/system/fvSolution"
cp -R "$meshDir/constant/polyMesh" "$dir/constant/"
grep -q "polynomialOrder *$p;" "$dir/constant/solidProperties" || { echo "polynomialOrder not set" >&2; exit 2; }
# PREDICTOR=no|yes overrides the method's "predictor" entry (the upstream
# k-exact/MLS dictionaries and compact2_fast use yes; compact1 does not support
# it, and compact2 keeps no as in the first runs),
# e.g. to compare every method with the same solver settings
if [ -n "${PREDICTOR:-}" ]; then
    sed -i.bak -E "s/^( *predictor +)(yes|no);/\1$PREDICTOR;/" "$dir/constant/solidProperties"
    rm -f "$dir/constant/solidProperties.bak"
    grep -qE "^ *predictor +$PREDICTOR;" "$dir/constant/solidProperties" || { echo "predictor not set" >&2; exit 2; }
fi

cpu=$( (lscpu 2>/dev/null | sed -n 's/^Model name: *//p'; sysctl -n machdep.cpu.brand_string 2>/dev/null) | head -1)
rev=$(git -C "$SOLIDS4FOAM_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)
mods=$(git -C "$SOLIDS4FOAM_DIR" status --porcelain --untracked-files=no 2>/dev/null | wc -l | tr -d ' ')
{
    echo "method=$method mesh=$mesh N=$N p=$p cells=$(polymesh_cells "$meshDir")"
    echo "solver: $SOLIDS4FOAM_DIR @ $rev ($mods modified tracked files); $(command -v solids4Foam)"
    echo "OpenFOAM: ${WM_PROJECT_VERSION:-?}; PETSc: ${PETSC_DIR:-?} ${PETSC_ARCH:-}"
    echo "library: $MMS_LIB_DIR"
    echo "mesh: $meshDir"
    echo "predictor: $(sed -n -E 's/^ *predictor +(yes|no);.*/\1/p' "$dir/constant/solidProperties")${PREDICTOR:+ (PREDICTOR=$PREDICTOR override)}"
    echo "host: $(hostname); cpu: ${cpu:-?}; slurm job: ${SLURM_JOB_ID:-none} (cpus ${SLURM_CPUS_PER_TASK:-?}, mem ${SLURM_MEM_PER_NODE:-?} MB)"
    echo "threads: OMP_NUM_THREADS=${OMP_NUM_THREADS:-unset} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-unset} MKL_NUM_THREADS=${MKL_NUM_THREADS:-unset}"
    echo "command: solids4Foam   (serial: no mpirun, no decomposePar)"
    echo "started: $(date '+%Y-%m-%d %H:%M:%S')"
} > "$dir/command.txt"

cd "$dir" || exit 4
start=$(date +%s)
if [ "$(uname)" = Linux ] && /usr/bin/time -v true > /dev/null 2>&1; then
    /usr/bin/time -v -o time.txt solids4Foam > log.solids4Foam 2>&1; rc=$?
    peak=$(sed -n 's/.*Maximum resident set size (kbytes): *//p' time.txt)
else
    # no GNU time (macOS: /usr/bin/time would also drop DYLD_LIBRARY_PATH):
    # sample the resident set size every 2 s
    solids4Foam > log.solids4Foam 2>&1 &
    spid=$!; peak=0
    while kill -0 $spid 2> /dev/null; do
        r=$(ps -o rss= -p $spid 2> /dev/null | tr -d ' ')
        [ -n "$r" ] && [ "$r" -gt "$peak" ] && peak=$r
        sleep 2
    done
    wait $spid; rc=$?
fi
end=$(date +%s)
echo "finished: $(date '+%Y-%m-%d %H:%M:%S') exit=$rc wall=$((end - start)) s peak_rss_kB=${peak:-?}" >> command.txt
python3 "$BENCH/tools/parse_run.py" "$dir" "$method" "$mesh" "$N" "$p" "$rc" "$((end - start))" "${peak:-}"
exit $rc
