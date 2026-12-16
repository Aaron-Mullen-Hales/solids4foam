# Shared by the benchmark scripts (sourced).
BENCH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# The OpenFOAM bashrc does not run under "set -eu": source the environment
# with them off and restore the caller's flags
_bench_flags=$-
set +eu
if [ -f "$BENCH/tools/env.sh" ]; then
    . "$BENCH/tools/env.sh"
else
    . "$BENCH/tools/env.example.sh"
fi
case $_bench_flags in *e*) set -e ;; esac
case $_bench_flags in *u*) set -u ;; esac
unset _bench_flags
: "${WORK_ROOT:=$BENCH/work}"
MESH_ROOT="$WORK_ROOT/meshes"
RUN_ROOT="$WORK_ROOT/runs"

HEX_N="5 10 15 20 25 30 35 40 45"
TET_N="5 10 15 20 25 30 35"
METHODS="compact1 compact2 compact2_fast kexact mls"

mesh_list() { case $1 in hex) echo $HEX_N ;; tet) echo $TET_N ;; esac; }

polymesh_ok() {
    local f d="$1/constant/polyMesh"
    for f in points faces owner neighbour boundary; do
        [ -s "$d/$f" ] || [ -s "$d/$f.gz" ] || return 1
    done
}
polymesh_cells() {
    sed -n 's/.*nCells:[[:space:]]*\([0-9][0-9]*\).*/\1/p' "$1/constant/polyMesh/owner" 2>/dev/null | head -1
}
