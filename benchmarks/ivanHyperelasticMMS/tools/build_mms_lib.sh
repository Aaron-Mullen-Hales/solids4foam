#!/bin/bash
# Build the manufactured-solution library (src/: boundary condition, body
# force, error function object) against the solids4foam build on
# FOAM_USER_LIBBIN, into MMS_LIB_DIR (tools/env.sh).
#     tools/build_mms_lib.sh
set -eu
. "$(cd "$(dirname "$0")" && pwd)/common.sh"
[ -n "${WM_PROJECT_DIR:-}" ] || { echo "source OpenFOAM first (tools/env.sh)" >&2; exit 1; }
ls "$FOAM_USER_LIBBIN"/libsolids4FoamModels.* > /dev/null 2>&1 || {
    echo "no libsolids4FoamModels in FOAM_USER_LIBBIN=$FOAM_USER_LIBBIN: build solids4foam first (./Allwmake)" >&2
    exit 1; }
mkdir -p "$MMS_LIB_DIR" "$WORK_ROOT"
log="$WORK_ROOT/log.build_mms_lib"
(
    cd "$BENCH/src"
    rm -rf lnInclude Make/linux* Make/darwin*
    SOLIDS4FOAM_ROOT="$SOLIDS4FOAM_DIR" FOAM_MODULE_LIBBIN="$MMS_LIB_DIR" wmake libso
) > "$log" 2>&1 || { echo "build failed, see $log" >&2; exit 1; }
ls "$MMS_LIB_DIR"/libneoHookeanManufacturedSolution.*
echo "log: $log"
