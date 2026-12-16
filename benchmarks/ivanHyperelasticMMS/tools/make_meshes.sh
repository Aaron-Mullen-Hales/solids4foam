#!/bin/bash
# Generate the meshes of the benchmark into $WORK_ROOT/meshes/<hex|tet>/N<N>.
#     tools/make_meshes.sh            all: hex N = 5..45, tet N = 5..35 (step 5)
#     tools/make_meshes.sh tet 15     one mesh
# hex: blockMesh, N x N x N cells on the unit cube (mesh/system/blockMeshDict).
# tet: Gmsh, mesh/gmsh/tet-unstructured.geo with dx = 1/N written to 10
#      significant digits ({:.10g}, as for the laptop meshes), then gmshToFoam
#      and createPatch. Every method runs on these same meshes.
# A mesh that exists with the cell count recorded in its "cells" file is kept.
# Writes $WORK_ROOT/meshes/mesh_counts.csv: our count next to the laptop's and
# Ivan's counts, for information (Gmsh counts depend on the Gmsh version).
set -euo pipefail
. "$(cd "$(dirname "$0")" && pwd)/common.sh"
command -v blockMesh > /dev/null || { echo "OpenFOAM not sourced (tools/env.sh)" >&2; exit 1; }

ivan_tet() {
    case $1 in 5) echo 710 ;; 10) echo 4636 ;; 15) echo 15700 ;; 20) echo 36539 ;;
               25) echo 71735 ;; 30) echo 122175 ;; 35) echo 192849 ;; esac
}
laptop() { awk -F, -v m="$1" -v n="$2" '$1==m && $2==n {print $3}' "$BENCH/reference/laptop_mesh_counts.csv"; }

mesh_one() {
    local type=$1 N=$2 dir="$MESH_ROOT/$1/N$2"
    if [ -f "$dir/cells" ] && polymesh_ok "$dir" \
       && [ "$(polymesh_cells "$dir")" = "$(cat "$dir/cells")" ]; then
        echo "keep  $type N$N: $(cat "$dir/cells") cells"; return
    fi
    [ -d "$dir" ] && mv "$dir" "$dir.replaced.$(date +%Y%m%d-%H%M%S)"
    mkdir -p "$dir/constant" "$dir/system"
    cp "$BENCH"/mesh/system/* "$dir/system/"
    cp "$dir/system/controlDict.steady" "$dir/system/controlDict"
    cp "$dir/system/fvSchemes.steady" "$dir/system/fvSchemes"
    cp "$dir/system/fvSolution.segregated" "$dir/system/fvSolution"
    sed -i.bak '/^libs/d' "$dir/system/controlDict" && rm -f "$dir/system/controlDict.bak"
    (
        cd "$dir"
        if [ "$type" = hex ]; then
            sed -i.bak -E "s/(hex \([0-9 ]+\)) \([0-9]+ [0-9]+ [0-9]+\)/\1 ($N $N $N)/" system/blockMeshDict
            rm -f system/blockMeshDict.bak
            grep -q "($N $N $N)" system/blockMeshDict
            echo "blockMesh (hex ... ($N $N $N))" > command.txt
            blockMesh > log.blockMesh 2>&1
        else
            command -v "$GMSH" > /dev/null || { echo "Gmsh not found (GMSH=$GMSH)" >&2; exit 1; }
            # Gmsh tet counts change between versions (4.13.1 gives 709 cells at
            # N = 5, 4.14.1 gives 710): the benchmark uses 4.14.1
            gv=$("$GMSH" --version 2>&1 | tail -1)
            if [ "$gv" != 4.14.1 ] && [ "${ALLOW_GMSH_VERSION:-0}" != 1 ]; then
                echo "Gmsh $gv: the benchmark uses Gmsh 4.14.1 (set ALLOW_GMSH_VERSION=1 to use $gv anyway)" >&2
                exit 1
            fi
            mkdir -p gmsh
            cp "$BENCH/mesh/gmsh/tet-unstructured.geo" gmsh/
            python3 -c "print('// Mesh spacing for the Gmsh meshes\ndx = {:.10g};'.format(1/$N))" > gmsh/meshSpacing.geo
            echo "$GMSH -3 -format msh2 gmsh/tet-unstructured.geo (Gmsh $("$GMSH" --version 2>&1 | tail -1); $(grep dx gmsh/meshSpacing.geo)); gmshToFoam; createPatch -overwrite" > command.txt
            "$GMSH" -3 -format msh2 gmsh/tet-unstructured.geo > log.gmsh 2>&1
            gmshToFoam gmsh/tet-unstructured.msh > log.gmshToFoam 2>&1
            createPatch -overwrite > log.createPatch 2>&1
            rm -f gmsh/tet-unstructured.msh
        fi
        checkMesh -constant > log.checkMesh 2>&1 || true
        awk '/^ *cells:/ {print $2; exit}' log.checkMesh > cells
    )
    echo "made  $type N$N: $(cat "$dir/cells") cells"
}

if [ $# -eq 2 ]; then
    mesh_one "$1" "$2"
else
    for N in $HEX_N; do mesh_one hex "$N"; done
    for N in $TET_N; do mesh_one tet "$N"; done
fi

{
    echo "mesh,N,cells,checkMesh,laptop_cells,ivan_cells,command"
    for type in hex tet; do
        for N in $(mesh_list $type); do
            d="$MESH_ROOT/$type/N$N"; [ -f "$d/cells" ] || continue
            ok=$(grep -q "Mesh OK" "$d/log.checkMesh" && echo OK || echo FAILED)
            iv=$([ $type = hex ] && echo $((N*N*N)) || ivan_tet $N)
            echo "$type,$N,$(cat "$d/cells"),$ok,$(laptop $type $N),$iv,\"$(cat "$d/command.txt")\""
        done
    done
} > "$MESH_ROOT/mesh_counts.csv"
cut -d, -f1-6 "$MESH_ROOT/mesh_counts.csv" | column -s, -t
