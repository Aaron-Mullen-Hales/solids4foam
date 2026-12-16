#!/bin/bash
# One series: one method at one order p, every mesh one after the other, on
# one core (serial). Meshes run coarse to fine; done cases (run.csv) are
# skipped, so resubmitting a series after a time limit continues where it
# stopped. A case that fails does not stop the series.
#     tools/run_series.sh <method> <p> [mesh types, default "hex tet"] [N list]
#     tools/run_series.sh kexact 1
#     tools/run_series.sh compact1 3 tet
#     tools/run_series.sh mls 2 hex "5 10"      (only these N)
set -u
. "$(cd "$(dirname "$0")" && pwd)/common.sh"
method=$1; p=$2; types=${3:-hex tet}; only=${4:-}
echo "series $method p$p ($types) on $(hostname), job ${SLURM_JOB_ID:-none}, started $(date '+%Y-%m-%d %H:%M:%S')"
fail=0
for mesh in $types; do
    for N in ${only:-$(mesh_list "$mesh")}; do
        "$BENCH/tools/run_one.sh" "$method" "$mesh" "$N" "$p" || fail=$((fail + 1))
    done
done
echo "series $method p$p ($types) finished $(date '+%Y-%m-%d %H:%M:%S'), $fail case(s) with non-zero exit"
