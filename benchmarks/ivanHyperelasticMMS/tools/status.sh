#!/bin/bash
# Progress of the benchmark: per series, cases done / verified, and the Slurm jobs.
#     tools/status.sh
. "$(cd "$(dirname "$0")" && pwd)/common.sh"
printf "%-9s %-2s %-4s %s\n" method p mesh "N: + verified, x done not verified, . not done"
for m in $METHODS; do for p in 1 2 3; do for mesh in hex tet; do
    line=""
    for N in $(mesh_list $mesh); do
        f="$RUN_ROOT/$m/p$p/$mesh/N$N/run.csv"
        if [ -f "$f" ]; then
            if awk -F, 'NR==2 {exit !($6=="yes")}' "$f"; then line="$line $N+"; else line="$line ${N}x"; fi
        else line="$line $N."; fi
    done
    printf "%-9s %-2s %-4s%s\n" $m $p $mesh "$line"
done; done; done
command -v squeue > /dev/null && squeue -u "$USER" -o "%.10i %.24j %.8T %.10M %.10l %.6m %R"
