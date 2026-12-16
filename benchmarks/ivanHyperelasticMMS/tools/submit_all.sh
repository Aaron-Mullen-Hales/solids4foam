#!/bin/bash
# Submit the benchmark to Slurm: one job per series (method, p), each job on
# one core running every mesh of that series in turn (tools/run_series.sh).
#     tools/submit_all.sh [options]
#   --dry-run             print the sbatch commands only
#   --smoke               one short job: every method and p on hex N5 and tet N5
#   --split               one job per (method, p, mesh type) instead of per
#                         (method, p): 24 jobs instead of 12, still one core each
#   --methods "m1 m2"     subset of: compact1 compact2 kexact mls
#   --orders "1 2"        subset of p
#   --types "hex"         mesh types in each job (default "hex tet")
#   --max-n 20            only meshes with N <= 20 (reduced matrix: N = 5, 10, 15, 20)
#   --time HH:MM:SS       time limit of each job (default 72:00:00)
#   --sbatch "..."        extra sbatch options, e.g. "--partition=long --account=xyz"
# Memory per job (--mem) is from the table below (largest mesh of the series,
# with margin); raise it for a series that is killed for memory, resubmit it,
# and the series continues from the first case without run.csv.
set -eu
. "$(cd "$(dirname "$0")" && pwd)/common.sh"
dry=0; smoke=0; split=0; methods=$METHODS; orders="1 2 3"; types="hex tet"
tlimit=72:00:00; extra=""; maxn=""
while [ $# -gt 0 ]; do
    case $1 in
        --dry-run) dry=1 ;; --smoke) smoke=1 ;; --split) split=1 ;;
        --methods) methods=$2; shift ;; --orders) orders=$2; shift ;;
        --types) types=$2; shift ;; --max-n) maxn=$2; shift ;; --time) tlimit=$2; shift ;; --sbatch) extra=$2; shift ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac; shift
done
mem_for() {   # method p -> --mem (GB); the laptop peaks were up to ~6 GB at hex N45 p = 3
    case $2 in 1) echo 8G ;; 2) echo 16G ;; 3) echo 32G ;; esac
}
nlist() {   # mesh types -> N list argument of run_series.sh ("" = every N)
    [ -z "$maxn" ] && return
    local out="" N
    for N in $HEX_N; do [ "$N" -le "$maxn" ] && out="$out $N"; done
    echo "${out# }"
}
mkdir -p "$BENCH/slurm/logs"
cd "$BENCH"
sub() {   # name mem time args...
    local name=$1 mem=$2 t=$3; shift 3
    local cmd="sbatch --job-name=$name --mem=$mem --time=$t $extra slurm/series.sbatch $*"
    echo "$cmd"
    [ $dry = 1 ] || eval "$cmd"
}
if [ $smoke = 1 ]; then
    cat > "$BENCH/slurm/smoke.sh" <<SMOKE
#!/bin/bash
for m in $methods; do for p in $orders; do
    bash tools/run_series.sh \$m \$p "hex tet" 5
done; done
SMOKE
    cmd="sbatch --job-name=ivanMMS-smoke --mem=4G --time=02:00:00 --ntasks=1 --cpus-per-task=1 --output=slurm/logs/%x-%j.out $extra slurm/smoke.sh"
    echo "$cmd"; [ $dry = 1 ] || eval "$cmd"
    exit 0
fi
for m in $methods; do
    for p in $orders; do
        if [ $split = 1 ]; then
            for t in $types; do sub "mms-$m-p$p-$t" "$(mem_for $m $p)" "$tlimit" "$m" "$p" "$t" ${maxn:+"\"$(nlist)\""}; done
        else
            sub "mms-$m-p$p" "$(mem_for $m $p)" "$tlimit" "$m" "$p" "\"$types\"" ${maxn:+"\"$(nlist)\""}
        fi
    done
done
