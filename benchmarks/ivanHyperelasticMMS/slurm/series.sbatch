#!/bin/bash
# One series of the benchmark as one Slurm job on ONE core:
#     sbatch [--mem=.. --time=.. --partition=..] slurm/series.sbatch <method> <p> [mesh types] [N list]
# Usually submitted by tools/submit_all.sh, which sets the job name, memory and
# time. Serial: one task, one CPU, no MPI. Edit the partition / account lines
# for the cluster (or pass them to sbatch / submit_all.sh).
#SBATCH --job-name=ivanMMS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=72:00:00
#SBATCH --output=slurm/logs/%x-%j.out
##SBATCH --partition=CHANGE_ME
##SBATCH --account=CHANGE_ME
set -u
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
bash tools/run_series.sh "$@"
