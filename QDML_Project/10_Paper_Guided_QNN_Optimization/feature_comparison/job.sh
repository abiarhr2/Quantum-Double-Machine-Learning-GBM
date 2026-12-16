#!/usr/bin/env bash
#SBATCH --job-name=exp10-features
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/exp10-features-%j.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the Experiment 10 directory}"
source "${EXP10_VENV:-$HOME/venv_qdml}/bin/activate"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
if [[ ${1:-} == finalize ]]; then
    python -m feature_comparison.run finalize
else
    python -m feature_comparison.run fit --task "${SLURM_ARRAY_TASK_ID:?Array submission required}"
fi
