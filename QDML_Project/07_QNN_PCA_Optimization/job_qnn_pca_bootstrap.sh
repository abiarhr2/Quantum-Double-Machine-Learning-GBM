#!/bin/bash
#SBATCH --job-name=qnn_pca_boot
#SBATCH --array=0-199%8
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@180
#SBATCH --output=logs/pca_boot_%A_%a.out
#SBATCH --error=logs/pca_boot_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source "${VENV:-$HOME/venv_qdml}/bin/activate"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
start=$((SLURM_ARRAY_TASK_ID * 5))
end=$((start + 5))

requeue() {
    trap '' USR1
    kill -TERM "$child" 2>/dev/null || true
    wait "$child" 2>/dev/null || true
    scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    exit 0
}

python -u bootstrap_qnn_pca.py --start "$start" --end "$end" --skip-original --no-compare &
child=$!
trap requeue USR1
wait "$child"
