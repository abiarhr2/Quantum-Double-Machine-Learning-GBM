#!/usr/bin/env bash
#SBATCH --job-name=qnn_pca_boot
#SBATCH --array=0-19%8
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@180
#SBATCH --output=logs/boot_%A_%a.out
#SBATCH --error=logs/boot_%A_%a.err
set -euo pipefail
cd "${ROOT:-$SLURM_SUBMIT_DIR}"
source "${VENV:-$HOME/venv_qdml}/bin/activate"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
start=$((SLURM_ARRAY_TASK_ID * 50))
end=$((start + 50))
on_timeout() {
  trap '' USR1
  kill -TERM "$child" 2>/dev/null || true
  wait "$child" 2>/dev/null || true
  scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
  exit 0
}
python -u "${BOOTSTRAP_SCRIPT:-bootstrap_qnn_pca.py}" --start "$start" --end "$end" --skip-original --no-compare &
child=$!
trap on_timeout USR1
wait "$child"

