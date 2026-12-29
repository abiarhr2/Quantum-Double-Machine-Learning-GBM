#!/usr/bin/env bash
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --signal=B:USR1@300
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --job-name=e09-remaining
set -euo pipefail
phase=${1:?phase required}
run=${2:?run required}
cd "${SLURM_SUBMIT_DIR:?Submit from the Experiment 09 root}"
task=${SLURM_ARRAY_TASK_ID:?Must be submitted as an array}
mode=${EXP09_CONTINUATION:-requeue}
[[ "$mode" == requeue || "$mode" == external ]] || exit 64
source "${EXP09_VENV:-$HOME/venv_qdml}/bin/activate"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$PWD/logs/matplotlib"
python -B -m automation09.pipeline work "$phase" "$run" --task "$task" &
child=$!
interrupted=0
trap 'interrupted=1; kill -USR1 "$child" 2>/dev/null || true' USR1
trap 'interrupted=1; kill -TERM "$child" 2>/dev/null || true' TERM INT
while true; do
    interrupted=0
    rc=0
    wait "$child" || rc=$?
    if (( interrupted && rc >= 128 )); then continue; fi
    break
done
if (( rc == 75 )) && [[ "$mode" == requeue ]]; then
    exec bash slurm/remaining_continue.sh "$phase" "$run" "$task"
fi
exit "$rc"
