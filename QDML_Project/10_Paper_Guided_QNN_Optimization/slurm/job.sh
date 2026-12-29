#!/usr/bin/env bash
#SBATCH --job-name=exp10
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --signal=B:USR1@300
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/exp10_%A_%a.out
#SBATCH --error=logs/exp10_%A_%a.err
set -euo pipefail
phase=${1:?phase required}
run=${2:?run required}
cd "${SLURM_SUBMIT_DIR:?Submit from Experiment 10}"
source "${EXP10_VENV:-$HOME/venv_qdml}/bin/activate"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MPLCONFIGDIR="$PWD/logs/matplotlib"
export PYTHONDONTWRITEBYTECODE=1
task=${SLURM_ARRAY_TASK_ID:?Array submission required}
offset=${3:-0}
[[ "$task" =~ ^[0-9]+$ && "$offset" =~ ^[0-9]+$ ]] || exit 64
task=$((10#$task + 10#$offset))
python -m src.worker work "$phase" "$run" --task "$task" &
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
if (( rc == 75 )); then
    exec python -m src.worker continue "$phase" "$run" --task "$task"
fi
exit "$rc"
