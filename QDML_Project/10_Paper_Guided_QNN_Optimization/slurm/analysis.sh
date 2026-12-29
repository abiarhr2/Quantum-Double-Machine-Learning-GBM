#!/usr/bin/env bash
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
cd "${SLURM_SUBMIT_DIR:?}"
source "${EXP10_VENV:-$HOME/venv_qdml}/bin/activate"
export PYTHONDONTWRITEBYTECODE=1
python -m src.analysis --run "${1:?Experiment 09 run name}"
