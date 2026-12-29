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
#SBATCH --job-name=exp09-select
set -euo pipefail
case "${1:-}" in
    phase_a|phase_b|phase_c|phase_d1|phase_d2) ;;
    *) exit 64 ;;
esac
exec bash "${SLURM_SUBMIT_DIR:?}/slurm/job.sh" "$@"
