#!/usr/bin/env bash
#SBATCH --time=04:00:00
# Prepares a manifest and prints a command for the operator to execute.
set -euo pipefail
phase=${1:?phase required}
run=${2:?run required}
shift 2
mkdir -p logs
python -m experiment09.worker plan "$phase" "$run" "$@"
array=$(python -m experiment09.worker array "$phase" "$run")
cap=${EXP09_ARRAY_CAP:-8}
[[ "$cap" =~ ^[1-9][0-9]*$ ]] || exit 64
printf 'sbatch --array=%s%%%s slurm/job.sh %q %q\n' "$array" "$cap" "$phase" "$run"
