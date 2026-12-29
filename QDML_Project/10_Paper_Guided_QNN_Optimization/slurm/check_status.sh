#!/usr/bin/env bash
#SBATCH --time=04:00:00
set -euo pipefail
python -m src.worker status "${1:?phase}" "${2:?run}"
if [[ -n "${3:-}" ]]; then squeue -r -j "$3" -o '%i %T %M %l %R'; fi
