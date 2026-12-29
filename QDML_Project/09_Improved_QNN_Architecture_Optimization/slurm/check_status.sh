#!/usr/bin/env bash
#SBATCH --time=04:00:00
set -euo pipefail
python -m experiment09.worker status "${1:?phase required}" "${2:?run required}"
if [[ -n "${3:-}" ]]; then
    squeue -r -j "$3" -o '%i %T %M %l %R'
fi
