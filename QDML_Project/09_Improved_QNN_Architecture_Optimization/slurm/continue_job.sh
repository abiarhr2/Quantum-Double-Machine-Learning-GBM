#!/usr/bin/env bash
#SBATCH --time=04:00:00
set -euo pipefail
if [[ "${1:-}" == --external ]]; then
    shift
    exec python -m experiment09.controller "$@"
fi
exec python -m experiment09.worker continue "${1:?}" "${2:?}" --task "${3:?}"
