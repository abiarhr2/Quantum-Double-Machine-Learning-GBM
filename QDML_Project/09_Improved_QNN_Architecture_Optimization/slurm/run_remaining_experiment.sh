#!/usr/bin/env bash
# Opt-in launch/resume. Only the operator runs this command on DICO.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source "${EXP09_VENV:-$HOME/venv_qdml}/bin/activate"
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$PWD/logs/matplotlib"
if [[ " ${*} " != *" --dry-run "* ]]; then mkdir -p logs; fi
exec python -B -m automation09.orchestrator start "$@"
