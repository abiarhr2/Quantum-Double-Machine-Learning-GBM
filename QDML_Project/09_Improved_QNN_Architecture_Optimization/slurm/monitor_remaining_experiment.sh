#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source "${EXP09_VENV:-$HOME/venv_qdml}/bin/activate"
export PYTHONDONTWRITEBYTECODE=1
run=${1:-exp09}
action=${2:-status}
[[ "$action" == status || "$action" == failures ]] || exit 64
exec python -B -m automation09.orchestrator "$action" "$run"
