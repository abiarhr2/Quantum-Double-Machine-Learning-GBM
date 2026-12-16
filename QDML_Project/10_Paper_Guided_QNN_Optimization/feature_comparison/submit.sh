#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source "${EXP10_VENV:-$HOME/venv_qdml}/bin/activate"
mkdir -p logs
count=$(python -m feature_comparison.run count)
fit_job=$(sbatch --parsable --array="0-$((count - 1))%8" feature_comparison/job.sh)
fit_job=${fit_job%%;*}
printf 'Submitted %s fits as array %s\n' "$count" "$fit_job"
printf 'Finalization job: '
sbatch --parsable --dependency="afterok:$fit_job" feature_comparison/job.sh finalize
