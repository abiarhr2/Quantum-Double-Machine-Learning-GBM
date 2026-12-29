#!/usr/bin/env bash
#SBATCH --time=04:00:00
# Prints an operator command. It does not submit any job.
set -euo pipefail
phase=${1:?}
run=${2:?}
mkdir -p logs
array=$(python -m src.worker array "$phase" "$run")
cap=${EXP10_ARRAY_CAP:-8}
batch=${EXP10_ARRAY_BATCH:-500}
[[ "$cap" =~ ^[1-9][0-9]*$ && "$batch" =~ ^[1-9][0-9]*$ && "$array" =~ ^0-([0-9]+)$ ]] || exit 64
last=${BASH_REMATCH[1]}
for ((offset=0; offset<=last; offset+=batch)); do
    end=$((last - offset))
    if (( end >= batch )); then end=$((batch - 1)); fi
    if (( offset == 0 )); then
        printf 'exp10_job=$(sbatch --parsable --array=0-%s%%%s slurm/job.sh %q %q %s)\n' \
            "$end" "$cap" "$phase" "$run" "$offset"
    else
        printf 'exp10_job=$(sbatch --parsable --dependency=afterany:${exp10_job%%%%;*} --array=0-%s%%%s slurm/job.sh %q %q %s)\n' \
            "$end" "$cap" "$phase" "$run" "$offset"
    fi
done
