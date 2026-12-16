# Radiomic input comparison

This real-data follow-up reads the finalized `exp10_research` screening plan and
summary. It uses the same patients, outer folds, model seeds, and targets.
Each fold reuses its screened MLP and QNN settings and target-specific epoch
budgets. The comparison estimates the effect of changing the inputs with those
settings fixed. No augmentation is used.

| Model | Inputs |
|---|---|
| MLP | 4 PCA components from the 12 selected features |
| MLP | 12 selected features directly |
| MLP | All 1,303 radiomic features directly |
| QNN | 4 PCA components from the 12 selected features |
| QNN | 4 PCA components from all 1,303 radiomic features |

Preprocessing is fitted separately on each outer training split. The full
workbook supplies the radiomic columns, excluding six metadata and clinical
fields. QNN arms retain four qubits. All arms use the same held-out patients.

Copy this directory into `10_Research_Extension` on DICO alongside `src`.
From that deployment, run `bash feature_comparison/submit.sh` once. It submits
150 fits with at most eight running concurrently and queues finalization behind
the array. Completed fits are reused if the same array needs to be resubmitted.

Results go to `results/exp10_feature_comparison/`. The metrics CSV has held-out
log loss, AUC, and DML theta per model and seed. The contrasts CSV reports
paired conditional percentile intervals for theta differences from 1,000
patient draws per seed.
