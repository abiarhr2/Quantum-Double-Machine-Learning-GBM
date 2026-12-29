# Experiment 09 results template

Record the run name, dataset fingerprint, dependency versions, outer split seed and manifest fingerprints. Populate the following sections from finalized reports.

| Phase | Candidate count by outer fold | Mean internal LL_g | Mean internal LL_m | Combined loss | Seed SD | Best epochs | Stop rates | Gradient diagnostics | Runtime |
|---|---:|---:|---:|---:|---:|---|---|---|---|
| A | | | | | | | | | |
| B | | | | | | | | | |
| C | | | | | | | | | |
| D1 | | | | | | | | | |
| D2 | | | | | | | | | |

| Model | External LL_g | External LL_m | Combined loss | θ | Nominal 95% interval | Seed SD of θ |
|---|---:|---:|---:|---:|---|---:|
| Fixed historical 4-qubit PCA-QNN | | | | | | |
| Optimized PCA-QNN, nested procedure | | | | | | |
| Optimized PCA-QNN, frozen protocol | | | | | | |
| Historical 12-qubit QNN | | | | | | |
| Historical classical MLP | | | | | | |

| Conditional contrast | Requested draws | Accepted common draws | Mean paired difference | 95% percentile interval |
|---|---:|---:|---:|---|
| Optimized PCA-QNN minus classical MLP | | | | |
| Optimized PCA-QNN minus historical PCA-QNN | | | | |
| Optimized PCA-QNN minus 12-qubit QNN | | | | |

Discuss g and m separately, describe gradient diagnostics without extrapolating to barren plateaus, and distinguish fixed-configuration bootstrap from generalization of the nested selection procedure. Record structural rejections, task failures, measured DICO CPU/memory and unresolved validation limits.
