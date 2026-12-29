# Does using more radiomic features help?

I ran this follow-up to see whether the 12 radiomic features I selected were enough, or whether the models could benefit from having access to all 1,303. For the MLP, I compared four PCA components from the selected 12, the 12 features directly, and all 1,303 features directly. For the four-qubit QNN, I compared four PCA components built from the selected 12 with four built from all 1,303.

I reused the same patient splits, seeds, and fold-specific model settings from the screening experiment. I fitted preprocessing on the training patients in each fold and evaluated the models on held-out patients. This comparison uses real data only.

## What I found

I averaged the held-out metrics across seeds 1, 42, and 123. Lower log loss and higher AUC indicate better predictions.

| Model and inputs | Subtype log loss | Subtype AUC | Edema log loss | Edema AUC | DML θ |
|---|---:|---:|---:|---:|---:|
| MLP, 4 PCs from 12 | 0.5203 | 0.8193 | **0.3879** | 0.5085 | 0.1316 |
| MLP, 12 features | **0.4808** | **0.8580** | 0.4132 | 0.5057 | 0.2174 |
| MLP, 1,303 features | 0.5599 | 0.8289 | 0.5698 | **0.5395** | 0.1488 |
| QNN, 4 PCs from 12 | 0.5169 | 0.8288 | 0.3921 | 0.5347 | 0.1642 |
| QNN, 4 PCs from 1,303 | 0.5809 | 0.7742 | 0.4107 | 0.4810 | 0.2419 |

Using all 1,303 inputs in the MLP increased log loss for both targets in every seed compared with using the 12 selected features directly. The 12-feature MLP gave me the best subtype results. For edema, the MLP using four PCs from the selected 12 gave me the lowest mean log loss. The full-feature MLP had the highest mean edema AUC, although it was only 0.5395 and its probability predictions had the highest log loss.

For the four-qubit QNN, building the four PCs from all 1,303 features also increased mean log loss and reduced mean AUC for both targets. The mean DML estimate fell from 0.2174 to 0.1488 for the MLP when I switched from 12 to 1,303 raw features. It rose from 0.1642 to 0.2419 for the QNN when I built the PCs from the full set. Every paired 95% bootstrap interval for these changes included zero.

Overall, the selected features gave me better held-out probability predictions in this comparison. I kept the screening settings and training budgets fixed across input sets, so the result applies to those settings.

## Results files

- `model_metrics.csv` gives held-out log loss and AUC for tumor subtype and edema, along with the DML estimate for each model and seed.
- `paired_theta_differences.csv` gives differences in the DML estimate with paired 95% bootstrap intervals.
- `summary.json` contains both sets of results in one file.
