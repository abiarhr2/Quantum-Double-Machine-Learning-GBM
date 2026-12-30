# QNN with PCA and DML bootstrap

Experiment 07 evaluates PCA as a way to reduce the number of inputs and qubits in the QNN nuisance models. The archived DICO run compared 4, 6, 8, and 12 PCA components at a fixed depth of three layers using seed 42. The four-component model had the lowest combined validation log loss in that screen. The final bootstrap recorded 1,000 valid iterations.

[Final report](results/final_report/PCA_QNN_FINAL_REPORT.md) · [Summary CSV](results/final_report/PCA_QNN_FINAL_SUMMARY.csv) · [Bootstrap CSV](results/final_report/PCA_QNN_BOOTSTRAP_RESULTS.csv)

## Scripts

| Script | Purpose |
|---|---|
| [select_qnn_pca.py](select_qnn_pca.py) | Evaluates configurations and writes the ranking and selected configuration. Its default grid tests 4, 6, and 8 components with 1, 2, and 3 layers. |
| [bootstrap_qnn_pca.py](bootstrap_qnn_pca.py) | Loads the selected configuration and saves one JSON file per bootstrap iteration. |
| [compare_qnn_pca.py](compare_qnn_pca.py) | Reads the saved bootstrap iterations and writes the comparison outputs. |
| [common.py](common.py) | Contains data loading, cross-fitting, resampling, and output helpers. |
| [generate_final_report.py](generate_final_report.py) | Checks saved records and regenerates the final report, tables, and figures. |

## Run the experiment

From this directory, run the selection and bootstrap scripts in order.

```bash
python select_qnn_pca.py --seeds 42
python bootstrap_qnn_pca.py --start 0 --end 1000
```

The bootstrap reads `results/selection/selected.json` and writes iteration files to `results/bootstrap/`. It uses the selected configuration for every iteration. The `--start` and `--end` options select a range of iterations. The `--check-only` option checks completion.

## Regenerate the archived report

Regeneration uses the saved selection files and bootstrap records, including their identity and iteration JSON files. It writes the report to `results/final_report/`.

```powershell
python -m pip install "numpy>=1.22" "Pillow>=10.1"
python generate_final_report.py
```

The generated summary records valid estimates, missing iterations, and audit errors. Regeneration reads the saved results and checks the resampling hashes.
