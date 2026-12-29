# Quantum double machine learning for glioma radiomics

This project compares classical and quantum models for the nuisance predictions in double machine learning (DML). The experiments predict tumor subtype and edema from MRI-derived radiomic features, then use out-of-fold predictions to estimate the DML coefficient. The quantum neural networks were simulated.

## Experiment results

| Experiment | Main result | Results files |
|---|---|---|
| **07 · QNN with PCA** | In the seed-42 PCA screen, the four-component QNN had the lowest combined validation log loss (0.472). The final bootstrap summary recorded 1,000 valid iterations. | [Final report](QDML_Project/07_QNN_PCA_Optimization/results/final_report/PCA_QNN_FINAL_REPORT.md), [summary CSV](QDML_Project/07_QNN_PCA_Optimization/results/final_report/PCA_QNN_FINAL_SUMMARY.csv), [bootstrap CSV](QDML_Project/07_QNN_PCA_Optimization/results/final_report/PCA_QNN_BOOTSTRAP_RESULTS.csv) |
| **09 · QNN tuning** | In the Phase A learning-rate comparison, 0.05 had the lowest mean combined validation log loss (0.5277) among the six rates tested. | [Experiment guide](QDML_Project/09_Improved_QNN_Architecture_Optimization/README.md), [results CSV](QDML_Project/09_Improved_QNN_Architecture_Optimization/EXPERIMENT_09_RESULTS_SUMMARY.csv) |
| **10 · Architecture screening** | The selected MLP and QNN averaged 0.4450 and 0.4516 in combined inner-validation log loss. The IQP-inspired encoding without pairwise ZZ gates was selected for the QNN in all five folds. | [Screening winners](QDML_Project/10_Paper_Guided_QNN_Optimization/reports/exp10_research_screen_winners.json) |
| **10 · Synthetic augmentation** | With augmentation selected separately in each fold, mean held-out combined log loss moved from 0.45410 to 0.45349 for the MLP and from 0.45451 to 0.45833 for the QNN. All six paired 95% bootstrap intervals for the change in the DML estimate included zero. | [Ratio search](QDML_Project/10_Paper_Guided_QNN_Optimization/reports/exp10_research_augmentation_search.md), [held-out write-up](QDML_Project/10_Paper_Guided_QNN_Optimization/reports/exp10_research_augmentation_evaluation.md), [metrics CSV](QDML_Project/10_Paper_Guided_QNN_Optimization/reports/exp10_augmentation_model_metrics.csv), [paired comparisons](QDML_Project/10_Paper_Guided_QNN_Optimization/reports/exp10_augmentation_paired_differences.csv), [selected settings](QDML_Project/10_Paper_Guided_QNN_Optimization/reports/exp10_augmentation_selected_settings.csv) |
| **10 · 1,303-feature comparison** | The MLP using the 12 selected features had the best held-out subtype log loss (0.4808) and AUC (0.8580). Using the full feature set increased log loss for both targets in the raw-feature MLP and in the QNN using four PCA components. | [Results and interpretation](QDML_Project/10_Paper_Guided_QNN_Optimization/feature_comparison/results/README.md), [metrics CSV](QDML_Project/10_Paper_Guided_QNN_Optimization/feature_comparison/results/model_metrics.csv), [paired DML comparisons](QDML_Project/10_Paper_Guided_QNN_Optimization/feature_comparison/results/paired_theta_differences.csv) |

In the separate **fixed-settings ratio sweep within Experiment 10**, the lowest observed mean held-out combined log loss was at **0%** augmentation for the MLP (0.45410) and **50%** for the QNN (0.45028). Combined log loss averages the tumor subtype and edema log losses. [Full evaluation summary](QDML_Project/10_Paper_Guided_QNN_Optimization/reports/exp10_augmentation_summary.json)

### Held-out results by augmentation percentage

The fixed-settings sweep used the same model settings across percentages and evaluated both models on real outer test patients. The percentage is the number of synthetic training patients relative to the number of real training patients. All values are means across seeds 1, 42, and 123. Lower log loss is better.

| Augmentation | MLP subtype loss | MLP edema loss | MLP combined loss | MLP DML θ̂ | QNN subtype loss | QNN edema loss | QNN combined loss | QNN DML θ̂ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0% | 0.520269 | 0.387932 | **0.454101** | 0.131618 | 0.516934 | 0.392091 | 0.454512 | 0.164249 |
| 25% | 0.528518 | 0.387755 | 0.458137 | 0.134824 | 0.520239 | 0.395100 | 0.457670 | 0.169143 |
| 50% | 0.525468 | 0.390783 | 0.458125 | 0.133339 | 0.505893 | 0.394667 | **0.450280** | 0.164967 |
| 75% | 0.528568 | 0.390889 | 0.459729 | 0.130457 | 0.510629 | 0.397543 | 0.454086 | 0.157224 |
| 100% | 0.528199 | 0.388419 | 0.458309 | 0.134998 | 0.504972 | 0.399753 | 0.452363 | 0.166855 |
| 150% | 0.531070 | 0.391327 | 0.461199 | 0.136439 | 0.513913 | 0.404358 | 0.459136 | 0.167757 |
| 200% | 0.538239 | 0.390948 | 0.464594 | 0.138808 | 0.512935 | 0.401290 | 0.457112 | 0.160732 |

[Per-seed metrics](QDML_Project/10_Paper_Guided_QNN_Optimization/reports/exp10_augmentation_model_metrics.csv) · [Paired DML comparisons](QDML_Project/10_Paper_Guided_QNN_Optimization/reports/exp10_augmentation_paired_differences.csv)

### Training and prediction times on DICO

These timings cover the held-out evaluation of the real-only and fold-specific selected augmentation settings. Each condition has 30 fits across five folds, three seeds, and two prediction targets. Summed training time excludes Slurm queue time, data loading, preprocessing, and setup. Prediction time is one model call for an already-preprocessed patient.

| Model | Training condition | Median training per fit | Summed training across 30 fits | Median prediction per patient |
|---|---|---:|---:|---:|
| MLP | Real only | 25.2 ms | 1.39 s | 4.83 µs |
| MLP | Selected augmentation | 22.5 ms | 1.35 s | 4.82 µs |
| Simulated QNN | Real only | 40.27 s | 20 min 37 s | 2.77 ms |
| Simulated QNN | Selected augmentation | 77.21 s | 38 min 2 s | 2.71 ms |

For implementation and execution details, see the [Experiment 10 runbook](QDML_Project/10_Paper_Guided_QNN_Optimization/README.md) and the [feature-comparison runbook](QDML_Project/10_Paper_Guided_QNN_Optimization/feature_comparison/README.md).
