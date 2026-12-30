# Experiment 08 — Augmentation of the Experiment 07 PCA-QNN

This experiment tests whether synthetic training rows improve the four-qubit PCA-QNN selected in Experiment 07. The baseline and augmented fits use the same circuit: four principal components, one RY encoding, three strongly entangling layers, and 120 full-batch Adam steps at a learning rate of 0.05. Initial weights use the same seed and scale as Experiment 07.

Within each training fold, median imputation, standardization, four-component PCA and angular scaling are fitted on real training patients. The same fitted transforms are applied to synthetic rows and held-out patients. The generator samples the joint edema and tumor-subtype labels and generates radiomics using a conditional Gaussian with shared shrinkage covariance. It is fitted on real training patients only.

The selection uses five folds with seed 42. The six executable ratios are 25%, 50%, 75%, 100%, 150% and 200%. A ratio qualifies if its mean fold tumor log loss is lower than baseline and its mean fold edema log loss is no higher. If no ratio qualifies, the pipeline retains the baseline. The SEQ interface remains reserved pending a precise method specification.

The follow-up bootstrap uses 1,000 paired patient resamples, grouped cross-fitting and fixed selected settings. The baseline and augmentation are refitted on each draw, and only real held-out patients enter the score. The percentile intervals hold ratio selection fixed. The selection scores reuse the folds that rank the ratios and can be optimistic.

The legacy Experiment 05 script is read only for the ordered radiomic column names. The workbook and labels are shared across experiments. Set QNN_AUG_ORIGINAL or QNN_AUG_WORKBOOK if the files are outside the standard project layout.

## DICO

Upload the archive from Windows PowerShell.

```powershell
scp "$env:TEMP\exp08_pca07_dico.tar.gz" 'utilisateur@dico.example.org:~/qdml_exp10_adam/'
ssh utilisateur@dico.example.org
```

On DICO, extract into the existing project tree and submit the stages in order.

```bash
(
  set -e
  cd ~/qdml_exp10_adam/QDML_Project
  tar -xzf ../exp08_pca07_dico.tar.gz
  cd 08_QNN_PCA_Data_Augmentation
  source ~/venv_qdml/bin/activate
  mkdir -p logs
  run=pca07_aug
  select_job=$(sbatch --parsable job_select_augmentation.sh --run "$run")
  boot_job=$(sbatch --parsable --dependency="afterok:${select_job%%;*}" job_bootstrap_augmentation.sh --run "$run")
  report_job=$(sbatch --parsable --dependency="afterok:${boot_job%%;*}" job_compare_augmentation.sh --run "$run")
  printf 'Selection %s\nBootstrap %s\nReport %s\n' "$select_job" "$boot_job" "$report_job"
)
```

Each training allocation requests four hours. The workers preserve completed validation folds or bootstrap iterations and requeue on a wall-time signal. A partially completed fold or iteration restarts. Results are written to `results/pca07_aug/`. The job chain starts the bootstrap only after selection succeeds, and starts the report only after the complete bootstrap succeeds.
