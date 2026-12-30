# Experiment 10 extension — architecture, augmentation and model interpretation

This is a separate, exploratory study on the same 183-patient cohort. The original
Experiment 10 and the fixed-settings augmentation runs remain the historical
references. Use a new deployment and run name because phase plans bind their code
and data by hash.

## Model search

All neural models use the same four fold-local scaled PCA values, five outer
folds, three inner folds, seeds 1/42/123 and the same Adam update rule. Each
architecture fits a separate model for tumor subtype g and for edema m.
Rank settings within each outer fold by pooled inner-validation log loss,
averaging both targets and three seeds. An extra inner-training stopping
partition sets the training duration. Use the median selected duration per
target for the outer fit.

- MLP: all 18 combinations of 8, 16 and 32 hidden units, ReLU and tanh, and
  L2 alpha 0.1/1/10. The sigmoid output is shared. The L2 coefficient and the
  Adam learning rate are separate hyperparameters.
- QNN: 18 specifications comprising RY, RX and linear-ZZ encoding controls,
  full IQP with six trainable layouts (standard, linear, fixed ring, alternating
  pairs, all-to-all and rotations only), 16- and 32-angle rotation blocks,
  the remaining combinations of full/no-ZZ IQP with standard/linear layout
  and 16/48 angles, and compact ring and pairwise circuits.
- The QNN encodes once. Fix Pauli-Z on wire 0 for every comparison. Inference
  uses analytic expectation values on the PennyLane Lightning simulator.
  This is a hybrid study with classical PCA, Adam and DML.
- Default shared Adam rates: 0.0001, 0.001, 0.003, 0.005, 0.01, 0.02, 0.05,
  0.1. Use --full-rates when creating the first plan to use the 25 Experiment
  10 rates instead. Later phases inherit the first grid.
- The topology and rotation choices are factorial within the specified
  subset. A linear ZZ map changes the input encoding. A linear CNOT chain
  changes the trainable block.

## Gradual augmentation and held-out analysis

1. Screen both architecture families on real-only data. Retain the best
   architecture in each family and outer fold using the approved inner results.
2. For the finalists, search 0/25/50/75/100/150/200 percent augmentation
   on inner training data. Retune Adam learning rate for both and MLP L2
   within the selected width and activation. Choose the best real-only and
   best positive-ratio configurations separately. Evaluate both so the
   real-only arm remains an explicit comparator.
3. Evaluate each architecture group on real training data with its inner
   winning settings. For both finalists and three fixed references (historical
   PCA-MLP architecture, RY-QNN and full IQP-QNN), evaluate all seven ratios
   at settings selected on real training data. Separately evaluate the two
   retuned conditions per family.

For each split and seed, a conditional-Gaussian generator fitted on real
training rows generates a pool at 200 percent. Every smaller ratio takes a
prefix of that pool. Corresponding fits use identical synthetic rows. The
standardization, PCA and angle scaler are fitted on real training patients.
Outer held-out patients are real throughout. Finalization checks synthetic
sample identities for matched comparisons.

Outputs include both held-out log losses, AUC, Brier score, reliability bins,
DML theta and 1,000 paired patient bootstrap draws per seed for the reported
contrasts. The bootstrap reuses fixed held-out predictions. Permutation
importance shuffles each of the original radiomic variables inside the real
outer fold, applies the frozen preprocessing, and reports changes in log loss.
The same permutations are used across model arms. It reflects model reliance.
Correlated features can affect the estimates. Calibration is diagnostic only.

The timings directory records input loading, data generation, each preprocessing
fit step, preprocessing application, setup, training and validation, batch
prediction and diagnostic runtime. Patient inference includes warmed-up
single-patient preprocessing and prediction times with pseudonymous row IDs.
Training times are per fit. Slurm queue time is separate, available through
sacct by job ID. CPU simulator and MLP timings describe the DICO environment.

The default plan is 25,920 screen fits, 20,160 ratio fits and 1,890 outer fits.
The 25-rate option is substantially larger. No augmentation or interpretability
outputs are available until the jobs and finalization finish.

## DICO deployment

From Windows PowerShell:

```powershell
scp "$env:TEMP\exp10_research_dico.tar.gz" 'utilisateur@dico.example.org:~/qdml_exp10_adam/'
ssh utilisateur@dico.example.org
```

On DICO, use the existing shared Experiment 09 source, legacy feature list,
workbook and virtual environment. The archive only adds the research folder.

```bash
cd ~/qdml_exp10_adam/QDML_Project
tar -xzf ../exp10_research_dico.tar.gz
cd 10_Research_Extension
source ~/venv_qdml/bin/activate
export EXP10_VENV="$HOME/venv_qdml"
book="$PWD/../data/GBM_GBS.xlsx"
run=exp10_research

python -m src.research_plan --workbook "$book" --run "$run" --phase screen
python -m src.experiment_planner approve-plan --workbook "$book" --run "$run" --phase screen
bash slurm/submit_phase.sh screen "$run" > submit_screen.sh
# Review the plan size, then run the generated commands.
bash -e submit_screen.sh
```

After all screen tasks have completed, finalize and review the rankings before
approving the stage. The existing phase name 'combine' represents the inner
augmentation-ratio study in this extension.

```bash
python -m src.worker finalize screen "$run"
python -m src.worker approve-results screen "$run"
python -m src.research_plan --workbook "$book" --run "$run" --phase combine
python -m src.experiment_planner approve-plan --workbook "$book" --run "$run" --phase combine
bash slurm/submit_phase.sh combine "$run" > submit_combine.sh
bash -e submit_combine.sh
```

After all ratio-search tasks complete:

```bash
python -m src.worker finalize combine "$run"
python -m src.worker approve-results combine "$run"
python -m src.research_plan --workbook "$book" --run "$run" --phase evaluate
python -m src.experiment_planner approve-plan --workbook "$book" --run "$run" --phase evaluate
bash slurm/submit_phase.sh evaluate "$run" > submit_evaluate.sh
bash -e submit_evaluate.sh
```

When evaluation completes, run python -m src.worker finalize evaluate "$run".
Look in results/exp10_research/evaluate/ for metrics, timing CSVs and six PNG
plots. Slurm uses four-hour allocations, checkpointed Adam and same-task
requeue as in Experiment 10.

## References

- Quantum feature maps: Havlicek et al. (2019), https://doi.org/10.1038/s41586-019-0980-2
- Circuit connections: Sim et al. (2019), https://arxiv.org/abs/1905.10876
- QNN architecture search: Herbst et al. (2024), https://arxiv.org/abs/2403.18579
- Model reliance: Fisher et al. (2019), https://www.jmlr.org/beta/papers/v20/18-760.html
- Calibration: Van Calster et al. (2019), https://doi.org/10.1186/s12916-019-1466-7
