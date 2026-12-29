# Experiment 10 — Paper-guided QNN optimization

Stage A extracts saved Experiment 09 evidence and assesses what can be identified from its adaptive search. Stage B provides optional controlled candidates and an execution framework. The current scientific state is INSUFFICIENT_RESULTS because the local Experiment 09 results directory contains only placeholders.

## Single-stage encoding policy

Every new Experiment 10 QNN encodes the four PCA components once, before its trainable layers. The default is RY AngleEmbedding. Controlled RX and IQP-inspired alternatives also have one initial encoding block. Re-uploading is absent from the candidate schema and circuit execution path. The mapping loader rejects old configurations requesting re-uploading and accepts a legacy false flag only to remove that obsolete field.

For this 183-patient cohort, single encoding is a conservative architectural choice intended to limit unnecessary expressivity and potential overfitting. Whether re-uploading improves validation or causes any generalization problem remains an empirical question. Stage A continues parsing Experiment 09 D1 and reports its paired validation differences.

The inherited Experiment 10 control and its Experiment 09 comparator are the best validated **single-encoding** configurations within each outer training partition. If the overall Experiment 09 winner uses re-uploading, it is retained in the analysis but is ineligible for new Experiment 10 fits. The planner never silently changes its flag or borrows its epoch budget for a different architecture.

The [experimental flowchart](reports/EXPERIMENT_FLOWCHART.md) shows this boundary. Existing Experiment 09 source, jobs and results are read only. Depth and progressive training findings remain available to justify later controlled extensions.

## Read and analyze Experiment 09

Run from this directory, with the dependencies installed in your environment.

```bash
python -m src.analysis --source ../09_Improved_QNN_Architecture_Optimization --run exp09
python -m src.experiment_planner research-plan --analysis results/stage_a/exp09/analysis.json
python -m unittest discover -s tests -v
```

Pass --workbook /path/to/GBM_GBS.xlsx to the analysis if the manifest records a remote path. Its loaded data hash must match. Source09 results, code and checkpoints are read only. The parser verifies file checksums, unit identities, data hashes and split boundaries. The same completed fit can legitimately appear in different phases because Experiment 09 reuses controls. Duplicated IDs within a phase, except a distinct frozen evaluation role, are discrepancies. Failures, missing units and partial checkpoints are exported explicitly.

Stage A exports training_units.csv, pooled_metrics.csv, failure_history.csv, discrepancies.csv, paired_sensitivity.csv, configuration_inventory.json, importance.json and analysis.json. Metrics are recomputed from saved predictions and actual labels. AUC is marked by its extraction context and never replaces log loss. Within each seed, pool inner assessment predictions per target, average the two log losses, then average seeds, matching Experiment 09. Selection records are isolated from outer evaluation and bootstrap.

Global fANOVA is not identifiable from the sequential domain. Conditional paired comparisons and empirical uniform-grid ANOVA are available. C is analyzed within inherited rate/depth pairs. Group-held-out surrogate diagnostics require at least 12 unique configurations, so the current per-outer 6/8-point grids are too small for that default check. This minimum is an explicit diagnostic design choice. Good surrogate prediction alone does not make the sampled domain independent. Outer folds overlap, so no iid confidence intervals or p-values are supplied for phase sensitivity. Early-stop curves alone do not validate Hyperband.

Empty input writes INSUFFICIENT_RESULTS and no scientific figures. Synthetic plots are created only inside test temporary directories and labelled SYNTHETIC FIXTURE.

## Future Stage B, after results and review

The analysis readiness gate requires complete and approved selection phases, complete Experiment 09 evaluation and bootstrap, no detected discrepancies, and a consistent source/data snapshot. No winning configuration is selected while these conditions fail.

```bash
# After reviewing the complete Stage A analysis:
python -m src.experiment_planner approve-analysis --analysis results/stage_a/exp09/analysis.json

# Choose only families justified by the evidence. Example operator choice:
python -m src.experiment_planner build --analysis results/stage_a/exp09/analysis.json --run exp10 --phase screen --families initialization topology
python -m src.experiment_planner approve-plan --analysis results/stage_a/exp09/analysis.json --run exp10 --phase screen
bash slurm/submit_phase.sh screen exp10
# Manually execute its printed sbatch command.

python -m src.worker finalize screen exp10
# Review results/exp10/screen/summary.json and pooled_metrics.csv.
python -m src.worker approve-results screen exp10
```

For reviewed combinations, provide --phase combine --shortlist /path/to/per_outer_candidates.json to build. The JSON maps outer indices 0 through 4 to explicit Candidate dictionaries. Each candidate must cite a justified operator-selected combination in the research log. No automatic Cartesian combinations are made. To evaluate the approved screens or combinations, build with --phase evaluate, approve that plan, then manually execute its printed submission command. Evaluation includes the best eligible single-encoding Experiment 09 reference within each outer fold, fixed 120-epoch PCA-QNN and MLP on identical outer folds. Selecting technique families after examining this cohort is exploratory development even though each current candidate is tuned within its outer training partition. Independently confirmatory claims need additional untouched data or a fully nested development design.

Bootstrap helpers in src/bootstrap.py accept a common grouped draw and all four model predictions. Final bootstrap configuration choice and production workload approval are deferred. The helpers report conditional uncertainty, structural rejection and paired theta differences; they do not rerun selection.

## Components and counter definitions

The read-only adapter reuses Experiment 09 loading, splits, persistence primitives, DML score and Adam training code. It constructs isolated function globals for alternate circuit/initialization/preprocessing components. Source files are never rewritten and source bytecode writing is disabled during import. Experiment 10 outputs stay inside this directory. New plans serialize only single-encoding candidates. Earlier Experiment 10 plans have different code identities and require a fresh reviewed plan.

All candidates retain four qubits and four PCA components. Complete finite input is required; data audit found the default 183-patient, twelve-feature workbook complete. Preprocessing fits only the fitting subset and rejects nonfinite transformed values. RY/RX use angular inputs in [-pi,pi]. IQP-inspired encoding rescales them to [-1,1] and applies H, RZ(2z_i), and IsingZZ(2z_i z_j) on all pairs, one repetition. This is a project-specific controlled feature map. The baseline default entanglement has layer-dependent modular ranges; it is neither labelled fully connected nor strictly linear. The linear alternative keeps Rot gates and uses CNOT(0,1), (1,2), (2,3) each layer.

Centered beta initialization uses population mean/variance normalization. The matched Gaussian equals the inherited zero-mean Gaussian baseline at the same SD, so it is one shared control. Identity blocks are explicitly deferred. The Adam adapter preserves the prior layerwise schedule. Non-Adam layerwise combinations are blocked pending a separate reviewed schedule.

COBYLA uses its own rhobeg, tolerance and objective-call budget. SPSA uses explicit gain/perturbation schedules and its own seeded RNG. Adam learning rates apply only to Adam. Adam reports optimizer objective/gradient calls, with diagnostics separated. COBYLA/SPSA count actual full-batch objective evaluations. Each SPSA update consumes three calls including a post-update measurement. These counts are not equivalent hardware costs. Runtime, validation calls and circuit resources must accompany comparisons. Gate-depth counts treat Rot as one local gate, with CNOT/IsingZZ entanglers counted explicitly.

## Four-hour jobs and manual phase control

Every submitted script requests four hours, four CPU cores and 16 GB. Concurrency defaults to eight. The worker deadline and USR1 request a checkpoint five minutes before timeout. Every completed fit is published atomically under a lock. No completed phase starts another phase. Wall-time continuation requeues only that manually submitted array element. Duplicate continuation receipts, paused/cancelled runs, two no-progress allocations and 16 requests stop continuation. Application failures require manual review and retry. The parser and analysis never contact DICO.

Adam restores weights, both moments, update count, early-stop and stage state. SPSA checkpoints after completed updates with its RNG state. SciPy COBYLA has no supported serializable internal trust-region state; its restart deterministically replays from the initial point with cached exact objective values. Tests compare resumed and uninterrupted runs. A hard kill can repeat uncommitted calls. MLP resume occurs at the completed-fit level. Dependency and code identities protect all new manifests.

DICO requeue permission, actual queue policies, shared filesystem locks, memory and production performance remain unverified. The scripts follow existing project conventions. If requeue is unavailable, the operator can manually resubmit unfinished tasks using their validated checkpoints. No automatic continuation into another research phase is supported.

```bash
bash slurm/check_status.sh screen exp10 ARRAY_ID
sacct -j ARRAY_ID --format=JobID,State,Elapsed,MaxRSS,ExitCode
python -m src.worker pause screen exp10
scancel ARRAY_ID
python -m src.worker resume screen exp10
# Manually resubmit the original range or a failed task.
python -m src.worker cancel screen exp10
scancel ARRAY_ID
```

Mark the phase paused/cancelled before scheduler cancellation. Job status reported from receipts can be stale after a hard kill; use squeue/sacct for live evidence. No sbatch, srun, salloc, scancel or remote production training is executed by tests.
# Matched MLP–QNN benchmark and DICO execution

Run this extension in a separate deployment directory on DICO if an original
Experiment 10 run is active. Existing manifests bind their source files by
hash, so leave the deployment used by those jobs in place. Build the new
manifests on DICO with the same virtual environment used by the jobs.

### Matched search

- Both primary models receive the same four PCA components with the same
  angular scaling, fitted inside each training partition. The two searches
  use the same five outer folds, three inner folds, early-stopping subsets,
  three seeds, targets and log-loss selection rule.
- Each Adam baseline tests 25 prespecified learning rates from 0.0001 to 0.1.
  The MLP baseline starts from the historical width of 32 and alpha of 10,
  with full-batch Adam for the matched comparison. The historical MLP fit on
  scaled radiomics remains a separate reference.
- The primary comparison uses the two Adam baselines, each tuned solely
  over those 25 rates. The inner-validation winner is selected separately
  for each model within each outer split. The report labels these
  `qnn_adam` and `mlp_adam`. The wider 34-candidate searches supply a
  secondary, exploratory pipeline comparison (`optimized` vs `mlp_pca`).
- With all families enabled, each model gets 34 candidates per outer fold
  (6,120 nuisance fits total). Extra MLP candidates vary width and L2
  regularization. Extra QNN candidates vary initialization, topology, encoding
  and optimizer. Equal candidate counts do not imply equal CPU cost. Report
  elapsed training time and optimizer evaluations alongside validation losses.
- QNG uses the training-sample mean of the block-diagonal quantum metric and
  a diagonal damping term of 0.01. It tests steps 0.001, 0.01 and 0.05 with
  matched joint-training Adam controls. COBYLA and SPSA retain their own
  optimizer parameters. [Stokes et al. (2020)](https://doi.org/10.22331/q-2020-05-25-269)
- Outer evaluation reports both log losses and the DML estimate. Finalizing
  it computes a 1,000-draw paired patient bootstrap for the primary
  QNN–Adam minus MLP–Adam difference in theta, separately for each seed, conditional on the
  fitted out-of-fold predictions. This stage uses raw probabilities.

### DICO

From this experiment's directory, activate the environment (the job defaults
to `$HOME/venv_qdml`) and set `WORKBOOK` to the absolute path of the patient
workbook on DICO. Preserve the project layout with the sibling Experiment 09
directory and the legacy Experiment 05 bootstrap Python file under
`Projet_qdml_bootstrap/05_QNN_Optimized_Paired_Bootstrap/`. The loader uses
that file to read the radiomic column names. Use the fixed four-layer,
single-encoding QNN reference for
the standalone benchmark. This reference was informed by Experiment 09 on
the same cohort, so report the comparison as exploratory. When complete
Stage A evidence is available, use `--analysis PATH` in place of
`--workbook "$WORKBOOK"` throughout to use eligible fold-specific baselines.

```bash
run=exp10_matched
python -m src.experiment_planner build --workbook "$WORKBOOK" --run "$run" \
  --phase screen --families benchmark optimizer initialization topology encoding
python -m src.experiment_planner approve-plan --workbook "$WORKBOOK" --run "$run" --phase screen
bash slurm/submit_phase.sh screen "$run"
```

The helper prints the commands to submit. Run the printed lines in the same
Bash shell and stop if a submission fails. They split the manifest into
arrays of up to 500 tasks, chained to keep the default concurrency limit.
For a scheduler smoke test, submit only the first task manually with
`sbatch --array=0 slurm/job.sh screen "$run" 0`. Sample the QNG runtime with
an array index whose unit has optimizer `qng` in the manifest before
submitting the full screen.

After completing and reviewing the screen:

```bash
python -m src.worker finalize screen "$run"
python -m src.worker approve-results screen "$run"
python -m src.experiment_planner build --workbook "$WORKBOOK" --run "$run" --phase evaluate
python -m src.experiment_planner approve-plan --workbook "$WORKBOOK" --run "$run" --phase evaluate
bash slurm/submit_phase.sh evaluate "$run"
# Run the printed sbatch commands, then finalize once all tasks finish.
python -m src.worker finalize evaluate "$run"
```

Each allocation requests four hours, four CPUs and 16 GB. SLURM sends a
signal five minutes before the limit. The worker saves the last completed
update and attempts to requeue the same array task. COBYLA replays with its
persisted evaluation cache. If the scheduler refuses requeue, manually
resubmit that local array index with its original batch offset, phase and
run name. Keep the results and checkpoints on persistent storage. Successful
units are detected and skipped when resubmitted.
