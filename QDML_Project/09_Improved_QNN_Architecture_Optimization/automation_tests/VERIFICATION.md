# Local verification of the opt-in automation

43 tests passed, 0 errors, 0 failures (final run: 55.614 seconds).

- 31 orchestration/validation tests, including all seven phase transitions with original planning/reporting, simulated controller loss during C, checkpoint/Adam consistency, D2 full-depth-only stopping, missing/corrupt records, damaged CSV/PNG exports, failed allocations, queue visibility delays, duplicate prevention, bounded recovery, standby dependencies and accounting reconciliation.
- 12 original non-training tests passed. Two original tests that actually optimize synthetic QNNs were intentionally excluded. Real `fit_qnn` and unmocked worker training were blocked explicitly. All generated predictions in workflow simulations were synthetic fixed test values in temporary directories.
- Python AST checks passed for the original and new packages. `bash -n` passed separately for all three added shell scripts.
- The real downloaded-data dry-run correctly refused the current local source/dependency identity (`code:data.py`, versions) before scheduler access. This is an expected safety gate, not a successful production preflight. A matching-source dry-run passed in synthetic tests with assertions that no files or scheduler calls were made.
- SHA-256 comparison: all original files in `experiment09/`, original `slurm/`, `configs/`, and original `tests/` unchanged. All 1,842 downloaded files under `C:\exp09` unchanged.
- No real sbatch, srun, salloc, scancel, scontrol, squeue or sacct invocation; scheduler responses were mocked. No model optimization, production execution, DICO connection or Experiment 10 modification.

Tests do not establish live DICO permissions, queue/account/partition policy, locking behavior on the shared filesystem, accounting availability, or compute-node submission/requeue permission. See `AUTOMATION.md` for runtime prerequisites, safe stops and recovery.

Reproduce with the original dependencies available:

```bash
python -B automation_tests/run_local_checks.py
```
