"""Stage A command line. Incomplete results produce readiness reports, without winners."""
import argparse
from pathlib import Path

from .common import HOME, digest, read, write, text, table
from .exp09_results_parser import parse, SELECTION
from .hyperparameter_importance import analyze, budget_predictiveness
from .inventory import inventory
from .reuse import SOURCE09
from .visualizations import plot_results


def run_analysis(source, run, workbook=None):
    parsed = parse(source, run, workbook)
    importance = analyze(parsed)
    output = HOME / "results" / "stage_a" / run
    output.mkdir(parents=True, exist_ok=True)
    inventory_result = inventory(Path(source))
    write(output / "configuration_inventory.json", inventory_result)
    from .dataset_audit import audit
    dataset = audit(workbook)
    write(output / "dataset_audit.json", dataset)
    write(output / "extracted_results.json", parsed)
    write(output / "importance.json", importance)
    unit_fields = ("unit_id","configuration_id","phase","lr","layers","initialization_distribution",
                   "initialization_std","encoding","training_strategy","outer","inner","seed","nuisance",
                   "model","role","LL","combined_validation_logloss","AUC","epochs","best_epoch",
                   "runtime","convergence","status","source_file","manifest_fingerprint","source_split_hash",
                   "failure_history","reason")
    table(output / "training_units.csv", [{k:r.get(k) for k in unit_fields} for r in parsed["units"]],
          unit_fields)
    table(output / "pooled_metrics.csv", parsed["pooled"])
    table(output / "discrepancies.csv", parsed["discrepancies"])
    table(output / "failure_history.csv", parsed["failures"])
    table(output / "paired_sensitivity.csv", importance["paired_comparisons"])
    table(output / "paired_sensitivity_summary.csv", importance["paired_summary"])
    figures = plot_results(parsed, output / "figures")
    rankings = {}
    # Only complete and approved phases may supply validated, internal winners.
    for phase in SELECTION:
        if parsed["phases"][phase]["status"] == "complete" and parsed["phases"][phase]["approved"]:
            groups = {}
            for row in parsed["pooled"]:
                if row["phase"] == phase:
                    groups.setdefault(str(row["outer"]), {}).setdefault(row["configuration_id"], []).append(row)
            rankings[phase] = {}
            for outer, configs in groups.items():
                ranking = []
                for rows in configs.values():
                    import numpy as np
                    ranking.append(dict(configuration=rows[0]["configuration"],
                                        score=float(np.mean([r["combined"] for r in rows])),
                                        score_sd=float(np.std([r["combined"] for r in rows],ddof=1))
                                        if len(rows)>1 else None))
                rankings[phase][outer] = sorted(ranking,key=lambda r:(r["score"],digest(r["configuration"])))
                original = parsed["phases"][phase]["review"]["ranking"][outer]
                if len(rankings[phase][outer]) != len(original):
                    parsed["discrepancies"].append(dict(phase=phase,reason="Ranking lengths differ"))
                for calculated, saved in zip(rankings[phase][outer], original):
                    if calculated["configuration"] != saved["config"] or abs(calculated["score"]-saved["combined"])>1e-12:
                        parsed["discrepancies"].append(dict(phase=phase,reason="Recomputed ranking differs from saved review"))
    ready = parsed["status"] == "READY_FOR_REVIEW" and parsed["completed_exp09"] and not parsed["discrepancies"]
    unique_fits = {row["unit_id"]: row for row in parsed["units"] if row["status"] == "complete"}
    costs = dict(unique_completed_fits=len(unique_fits),
                 measured_cumulative_fit_seconds=sum(row["runtime"] for row in unique_fits.values())
                 if unique_fits else None,
                 cpu_time_seconds=None,
                 explanation="Deduplicated fit elapsed time. CPU accounting and allocation concurrency are unavailable.")
    report = dict(status="READY_FOR_REVIEW" if ready else "INSUFFICIENT_RESULTS", source=str(source),
                  run=run, workbook=parsed["workbook"], phases=parsed["phases"],
                  validated_internal_rankings=rankings, discrepancies=parsed["discrepancies"],
                  failures=parsed["failures"], figures=figures,
                  manifest_fingerprints={p:r["fingerprint"] for p,r in parsed["manifests"].items()},
                  importance=importance, hyperband=budget_predictiveness([]),
                  dataset_audit=dataset,
                  computational_costs=costs,
                  status_scope="Local saved evidence only; no live SLURM status query",
                  no_outer_test_used_for_selection=True)
    import hashlib
    from importlib.metadata import version
    report["analysis_code"] = {
        file.name: hashlib.sha256(file.read_bytes()).hexdigest()
        for file in sorted((Path(__file__).parent).glob("*.py"))}
    report["analysis_versions"] = {
        package: version(package) for package in ("numpy", "pandas", "scipy", "scikit-learn")}
    write(output / "analysis.json", report)
    write(output / "extracted_results.json", parsed)
    table(output / "discrepancies.csv", parsed["discrepancies"])
    lines = ["# Experiment 09 analysis readiness", "", report["status"], "",
             "| Phase | Completed records | Expected | Status | Approved |",
             "|---|---:|---:|---|---|"]
    for phase,state in parsed["phases"].items():
        expected = "manifest absent" if state["status"] == "missing" else state["expected"]
        lines.append(f"| {phase} | {state['complete']} | {expected} | {state['status']} | {state['approved']} |")
    lines += ["", f"Discrepancies: {len(report['discrepancies'])}. Historical failure receipts: {len(parsed['failures'])}.",
              "", "Missing phases have unknown actual workloads until their manifests arrive.",
              "A source-defined configuration grid is distinct from evidence of a submitted job.",
              "No global importance ranking is identifiable from the adaptive search.",
              "Conditional paired comparisons and complete-grid variance decompositions describe only the observed domains.",
              "An observation is a repeated conditional evaluation; overlapping folds are not independent cohorts.",
              "Fixed global frozen-model evaluation from Experiment 09 is selection-informed.",
              "Technique prioritization informed by this cohort remains exploratory."]
    text(HOME / "reports" / "EXP09_ANALYSIS_READINESS.md", "\n".join(lines)+"\n")
    text(HOME / "reports" / "HYPERPARAMETER_IMPORTANCE.md",
         "# Hyperparameter importance\n\n"+report["status"]+
         "\n\nGlobal fANOVA is blocked by adaptive conditional support. See the saved per-phase diagnostics."
         "\nPair targets and seeds before comparing configurations. Report unavailable controls and failed fits."
         "\nConditional decomposition uses a uniform measure on a complete observed grid. It is not a global ranking."
         "\nSurrogates are cross-validated by configuration, after aggregation of repeated seeds."
         "\nNo importance chart is generated without an identifiable estimand. Hyperband remains disabled."
         "\nExperiment 09 D1 remains part of the analysis. Its paired log-loss differences report improvement or deterioration when available."
         "\nExperiment 10 uses single-stage encoding only. This conservative small-cohort design does not assert that re-uploading causes overfitting."
         "\nNo scientific conclusion is drawn from synthetic fixtures.\n")
    print(output / "analysis.json")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=SOURCE09)
    p.add_argument("--run",default="exp09")
    p.add_argument("--workbook",type=Path)
    args=p.parse_args()
    run_analysis(args.source,args.run,args.workbook)


if __name__ == "__main__":
    main()
