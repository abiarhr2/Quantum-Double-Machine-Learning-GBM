"""Conditional grid decomposition and paired sensitivity for adaptive Experiment 09."""
from collections import defaultdict
from itertools import product

import numpy as np

from .common import digest
from .surrogate_validation import validate_surrogate

FACTORS = {"phase_a": ("lr",), "phase_b": ("lr", "layers"),
           "phase_c": ("lr", "layers", "std"),
           "phase_d1": ("reupload",), "phase_d2": ("layerwise",)}


def empirical_anova(points, factors):
    """Exact finite-grid variance decomposition. Scope is the observed uniform grid."""
    if not factors or not points:
        return dict(status="NO_VARIATION")
    levels = [sorted({row["configuration"][f] for row in points}) for f in factors]
    varying = [i for i, values in enumerate(levels) if len(values) > 1]
    if not varying:
        return dict(status="NO_VARIATION")
    factors = [factors[i] for i in varying]
    levels = [levels[i] for i in varying]
    cells = defaultdict(list)
    for row in points:
        cells[tuple(row["configuration"][f] for f in factors)].append(row["combined"])
    expected = set(product(*levels))
    if set(cells) != expected:
        return dict(status="NON_FACTORIAL_SUPPORT", factors=factors,
                    observed=len(cells), required=len(expected))
    means = {key: float(np.mean(v)) for key, v in cells.items()}
    total = float(np.var(list(means.values())))
    if total <= 1e-15:
        return dict(status="NO_IDENTIFIABLE_VARIATION", factors=factors)
    contributions = {}
    for index, f in enumerate(factors):
        marginal = [np.mean([value for key, value in means.items() if key[index] == level])
                    for level in levels[index]]
        contributions[f] = float(np.var(marginal) / total)
    return dict(status="CONDITIONAL_DESCRIPTIVE_DECOMPOSITION", factors=factors,
                first_order=contributions,
                interaction_fraction=max(0., 1 - sum(contributions.values())),
                reference_measure="uniform_over_observed_complete_grid",
                caution="Adaptive domain, overlapping folds and one cohort. No global importance claim.")


def paired(rows, phase):
    comparisons = []
    lookup = {(r["outer"], r["seed"], digest(r["configuration"])): r for r in rows}
    for row in rows:
        reference = dict(row["configuration"])
        if phase == "phase_a":
            reference["lr"] = .05
        elif phase == "phase_b":
            reference["layers"] = 3
        elif phase == "phase_c":
            reference["std"] = .1
        else:
            reference["reupload" if phase == "phase_d1" else "layerwise"] = False
        if reference == row["configuration"]:
            continue
        control = lookup.get((row["outer"], row["seed"], digest(reference)))
        if control is None:
            comparisons.append(dict(phase=phase, outer=row["outer"], seed=row["seed"],
                                    candidate=row["configuration_id"], status="MISSING_CONTROL"))
            continue
        comparisons.append(dict(phase=phase, outer=row["outer"], seed=row["seed"],
                                candidate=row["configuration_id"], reference=control["configuration_id"],
                                status="paired", delta_combined=row["combined"] - control["combined"],
                                delta_LL_g=row["LL_g"] - control["LL_g"],
                                delta_LL_m=row["LL_m"] - control["LL_m"],
                                delta_seconds=row["runtime"] - control["runtime"]))
    return comparisons


def analyze(parsed):
    output = dict(global_fanova=dict(status="NOT_IDENTIFIABLE",
                  reason="Sequential adaptive conditional grids are not independent random samples."),
                  phases={}, paired_comparisons=[],
                  uncertainty="Seed variability is conditional on fixed splits. Outer folds overlap; no iid p-values.")
    for phase, factors in FACTORS.items():
        rows = [r for r in parsed["pooled"] if r["phase"] == phase]
        complete = parsed["phases"].get(phase, {}).get("status") == "complete"
        phase_result = dict(status="AVAILABLE" if complete else "INSUFFICIENT_RESULTS", outer={})
        output["paired_comparisons"].extend(paired(rows, phase))
        for outer in sorted({r["outer"] for r in rows}):
            subset = [r for r in rows if r["outer"] == outer]
            groups = defaultdict(list)
            for row in subset:
                groups[row["configuration_id"]].append(row)
            points = []
            balanced = len({tuple(sorted(r["seed"] for r in group)) for group in groups.values()}) == 1
            for group in groups.values():
                points.append(dict(configuration=group[0]["configuration"],
                                   combined=float(np.mean([r["combined"] for r in group])),
                                   configuration_id=group[0]["configuration_id"]))
            # C inherits two potentially linked lr/depth pairs. Analyze scale within each pair.
            blocks = defaultdict(list)
            for point in points:
                control = {k: v for k, v in point["configuration"].items() if k not in factors}
                if phase == "phase_c":
                    control = {k: v for k, v in point["configuration"].items() if k != "std"}
                blocks[digest(control)].append(point)
            decomposition = [empirical_anova(block, ("std",) if phase == "phase_c" else factors)
                             for block in blocks.values()] if balanced and complete else []
            X = [[np.log10(p["configuration"][f]) if f == "lr" else p["configuration"][f]
                  for f in factors] for p in points]
            diagnostic = validate_surrogate(X, [p["combined"] for p in points],
                                             [p["configuration_id"] for p in points]) if points else {}
            diagnostic.pop("model", None)
            phase_result["outer"][str(outer)] = dict(decomposition=decomposition,
                                                      balanced_seeds=balanced, surrogate=diagnostic)
        output["phases"][phase] = phase_result
    contrast_groups = defaultdict(list)
    for row in output["paired_comparisons"]:
        if row["status"] == "paired":
            contrast_groups[row["phase"], row["candidate"], row["reference"]].append(row)
    output["paired_summary"] = []
    for (phase, candidate, reference), rows in contrast_groups.items():
        folds = defaultdict(list)
        for row in rows:
            folds[row["outer"]].append(row)
        entry = dict(phase=phase, candidate=candidate, reference=reference,
                     observed_outer_folds=len(folds), paired_seed_observations=len(rows),
                     interpretation="Descriptive conditional sensitivity; folds overlap")
        for metric in ("delta_combined", "delta_LL_g", "delta_LL_m", "delta_seconds"):
            means = [np.mean([row[metric] for row in values]) for values in folds.values()]
            entry[metric + "_mean"] = float(np.mean(means))
            entry[metric + "_fold_sd"] = float(np.std(means, ddof=1)) if len(means) > 1 else None
            entry[metric + "_range"] = [float(min(means)), float(max(means))]
        change = entry["delta_combined_mean"]
        entry["validation_direction"] = ("unchanged_within_1e-12" if abs(change) <= 1e-12
                                         else "lower_logloss" if change < 0 else "higher_logloss")
        output["paired_summary"].append(entry)
    output["exp09_d1_assessment"] = dict(
        status=output["phases"]["phase_d1"]["status"],
        comparisons=[row for row in output["paired_summary"] if row["phase"] == "phase_d1"],
        interpretation="Re-uploading minus matched single encoding; negative log-loss differences indicate improvement. No overfitting inference.")
    return output


def budget_predictiveness(observations):
    """Require comparable fixed-budget validation, not early-stop traces or training loss."""
    if len(observations) < 12 or any(not r.get("comparable_assessment") for r in observations):
        return dict(status="INSUFFICIENT_BUDGET_EVIDENCE", hyperband_enabled=False)
    from scipy.stats import spearmanr
    rho = float(spearmanr([r["early"] for r in observations],
                         [r["final"] for r in observations]).statistic)
    return dict(status="EXPLORATORY_BUDGET_DIAGNOSTIC", spearman=rho if np.isfinite(rho) else None,
                hyperband_enabled=False,
                reason="Requires reviewed retention-error analysis, including slow-converging candidates.")
