"""Historical partially linear DML score and paired model comparisons."""
import numpy as np
from sklearn.metrics import log_loss

from .circuits import Config
from .storage import fingerprint

COMPARATORS = {
    "pca07": (Config(), 120),
    "qnn12": (Config(model="qnn12"), 120),
    "mlp": (Config(model="mlp"), 500),
}


def losses(y, d, g, m):
    lg = float(log_loss(y, g, labels=[0, 1]))
    lm = float(log_loss(d, m, labels=[0, 1]))
    return dict(LL_g=lg, LL_m=lm, combined=(lg + lm) / 2)


def score(y, d, g, m):
    result = losses(y, d, g, m)
    residual = d - np.clip(m, .01, .99)
    outcome = y - g
    jacobian = np.mean(residual ** 2)
    if not np.isfinite(jacobian) or jacobian <= 1e-12:
        raise ValueError("Invalid DML score denominator")
    theta = float(np.mean(residual * outcome) / jacobian)
    influence = (outcome - theta * residual) * residual / jacobian
    se = float(np.sqrt(np.mean(influence ** 2) / len(d)))
    return dict(result, theta=theta, se=se,
                ci=[theta - 1.96 * se, theta + 1.96 * se]), influence


def compare(data, predictions, analytic=True):
    results, influences = {}, {}
    for model, (g, m) in predictions.items():
        results[model], influences[model] = score(data.y, data.d, g, m)
        if not analytic:
            results[model].pop("se")
            results[model].pop("ci")
    differences = {}
    for reference in COMPARATORS:
        delta = results["optimized"]["theta"] - results[reference]["theta"]
        pair = dict(theta=delta)
        if analytic:
            diff = influences["optimized"] - influences[reference]
            se = float(np.sqrt(np.mean(diff ** 2) / len(data.d)))
            pair.update(se=se, ci=[delta - 1.96 * se, delta + 1.96 * se])
        differences[reference] = pair
    return dict(models=results, differences=differences)


def epoch_budget(rows, target, options):
    values = [r["best_epoch"] for r in rows if r["target"] == target]
    cfg = Config(**rows[0]["config"])
    minimum = (cfg.layers - 1) * options["stage_epochs"] + 1 if cfg.layerwise else 1
    return max(minimum, int(np.median(values)))


def frozen_choice(winners):
    """Freeze a reproducible modal winner across the outer training partitions."""
    groups = {}
    for winner in winners:
        groups.setdefault(fingerprint(winner["config"]), []).append(winner)
    chosen = min(groups, key=lambda key: (-len(groups[key]), key))
    selected = groups[chosen]
    return dict(config=selected[0]["config"],
                epochs={t: int(np.median([r["epochs"][t] for r in selected]))
                        for t in ("g", "m")},
                supporting_outer_folds=len(selected), rule="modal_outer_winner")
