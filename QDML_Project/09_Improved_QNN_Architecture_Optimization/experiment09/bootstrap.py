"""Deterministic common draws and percentile summaries."""
import numpy as np

from .splits import InvalidSplit, crossfit


def draw(data, iteration, options):
    seed = options["bootstrap_seed"] + iteration
    idx = np.random.RandomState(seed).choice(len(data.d), len(data.d), replace=True)
    sample = data.sample(idx)
    for target in ("g", "m"):
        labels = sample.target(target)
        for label in (0, 1):
            if len(set(sample.patients[labels == label])) < options["outer_folds"]:
                return idx, sample, None, f"Too few unique patients for {target}={label}"
    try:
        folds = crossfit(sample, options["outer_folds"], seed, grouped=True)
    except InvalidSplit as exc:
        return idx, sample, None, str(exc)
    return idx, sample, folds, None


def interval(values):
    return np.quantile(values, [.025, .975], method="linear").tolist() if values else None
