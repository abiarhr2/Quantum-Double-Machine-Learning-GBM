"""Plot saved observations. An empty result set produces no scientific figures."""
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PANELS = (("phase_a", "lr", "learning_rate"), ("phase_b", "layers", "depth"),
          ("phase_c", "std", "initialization_scale"), ("phase_d1", "reupload", "reuploading"),
          ("phase_d2", "layerwise", "progressive_training"))


def plot_results(parsed, output, fixture=False):
    rows = parsed["pooled"]
    if not rows:
        return []
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    for phase, factor, name in PANELS:
        subset = [r for r in rows if r["phase"] == phase]
        if not subset:
            continue
        fig, ax = plt.subplots(figsize=(8, 4))
        for outer in sorted({r["outer"] for r in subset}):
            values = [r for r in subset if r["outer"] == outer]
            ax.scatter([r["configuration"][factor] for r in values],
                       [r["combined"] for r in values], label=f"Outer {outer}", alpha=.65)
        ax.set(xlabel=factor, ylabel="Pooled internal combined log loss",
               title=("SYNTHETIC FIXTURE — " if fixture else "") + phase + " conditional observations")
        if factor == "lr":
            ax.set_xscale("log")
        ax.legend()
        path = output / (name + ".png")
        fig.tight_layout()
        fig.savefig(path, dpi=140)
        plt.close(fig)
        paths.append(str(path))
    for x, name in (("seed", "seed_variability"), ("runtime", "runtime_vs_loss")):
        fig, ax = plt.subplots(figsize=(8, 4))
        for phase in sorted({r["phase"] for r in rows}):
            subset = [r for r in rows if r["phase"] == phase]
            ax.scatter([r[x] for r in subset], [r["combined"] for r in subset], label=phase, alpha=.5)
        ax.set(xlabel=x, ylabel="Pooled internal combined log loss",
               title="SYNTHETIC FIXTURE" if fixture else "Exploratory conditional observations")
        ax.legend()
        path = output / (name + ".png")
        fig.tight_layout()
        fig.savefig(path, dpi=140)
        plt.close(fig)
        paths.append(str(path))
    # A global importance chart is intentionally absent for the adaptive Experiment 09 design.
    return paths
