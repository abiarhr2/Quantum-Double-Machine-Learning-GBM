"""Deterministic phase grids. Rankings are scoped to an outer fold."""
from dataclasses import replace

from .circuits import Config

SELECTION = ("phase_a", "phase_b", "phase_c", "phase_d1", "phase_d2")
PHASES = (*SELECTION, "evaluation", "bootstrap")
PREVIOUS = dict(phase_b=("phase_a",), phase_c=("phase_b",),
                phase_d1=("phase_c",), phase_d2=("phase_c",),
                evaluation=("phase_c", "phase_d1", "phase_d2"), bootstrap=("evaluation",))


def candidates(phase, cfg, prior):
    baseline = Config()
    if phase == "phase_a":
        return [replace(baseline, lr=lr) for lr in cfg["learning_rates"]]
    if phase == "phase_b":
        return [replace(Config(**row["config"]), layers=depth)
                for row in prior[:2] for depth in cfg["layers"]]
    if phase == "phase_c":
        return [replace(Config(**row["config"]), std=std)
                for row in prior[:2] for std in cfg["initialization_std"]]
    winner = Config(**prior[0]["config"])
    if winner.layers == 1:
        return [winner]
    return [winner, replace(winner, reupload=phase == "phase_d1",
                            layerwise=phase == "phase_d2")]
