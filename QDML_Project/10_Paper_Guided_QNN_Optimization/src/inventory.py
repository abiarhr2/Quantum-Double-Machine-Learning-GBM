"""Generate a source-based inventory; conditional candidate values stay unresolved."""
import ast
import hashlib

from .common import read, source_hashes
from .reuse import SOURCE09, exp09


def inventory(source=SOURCE09):
    modules = exp09(source)
    options = read(source / "configs" / "experiment09.json")
    baseline = modules["worker"].Config().as_dict()
    rows = []
    for lr in options["learning_rates"]:
        rows.append(dict(phase="A", **{**baseline, "lr": lr}, status="PLANNED_IN_SOURCE",
                         seeds=options["seeds"], fits=90))
    return dict(source=str(source), options=options, baseline=baseline, explicit_candidates=rows,
                dependencies=(source / "requirements.txt").read_text(encoding="utf-8").splitlines(),
                conditional_grids={
                    "B": {"rates": "top_two_A_within_outer", "layers": options["layers"],
                          "seeds": options["seeds"], "fits_requested":720, "fits_new":540},
                    "C": {"pairs":"top_two_B_within_outer", "std":options["initialization_std"],
                          "distribution":"gaussian", "seeds":options["extended_seeds"],
                          "fits_requested":900, "fits_new":720},
                    "D1": {"comparison":"single_vs_reupload_C_winner", "fits_new_max":150},
                    "D2": {"comparison":"joint_vs_layerwise_C_winner", "fits_new_max":150,
                           "intermediate_updates":options["stage_epochs"],
                           "optimizer_reset_at_stage":True},
                    "evaluation": {"models":list(modules["worker"].MODELS),
                                   "fits_primary":200, "frozen_entries":10},
                    "bootstrap": {"attempted_draws":options["n_bootstrap"],"fits_per_accepted":40}
                },
                targets={"g":"name.endswith('GSM')", "m":"Edema == 'Y'"},
                preprocessing="Source09 includes fold-local median imputation. Stage10 accepts complete finite input and omits it.",
                dml="Historical partialling-out residual score, m clipped to [0.01,0.99]",
                source_code=source_hashes(source),
                files={str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest()
                       for sub in ("experiment09","configs","slurm","tests")
                       for p in sorted((source / sub).rglob("*")) if p.is_file() and "__pycache__" not in str(p)})
