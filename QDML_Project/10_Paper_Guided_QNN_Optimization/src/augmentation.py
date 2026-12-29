"""Matched augmentation follow-up using the frozen Experiment 10 Adam fits."""
import argparse
from dataclasses import replace
from importlib import import_module
from importlib.metadata import version
import hashlib
from pathlib import Path
import sys

import numpy as np

from .bootstrap import paired_oof
from .common import HOME, digest, read, source_hashes, table, write
from .experiment_planner import manifest_path, safe_run

GENERATOR_DIR = HOME / "generator08"
if not GENERATOR_DIR.is_dir():
    GENERATOR_DIR = HOME.parent / "08_QNN_Optimized_Data_Augmentation"


def hashes():
    return {name: hashlib.sha256((GENERATOR_DIR / name).read_bytes()).hexdigest()
            for name in ("augmentation_bn.py", "config.py")}


def augment(data, parts, key, ratio):
    train, validation, test = parts
    if validation is not None:
        raise ValueError("The follow-up uses frozen outer evaluation fits")
    # The seed depends only on the shared outer partition and training seed.
    seed = (key["outer"] + 1) * 10000 + key["seed"]
    count = max(1, (len(train) * ratio + 50) // 100)
    sys.path.insert(0, str(GENERATOR_DIR.parent))
    try:
        generator = import_module(GENERATOR_DIR.name + ".augmentation_bn")
    finally:
        sys.path.pop(0)
    x, y, d, clipped = generator.generate(data.X[train], data.y[train], data.d[train],
                                         count, seed)
    diagnostics = generator.diagnostics(data.X[train], data.y[train], data.d[train],
                                        x, y, d, clipped)
    diagnostics.update(count=count, generator_seed=seed, sample=digest([x.tolist(), y.tolist(), d.tolist()]))
    combined = replace(data, X=np.concatenate((data.X, x)), y=np.concatenate((data.y, y)),
                       d=np.concatenate((data.d, d)))
    train = np.concatenate((train, np.arange(len(data.y), len(data.y) + count)))
    return combined, (train, None, test), diagnostics


def build(parent, run, ratio):
    source_path = manifest_path(parent, "evaluate")
    old = read(source_path)
    if parent == run or not 1 <= ratio <= 200:
        raise ValueError("Use a fresh run name and a ratio from 1 to 200")
    if old.get("augmentation") or old["phase"] != "evaluate":
        raise ValueError("Use the original Experiment 10 evaluation as the parent")
    approval = read(source_path.with_name("evaluate.approval.json"))
    summary = read(HOME / "results" / parent / "evaluate" / "summary.json")
    if approval != {"plan": digest(old)} or summary.get("status") != "COMPLETE_EXPLORATORY":
        raise ValueError("The parent evaluation must be approved and finalized")
    wanted = {"qnn_adam", "mlp_adam", "optimized"}
    selected = [row for row in old["units"] if row["key"]["model"] in wanted]
    options = old["training_options"]
    expected = {(m, o, s, t) for m in wanted for o in range(options["outer_folds"])
                for s in old["seeds"] for t in ("g", "m")}
    actual = {(k["model"], k["outer"], k["seed"], k["target"]) for k in
              (row["key"] for row in selected)}
    if actual != expected or len(selected) != len(expected):
        raise ValueError("Incomplete matched Adam fits")
    if any(row["key"]["candidate"].get("encoding") != "IQP"
           or row["key"]["candidate"].get("optimizer") != "adam"
           for row in selected if row["key"]["model"] == "optimized"):
        raise ValueError("The parent optimized QNN must be IQP with Adam in every fold")
    code = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((HOME / "src").glob("*.py"))}
    versions = {name: version(name) for name in old["versions"]}
    if versions != old["versions"] or source_hashes(Path(old["source"])) != old["source_code"]:
        raise ValueError("Use the same dependencies and Experiment 09 source as the parent")
    info = dict(parent=parent, parent_plan=digest(old), parent_summary=digest(summary),
                ratio=ratio, generator=hashes())
    plan = dict(old, run=safe_run(run), units=[], code=code, versions=versions,
                source_code=source_hashes(Path(old["source"])), augmentation=info)
    for row in selected:
        for augmented in (False, True):
            key = dict(row["key"], augmented=augmented)
            if key["model"] == "optimized":
                key["model"] = "qnn_iqp"
            if augmented:
                key["model"] += "_aug"
            key["execution"] = digest([code, versions, plan["source_code"], info])
            plan["units"].append(dict(key=key, parts=row["parts"], uid=digest(key)))
    path = manifest_path(run, "evaluate")
    if path.exists() and read(path) != plan:
        raise ValueError("Immutable plan changed. Use a different run name.")
    write(path, plan)
    print(path)


def report(root, plan, values, data, predictions, estimates):
    diagnostics = {}
    for row, value in zip(plan["units"], values, strict=True):
        key = row["key"]
        if key["augmented"]:
            pair = (key["outer"], key["seed"])
            observed = value["augmentation"]
            if diagnostics.setdefault(pair, observed) != observed:
                raise ValueError("Both models and targets must share the synthetic sample")

    pairs = (("qnn_adam_aug", "qnn_adam"), ("mlp_adam_aug", "mlp_adam"),
             ("qnn_adam_aug", "mlp_adam_aug"), ("qnn_adam", "mlp_adam"),
             ("qnn_iqp_aug", "qnn_iqp"), ("qnn_iqp_aug", "mlp_adam_aug"),
             ("qnn_iqp", "mlp_adam"), ("qnn_iqp_aug", "qnn_adam_aug"))
    contrasts = []
    for model, reference in pairs:
        for seed in plan["seeds"]:
            left, right = estimates[model, seed], estimates[reference, seed]
            contrasts.append(dict(model=model, reference=reference, seed=seed,
                                  delta_LL_g=left["LL_g"] - right["LL_g"],
                                  delta_LL_m=left["LL_m"] - right["LL_m"],
                                  delta_theta=left["theta"] - right["theta"]))
    result = dict(
        status="COMPLETE_EXPLORATORY", augmentation=plan["augmentation"],
        estimates=[dict(model=m, seed=s, **v) for (m, s), v in estimates.items()],
        contrasts=contrasts,
        paired_oof_bootstrap=[paired_oof(data, predictions, plan["seeds"],
                                         plan["training_options"], models=pair) for pair in pairs],
        diagnostics=[dict(outer=o, seed=s, **v) for (o, s), v in sorted(diagnostics.items())],
    )
    write(root / "summary.json", result)
    table(root / "model_metrics.csv", result["estimates"])
    table(root / "paired_differences.csv", contrasts)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--ratio", default=100, type=int)
    args = parser.parse_args()
    build(args.parent, args.run, args.ratio)


if __name__ == "__main__":
    main()

