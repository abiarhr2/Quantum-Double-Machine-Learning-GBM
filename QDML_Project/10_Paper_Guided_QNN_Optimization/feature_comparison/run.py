"""Compare radiomic input sets using the completed real-data screening."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.bootstrap import paired_oof
from src.common import HOME, checked, digest, read, table, write
from src.evaluation import score
from src.research_fit import mlp_problem, quantum_problem
from src.reuse import exp09


ARMS = {
    "mlp_pca4_from12": ("mlp", False, True),
    "mlp_raw12": ("mlp", False, False),
    "mlp_raw1303": ("mlp", True, False),
    "qnn_pca4_from12": ("qnn", False, True),
    "qnn_pca4_from1303": ("qnn", True, True),
}
ROOT = HOME / "results" / "exp10_feature_comparison"
PARENT = "exp10_research"


def context():
    plan = read(HOME / "configs" / "runs" / PARENT / "screen.json")
    screening = read(HOME / "results" / PARENT / "screen" / "summary.json")
    if screening["status"] != "COMPLETE" or screening["plan"] != digest(plan):
        raise ValueError("Expected the finalized matching screening summary")
    modules = exp09(Path(plan["source"]))
    workbook = Path(plan["workbook"])
    selected = modules["data"].load(workbook)
    if selected.identity() != plan["data_hash"]:
        raise ValueError("The 12-feature cohort differs from the screening cohort")
    frame = pd.read_excel(workbook, header=3).rename(columns=str.strip)
    columns = list(frame.columns.drop(["name", "Sex", "Age", "Localization", "Necrosis", "Edema"]))
    columns = [column for column in columns if not column.startswith("Unnamed:")]
    if len(columns) != 1303 or len(set(columns)) != 1303:
        raise ValueError("Expected 1,303 distinct radiomic headers")
    full = modules["data"].from_frame(frame, columns)
    if not all(np.array_equal(getattr(selected, name), getattr(full, name))
               for name in ("patients", "y", "d")):
        raise ValueError("The input sets do not contain the same ordered patients and labels")
    options = plan["training_options"]
    folds = modules["splits"].crossfit(selected, options["outer_folds"], options["split_seed"])
    tasks = [(arm, fold, seed, target) for arm in ARMS for fold in range(len(folds))
             for seed in plan["seeds"] for target in ("g", "m")]
    identity = digest([digest(screening), full.identity(), columns, ARMS,
                       Path(__file__).read_text(encoding="utf-8"),
                       [[train.tolist(), test.tolist()] for train, test in folds]])
    return selected, full, options, folds, screening["winners"], plan["seeds"], tasks, identity


def transform(x, train, test, pca):
    steps = [SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()]
    if pca:
        steps.append(PCA(n_components=4, svd_solver="full"))
    steps.append(MinMaxScaler(feature_range=(-np.pi, np.pi), clip=True))
    pipeline = make_pipeline(*steps)
    return pipeline.fit_transform(x[train]), pipeline.transform(x[test])


def fit(task_id, study):
    selected, full, _, folds, winners, _, tasks, identity = study
    arm, fold, seed, target = tasks[task_id]
    key = {"study": identity, "task": task_id}
    path = ROOT / "units" / f"{task_id:05d}.json"
    if path.exists():
        checked(path, key)
        return
    family, all_features, pca = ARMS[arm]
    data = full if all_features else selected
    train, test = folds[fold]
    x, xt = transform(data.X, train, test, pca)
    winner = winners[str(fold)][family]
    candidate = winner["candidate"]
    problem = mlp_problem if family == "mlp" else quantum_problem
    weights, gradient, predict, _ = problem(candidate, x, data.target(target)[train], seed)
    first, second = np.zeros_like(weights), np.zeros_like(weights)
    for epoch in range(1, winner["epochs"][target] + 1):
        g = gradient(weights)
        first = 0.9 * first + 0.1 * g
        second = 0.99 * second + 0.01 * g * g
        step = candidate["lr"] * np.sqrt(1 - 0.99 ** epoch) / (1 - 0.9 ** epoch)
        weights -= step * first / (np.sqrt(second) + 1e-8)
    probabilities = np.asarray(predict(weights, xt))
    if not np.isfinite(probabilities).all() or probabilities.shape != test.shape:
        raise ValueError(f"Invalid predictions for task {task_id}")
    value = {"indices": test.tolist(), "predictions": probabilities.tolist()}
    write(path, {"key": key, "checksum": digest(value), "value": value})


def finalize(study):
    data, _, options, folds, _, seeds, tasks, identity = study
    predictions = {(arm, seed): {target: np.full(len(data.y), np.nan) for target in ("g", "m")}
                   for arm in ARMS for seed in seeds}
    for task_id, (arm, fold, seed, target) in enumerate(tasks):
        value = checked(ROOT / "units" / f"{task_id:05d}.json", {"study": identity, "task": task_id})
        test = folds[fold][1]
        if value["indices"] != test.tolist() or not np.isnan(predictions[arm, seed][target][test]).all():
            raise ValueError(f"Unexpected prediction indices for task {task_id}")
        predictions[arm, seed][target][test] = value["predictions"]

    metrics = []
    for (arm, seed), p in predictions.items():
        estimate, _ = score(data.y, data.d, p["g"], p["m"])
        row = dict(arm=arm, seed=seed, theta=estimate["theta"])
        for target in ("g", "m"):
            y = data.target(target)
            row[f"log_loss_{target}"] = log_loss(y, p[target], labels=[0, 1])
            row[f"auc_{target}"] = roc_auc_score(y, p[target])
        metrics.append(row)
    pairs = [
        ("mlp_raw12", "mlp_pca4_from12"),
        ("mlp_raw1303", "mlp_pca4_from12"),
        ("mlp_raw1303", "mlp_raw12"),
        ("qnn_pca4_from1303", "qnn_pca4_from12"),
    ]
    contrasts = []
    for arm, reference in pairs:
        result = paired_oof(data, predictions, seeds, dict(options, n_bootstrap=1000), (arm, reference))
        for entry in result["contrasts"]:
            lo, hi = entry["ci"]
            contrasts.append(dict(arm=arm, reference=reference, seed=entry["seed"],
                                  draws=entry["draws"], delta_theta=entry["delta_theta"],
                                  ci_low=lo, ci_high=hi))
    table(ROOT / "model_metrics.csv", metrics)
    table(ROOT / "paired_theta_differences.csv", contrasts)
    write(ROOT / "summary.json", dict(study=identity, tasks=len(tasks), metrics=metrics, contrasts=contrasts))
    print(f"DONE: {ROOT}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("count", "fit", "finalize"))
    parser.add_argument("--task", type=int)
    args = parser.parse_args()
    study = context()
    count = len(study[-2])
    if args.action == "count":
        print(count)
    elif args.action == "fit":
        if args.task is None or not 0 <= args.task < count:
            parser.error(f"--task must be between 0 and {count - 1}")
        fit(args.task, study)
    else:
        finalize(study)


if __name__ == "__main__":
    main()
