"""Read completed records and assemble CSV tables and figures."""
from collections import defaultdict
import csv

import numpy as np
from sklearn.metrics import log_loss

from .bootstrap import interval
from .evaluation import compare, epoch_budget
from .storage import fingerprint


def summary(values):
    return dict(mean=float(np.mean(values)),
                sd=float(np.std(values, ddof=1)) if len(values) > 1 else None)


def selection(data, plan, values):
    grouped = defaultdict(list)
    for row, value in zip(plan["units"], values, strict=True):
        key = row["key"]
        grouped[key["outer"], fingerprint(key["config"])].append((row, value))
    ranking = defaultdict(list)
    options = plan["identity"]["options"]
    for (outer, _), pairs in grouped.items():
        config = pairs[0][0]["key"]["config"]
        by_seed = defaultdict(dict)
        labels, predictions = defaultdict(list), defaultdict(list)
        gradients = defaultdict(list)
        budgets = []
        for row, result in pairs:
            key = row["key"]
            seed, target = key["seed"], key["target"]
            labels[seed, target].extend(data.target(target)[row["parts"][-1]])
            predictions[seed, target].extend(result["pred"])
            gradients[key["inner"], target].append(result["initial_gradient"])
            budgets.append(dict(target=target, config=config, best_epoch=result["best_epoch"]))
        for seed, target in labels:
            y = labels[seed, target]
            p = predictions[seed, target]
            by_seed[seed][target] = float(log_loss(y, p, labels=[0, 1]))
        original = [result for _, result in pairs]
        seed_rows = [dict(seed=seed, LL_g=r["g"], LL_m=r["m"],
                          combined=(r["g"] + r["m"]) / 2) for seed, r in sorted(by_seed.items())]
        mean_combined = summary([r["combined"] for r in seed_rows])
        variances = [float(np.var(group, axis=0, ddof=1).mean())
                     for group in gradients.values() if len(group) > 1]
        ranking[str(outer)].append(dict(
            config=config, LL_g=summary([r["LL_g"] for r in seed_rows])["mean"],
            LL_m=summary([r["LL_m"] for r in seed_rows])["mean"],
            combined=mean_combined["mean"], seed_sd=mean_combined["sd"], by_seed=seed_rows,
            epochs={t: epoch_budget(budgets, t, options) for t in ("g", "m")},
            parameters=original[0]["resources"]["parameters"],
            resources=original[0]["resources"],
            seconds_mean=summary([r["seconds"] for r in original])["mean"],
            early_stop_fraction=float(np.mean([r["convergence"] == "early_stop" for r in original])),
            initial_gradient_norm=summary([r["history"][0]["gradient"]["norm"] for r in original])["mean"],
            initial_gradient_rms=summary([r["history"][0]["gradient"]["rms"] for r in original])["mean"],
            final_gradient_norm=summary([r["final_gradient"]["norm"] for r in original])["mean"],
            final_gradient_rms=summary([r["final_gradient"]["rms"] for r in original])["mean"],
            initial_gradient_variance=summary(variances)["mean"] if variances else None))
    return dict(ranking={outer: sorted(rows, key=lambda r: (r["combined"], fingerprint(r["config"])))
                         for outer, rows in ranking.items()})


def external(data, plan, table, frozen_table):
    seeds = sorted({seed for _, seed in table})
    by_seed = {}
    for seed in seeds:
        by_seed[str(seed)] = compare(data, {m: (p["g"], p["m"])
                                          for (m, s), p in table.items() if s == seed})
    combined = {}
    for field in ("models", "differences"):
        combined[field] = {
            name: {metric: summary([r[field][name][metric] for r in by_seed.values()])
                   for metric in values if metric != "ci"}
            for name, values in by_seed[str(seeds[0])][field].items()}
    primary_seed = plan["identity"]["options"]["split_seed"]
    frozen_predictions = {m: (p["g"], p["m"]) for (m, seed), p in table.items()
                          if seed == primary_seed}
    fixed = frozen_table["optimized", primary_seed]
    frozen_predictions["optimized"] = fixed["g"], fixed["m"]
    return dict(primary_seed=primary_seed, by_seed=by_seed, variability=combined,
                frozen=plan["frozen"], frozen_point_estimate=compare(data, frozen_predictions))


def bootstrap_report(draws):
    accepted = [r for r in draws if r["status"] == "accepted"]
    rejected = [dict(iteration=r["iteration"], reason=r["reason"])
                for r in draws if r["status"] == "rejected"]
    output = dict(n_requested=len(draws), n_accepted=len(accepted), rejected=rejected,
                  estimand="conditional_on_frozen_configuration", distribution=[])
    for row in accepted:
        for kind in ("models", "differences"):
            for name, item in row["inference"][kind].items():
                output["distribution"].append(dict(iteration=row["iteration"], kind=kind,
                                                   name=name, **item))
    for kind in ("models", "differences"):
        names = sorted({r["name"] for r in output["distribution"] if r["kind"] == kind})
        output[kind] = {}
        for name in names:
            v = [r["theta"] for r in output["distribution"] if r["kind"] == kind and r["name"] == name]
            output[kind][name] = dict(**summary(v), ci=interval(v))
    return output


def csv_export(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    tmp = path.with_suffix(".pending")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def export(directory, phase, plan, review):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if "ranking" in review:
        rows = []
        for outer, ranking in review["ranking"].items():
            for rank, row in enumerate(ranking, 1):
                rows.append(dict(outer=outer, rank=rank, **row["config"],
                                 **{k: v for k, v in row.items()
                                    if k not in ("config", "by_seed", "resources", "epochs")},
                                 epochs_g=row["epochs"]["g"], epochs_m=row["epochs"]["m"]))
        csv_export(directory / "summary.csv", rows)
        csv_export(directory / "seed_metrics.csv",
                   [dict(outer=outer, rank=i, **row["config"], **metric)
                    for outer, ranking in review["ranking"].items()
                    for i, row in enumerate(ranking, 1) for metric in row["by_seed"]])
        fig, ax = plt.subplots(figsize=(9, 5))
        for outer in sorted({row["outer"] for row in rows}):
            subset = [r for r in rows if r["outer"] == outer]
            ax.plot([r["rank"] for r in subset], [r["combined"] for r in subset], "o-",
                    label=f"Outer fold {outer}")
        ax.set(xlabel="Rank within outer training partition", ylabel="Internal OOF log loss")
        ax.legend()
    elif phase == "evaluation":
        rows = [dict(protocol="nested", seed=seed, kind=kind, name=name, **row)
                for seed, result in review["by_seed"].items() for kind, values in result.items()
                for name, row in values.items()]
        rows.extend(dict(protocol="frozen", seed=review["primary_seed"], kind=kind, name=name, **row)
                    for kind, values in review["frozen_point_estimate"].items()
                    for name, row in values.items())
        csv_export(directory / "summary.csv", rows)
        fig, ax = plt.subplots(figsize=(8, 4))
        primary = review["by_seed"][str(review["primary_seed"])]["models"]
        for i, metric in enumerate(("LL_g", "LL_m")):
            ax.bar(np.arange(len(primary)) + .35 * i, [r[metric] for r in primary.values()],
                   width=.35, label=metric)
        ax.set_xticks(np.arange(len(primary)) + .175, primary)
        ax.set_ylabel("External OOF log loss")
        ax.legend()
    else:
        csv_export(directory / "draws.csv", review["distribution"])
        csv_export(directory / "rejected.csv", review["rejected"])
        csv_export(directory / "summary.csv",
                   [dict(kind=kind, name=name, mean=r["mean"], sd=r["sd"],
                         ci_low=r["ci"][0], ci_high=r["ci"][1])
                    for kind in ("models", "differences") for name, r in review[kind].items()])
        fig, ax = plt.subplots(figsize=(9, 4))
        for name in review["differences"]:
            v = [r["theta"] for r in review["distribution"]
                 if r["kind"] == "differences" and r["name"] == name]
            ax.hist(v, bins=25, histtype="step", label=name)
        ax.axvline(0, linestyle=":", color="black")
        ax.set(xlabel="Optimized θ minus reference θ", ylabel="Accepted bootstrap draws")
        if review["differences"]:
            ax.legend()
    fig.tight_layout()
    tmp = directory / ".comparison.pending"
    fig.savefig(tmp, format="png", dpi=160)
    plt.close(fig)
    tmp.replace(directory / "comparison.png")


def diagnostics(directory, rows, values, review):
    """Export per-fit diagnostics and curves of the internally selected candidates."""
    import matplotlib.pyplot as plt

    fits = []
    curves = defaultdict(list)
    for row, fit in zip(rows, values, strict=True):
        k = row["key"]
        fits.append(dict(unit=row["uid"], outer=k["outer"], inner=k["inner"],
                         seed=k["seed"], target=k["target"], **k["config"],
                         best_epoch=fit["best_epoch"], epochs=fit["epochs"],
                         seconds=fit["seconds"], convergence=fit["convergence"],
                         parameters=fit["resources"]["parameters"],
                         circuit_depth=fit["resources"]["depth"],
                         gate_counts=fit["resources"]["gates"],
                         initial_gradient=fit["history"][0]["gradient"]["norm"],
                         final_gradient=fit["final_gradient"]["norm"]))
        if k["config"] == review["ranking"][str(k["outer"])][0]["config"]:
            for epoch, point in enumerate(fit["history"], 1):
                curves[k["target"], epoch, "Training"].append(point["train"])
                if point["validation"] is not None:
                    curves[k["target"], epoch, "Early-stop validation"].append(point["validation"])
                curves[k["target"], epoch, "Gradient RMS"].append(point["gradient"]["rms"])
    csv_export(directory / "fit_metrics.csv", fits)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for i, target in enumerate(("g", "m")):
        for j, metric in enumerate(("Training", "Early-stop validation", "Gradient RMS")):
            series = sorted((epoch, np.mean(history)) for (t, epoch, name), history in curves.items()
                            if t == target and name == metric)
            if series:
                axes[i, j // 2].plot(*zip(*series), label=metric)
        axes[i, 0].set_ylabel(f"{target} binary cross-entropy")
        axes[i, 1].set_ylabel(f"{target} gradient RMS")
        for axis in axes[i]:
            axis.legend()
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 1].set_xlabel("Epoch")
    fig.suptitle("Internal winners, means over runs still active at each epoch")
    fig.tight_layout()
    tmp = directory / ".diagnostics.pending"
    fig.savefig(tmp, format="png", dpi=160)
    plt.close(fig)
    tmp.replace(directory / "diagnostics.png")
