"""Paired patient bootstrap helpers for future reviewed frozen configurations."""
import numpy as np

from .evaluation import score
from .reuse import exp09


def paired_oof(data, predictions, seeds, options, models=("optimized", "mlp_pca")):
    """Patient pairs bootstrap conditional on the fitted out-of-fold predictions."""
    if len(np.unique(data.patients)) != len(data.patients):
        raise ValueError("The OOF bootstrap currently expects one row per patient")
    results = []
    for seed in seeds:
        rng = np.random.RandomState(options["bootstrap_seed"])
        differences = []
        point = {}
        for model in models:
            p = predictions[model, seed]
            point[model] = score(data.y, data.d, p["g"], p["m"])[0]["theta"]
        for _ in range(options["n_bootstrap"]):
            rows = rng.randint(len(data.d), size=len(data.d))
            theta = {}
            for model in point:
                p = predictions[model, seed]
                theta[model] = score(data.y[rows], data.d[rows], p["g"][rows], p["m"][rows])[0]["theta"]
            differences.append(theta[models[0]] - theta[models[1]])
        results.append(dict(seed=seed, draws=len(differences),
                            delta_theta=point[models[0]] - point[models[1]],
                            ci=np.quantile(differences, [.025, .975]).tolist()))
    return dict(model=models[0], reference=models[1],
                uncertainty="conditional_on_fitted_oof_probabilities", contrasts=results)


def one_draw(data, iteration, options, predict_all):
    """predict_all receives the same sample and grouped folds for every comparator."""
    idx, sample, folds, invalid = exp09()["worker"].bootstrap.draw(data,iteration,options)
    if invalid:
        return dict(iteration=iteration,status="rejected",reason=invalid,indices=idx.tolist())
    predictions=predict_all(sample,folds)
    if set(predictions)!={"optimized","exp09","pca07","mlp"}:
        raise ValueError("All four models must participate in the same accepted draw")
    results={}
    for name,(g,m) in predictions.items():
        if np.asarray(g).shape!=sample.y.shape or np.asarray(m).shape!=sample.d.shape:
            raise ValueError("Model probabilities do not cover the common bootstrap sample")
        results[name],_=score(sample.y,sample.d,np.asarray(g),np.asarray(m))
    return dict(iteration=iteration,status="accepted",indices=idx.tolist(),
                fold_ids=[exp09()["splits"].split_id(sample,pair) for pair in folds],
                models=results,differences={name:results["optimized"]["theta"]-results[name]["theta"]
                                           for name in ("exp09","pca07","mlp")},
                uncertainty="conditional_on_reviewed_frozen_configurations")


def summarize(draws):
    accepted=[r for r in draws if r["status"]=="accepted"]
    def ci(values):
        return np.quantile(values,[.025,.975],method="linear").tolist() if values else None
    return dict(requested=len(draws),accepted=len(accepted),rejected=len(draws)-len(accepted),
                differences={name:dict(mean=float(np.mean(values)) if values else None,ci=ci(values))
                             for name in ("exp09","pca07","mlp")
                             for values in [[r["differences"][name] for r in accepted]]})
