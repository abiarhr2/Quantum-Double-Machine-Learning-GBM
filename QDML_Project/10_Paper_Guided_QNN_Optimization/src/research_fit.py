"""Checkpointed Adam fits and matched held-out prediction diagnostics."""
from dataclasses import replace
from importlib import import_module
import sys
from time import perf_counter

import numpy as np
from scipy.special import expit
from sklearn.metrics import log_loss

from .augmentation import GENERATOR_DIR
from .common import digest
from .optimizers import Interrupted
from .preprocessing import preprocessing
from . import qnn_architectures as qnn


def augment(data, train, key):
    ratio = key["ratio"]
    if ratio == 0:
        return data, train, None
    inner = key["inner"] if key["inner"] is not None else 99
    seed = int(np.random.SeedSequence([key["outer"], inner, key["seed"]]).generate_state(1)[0])
    count = (ratio * len(train) + 50) // 100
    sys.path.insert(0, str(GENERATOR_DIR.parent))
    try:
        generator = import_module(GENERATOR_DIR.name + ".augmentation_bn")
    finally:
        sys.path.pop(0)
    x, y, d, clipping = generator.generate(data.X[train], data.y[train], data.d[train],
                                          2 * len(train), seed)
    x, y, d = x[:count], y[:count], d[:count]
    info = dict(generator_seed=seed, added=count, pool_clipping=clipping,
                sample=digest([x.tolist(), y.tolist(), d.tolist()]))
    combined = replace(data, X=np.concatenate((data.X, x)), y=np.r_[data.y, y],
                       d=np.r_[data.d, d])
    return combined, np.r_[train, np.arange(len(data.y), len(data.y) + count)], info


def mlp_problem(candidate, x, y, seed):
    width = candidate["width"]
    alpha = candidate["alpha"]
    activation = candidate["activation"]
    rng = np.random.RandomState(seed)
    n = x.shape[1] * width
    offset = n + width
    initial = np.r_[rng.uniform(-1, 1, offset) * np.sqrt(6 / (x.shape[1] + width)),
                    rng.uniform(-1, 1, width + 1) * np.sqrt(6 / (width + 1))]

    def forward(w, inputs):
        z = inputs @ w[:n].reshape(-1, width) + w[n:offset]
        a = np.tanh(z) if activation == "tanh" else np.maximum(z, 0)
        return z, a, expit(a @ w[offset:-1] + w[-1])

    def gradient(w):
        z, a, prob = forward(w, x)
        delta = (prob - y) / len(y)
        deriv = 1 - a*a if activation == "tanh" else z > 0
        hidden = delta[:, None] * w[offset:-1] * deriv
        return np.r_[(x.T @ hidden).ravel() + alpha/len(y)*w[:n], hidden.sum(axis=0),
                     a.T @ delta + alpha/len(y)*w[offset:-1], delta.sum()]

    return initial, gradient, lambda w, rows: forward(w, rows)[2], {"parameters": len(initial)}


def quantum_problem(candidate, x, y, seed):
    import pennylane as qml
    from pennylane import numpy as pnp

    config = qnn.Candidate.from_mapping(candidate)
    initial = qnn.initial_weights(config, seed)
    node = qnn.circuit(config, config.layers)

    def probs(weights, rows):
        return (1 - pnp.array([node(weights, row) for row in rows])) / 2

    def objective(weights):
        p = pnp.clip(probs(weights, x), 1e-6, 1-1e-6)
        return -pnp.mean(y*pnp.log(p) + (1-y)*pnp.log(1-p))

    grad = qml.grad(objective)
    def gradient(w):
        return np.asarray(grad(pnp.array(w, requires_grad=True)))

    def predict(w, rows):
        return np.asarray(probs(pnp.array(w, requires_grad=False), rows))

    return initial, gradient, predict, qnn.resources(config, node, initial, x.shape[1])


def fit(data, parts, key, options, checkpoint, stop):
    train, validation, test = parts
    timing = {}
    started = perf_counter()
    expanded, fit_indices, info = augment(data, train, key)
    timing["augmentation"] = perf_counter() - started
    labels = expanded.target(key["target"])
    prep = preprocessing()
    real = data.X[train]
    for name, transformer in prep.steps:
        started = perf_counter()
        real = transformer.fit_transform(real)
        timing[f"fit_{name}"] = perf_counter() - started
    started = perf_counter()
    x = prep.transform(expanded.X[fit_indices])
    xv = prep.transform(data.X[validation]) if validation is not None else None
    xt = prep.transform(data.X[test])
    timing["apply_preprocessing"] = perf_counter() - started
    started = perf_counter()
    problem = mlp_problem if key["family"] == "mlp" else quantum_problem
    initial, gradient, predict, resources = problem(key["candidate"], x, labels[fit_indices], key["seed"])
    timing["model_setup"] = perf_counter() - started
    state = checkpoint.load() or dict(epoch=0, weights=initial.tolist(), first=np.zeros_like(initial).tolist(),
                                      second=np.zeros_like(initial).tolist(), best=None, stale=0,
                                      training_seconds=0.)
    w, first, second = [np.asarray(state[name], dtype=float) for name in ("weights", "first", "second")]
    old_seconds = state["training_seconds"]
    started = perf_counter()

    def save():
        state.update(weights=w.tolist(), first=first.tolist(), second=second.tolist(),
                     training_seconds=old_seconds+perf_counter()-started)
        checkpoint.save(state)

    for epoch in range(state["epoch"]+1, key["epochs"]+1):
        if state["stale"] >= options["patience"]:
            break
        if stop():
            save()
            raise Interrupted
        g = gradient(w)
        first = .9*first + .1*g
        second = .99*second + .01*g*g
        lr = key["candidate"]["lr"] * np.sqrt(1-.99**epoch)/(1-.9**epoch)
        w -= lr*first/(np.sqrt(second)+1e-8)
        if not np.isfinite(w).all():
            raise ValueError("Nonfinite training weights")
        state["epoch"] = epoch
        if validation is not None:
            val = log_loss(labels[validation], predict(w, xv), labels=[0, 1])
            if state["best"] is None or val < state["best"]["loss"]:
                state["best"] = dict(epoch=epoch, weights=w.tolist(), loss=float(val))
                state["stale"] = 0
            else:
                state["stale"] += 1
        if epoch % options["checkpoint_every"] == 0:
            save()
        if state["stale"] >= options["patience"]:
            break

    save()
    if stop():
        raise Interrupted
    timing["training_and_validation"] = state["training_seconds"]
    best = state["best"]
    chosen = np.asarray(best["weights"]) if best else w
    predict(chosen, xt[:1])
    started = perf_counter()
    pred = predict(chosen, xt)
    timing["batch_test"] = perf_counter() - started
    result = dict(pred=pred.tolist(), best_epoch=best["epoch"] if best else state["epoch"],
                  epochs=state["epoch"], resources=resources, steps_seconds=timing,
                  n_real_train=len(train), n_total_train=len(fit_indices))
    if info:
        result["augmentation"] = info
    if not key.get("diagnostics"):
        return result

    rows = []
    for index in test:
        started = perf_counter()
        row = prep.transform(data.X[[index]])
        preprocessing_time = perf_counter()-started
        started = perf_counter()
        predict(chosen, row)
        rows.append(dict(index=int(index), preprocessing_s=preprocessing_time,
                         prediction_s=perf_counter()-started))
    result["patient_timing"] = rows
    if key.get("importance"):
        started = perf_counter()
        rng = np.random.default_rng(np.random.SeedSequence([key["outer"], key["seed"], 8162]))
        baseline = log_loss(labels[test], pred, labels=[0, 1])
        importance = []
        for column in range(data.X.shape[1]):
            differences = []
            for _ in range(options["importance_repeats"]):
                if stop():
                    raise Interrupted
                modified = data.X[test].copy()
                modified[:, column] = modified[rng.permutation(len(test)), column]
                permuted = predict(chosen, prep.transform(modified))
                differences.append(float(log_loss(labels[test], permuted, labels=[0, 1])-baseline))
            importance.append(differences)
        result["permutation_delta"] = importance
        timing["permutation_importance"] = perf_counter()-started
    return result
