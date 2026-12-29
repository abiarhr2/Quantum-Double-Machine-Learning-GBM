"""Full-batch ReLU MLP with the same inputs, Adam updates and validation as the QNN."""
import time

import numpy as np
from scipy.special import expit
from sklearn.metrics import log_loss

from .optimizers import Interrupted
from .preprocessing import preprocessing


def fit(data, parts, candidate, seed, epochs, options, checkpoint, stop):
    started = time.monotonic()
    train, validation, test = parts
    prep = preprocessing(real_rows=options.get("real_training_rows"))
    x = prep.fit_transform(data.X[train])
    y = data.y[train]
    xv = prep.transform(data.X[validation]) if validation is not None else None
    width = candidate["mlp_width"]
    alpha = candidate["mlp_alpha"]
    rng = np.random.RandomState(seed)
    initial = np.concatenate((
        rng.uniform(-1, 1, (x.shape[1] + 1) * width) * np.sqrt(6 / (x.shape[1] + width)),
        rng.uniform(-1, 1, width + 1) * np.sqrt(6 / (width + 1)),
    ))
    state = checkpoint.load() or dict(epoch=0, weights=initial.tolist(),
                                      first=np.zeros_like(initial).tolist(),
                                      second=np.zeros_like(initial).tolist(),
                                      best=None, stale=0, seconds=0.)
    weights = np.asarray(state["weights"])
    first = np.asarray(state["first"])
    second = np.asarray(state["second"])
    elapsed = state["seconds"]
    hidden_end = x.shape[1] * width
    output_start = hidden_end + width

    def forward(w, inputs):
        hidden = inputs @ w[:hidden_end].reshape(-1, width) + w[hidden_end:output_start]
        activated = np.maximum(hidden, 0)
        return hidden, activated, expit(activated @ w[output_start:-1] + w[-1])

    def save():
        state.update(weights=weights.tolist(), first=first.tolist(), second=second.tolist(),
                     seconds=elapsed + time.monotonic() - started)
        checkpoint.save(state)

    while state["epoch"] < epochs and state["stale"] < options["patience"]:
        if stop():
            save()
            raise Interrupted
        hidden, activated, prob = forward(weights, x)
        output_error = (prob - y) / len(y)
        hidden_error = (output_error[:, None] * weights[output_start:-1]) * (hidden > 0)
        gradient = np.concatenate((
            (x.T @ hidden_error).ravel() + alpha / len(y) * weights[:hidden_end],
            hidden_error.sum(axis=0),
            activated.T @ output_error + alpha / len(y) * weights[output_start:-1],
            [output_error.sum()],
        ))
        epoch = state["epoch"] + 1
        first = .9 * first + .1 * gradient
        second = .99 * second + .01 * gradient**2
        step = candidate["lr"] * np.sqrt(1 - .99**epoch) / (1 - .9**epoch)
        weights -= step * first / (np.sqrt(second) + 1e-8)
        if not np.isfinite(weights).all():
            raise FloatingPointError("Nonfinite MLP training state")
        state["epoch"] = epoch
        if xv is not None:
            loss = float(log_loss(data.y[validation], forward(weights, xv)[2], labels=[0, 1]))
            if state["best"] is None or loss < state["best"]["loss"]:
                state["best"] = dict(epoch=epoch, weights=weights.tolist(), loss=loss)
                state["stale"] = 0
            else:
                state["stale"] += 1
        if epoch % options["checkpoint_every"] == 0:
            save()

    save()
    if stop():
        raise Interrupted
    best = state["best"]
    chosen = np.asarray(best["weights"]) if best else weights
    return dict(pred=forward(chosen, prep.transform(data.X[test]))[2].tolist(),
                epochs=state["epoch"], best_epoch=best["epoch"] if best else state["epoch"],
                seconds=state["seconds"], objective_evaluations=state["epoch"],
                gradient_evaluations=state["epoch"], continuation="state_restore")
