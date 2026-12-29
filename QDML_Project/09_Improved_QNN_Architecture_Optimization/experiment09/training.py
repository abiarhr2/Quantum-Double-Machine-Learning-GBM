"""Full-batch PennyLane Adam and resumable early stopping."""
import time

import numpy as np
from sklearn.metrics import log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline

from .circuits import circuit, initialize, resources
from .data import preprocessing


class Interrupted(Exception):
    pass


def schedule(config, epoch, stage_epochs):
    if not config.layerwise or epoch >= (config.layers - 1) * stage_epochs:
        return config.layers, 0
    depth = epoch // stage_epochs + 1
    return depth, depth - 1


def fit(data, parts, config, seed, epochs, options, checkpoint, interrupted,
        device="lightning.qubit"):
    tr, stop, test = parts
    start = time.monotonic()
    if interrupted():
        raise Interrupted
    if config.model == "mlp":
        model = make_pipeline(preprocessing("mlp"), MLPClassifier(
            hidden_layer_sizes=(32,), activation="relu", alpha=10, max_iter=500,
            early_stopping=False, random_state=seed))
        model.fit(data.X[tr], data.y[tr])
        return dict(pred=model.predict_proba(data.X[test])[:, 1].tolist(),
                    seconds=time.monotonic() - start, best_epoch=int(model[-1].n_iter_))
    return fit_qnn(data, parts, config, seed, epochs, options, checkpoint,
                   interrupted, device, start)


def fit_qnn(data, parts, config, seed, epochs, options, checkpoint, interrupted,
            device, start):
    import pennylane as qml
    from pennylane import numpy as pnp

    tr, stop, test = parts
    prep = preprocessing(config.model)
    x = prep.fit_transform(data.X[tr])
    xv = prep.transform(data.X[stop]) if stop is not None else None
    y = pnp.array(data.y[tr], dtype=float, requires_grad=False)
    saved = checkpoint.load()
    # Full-batch analytic execution draws randomness only during initialization.
    state = saved or dict(epoch=0, weights=initialize(config, seed).tolist(),
                          adam=None, stage=None, best=None, stale=0, history=[],
                          initial_gradient=None, seconds=0.0)
    weights = np.asarray(state["weights"], dtype=float)
    if (weights.shape != (config.layers, config.qubits, 3)
            or not np.isfinite(weights).all()
            or state["epoch"] != len(state["history"])
            or not 0 <= state["epoch"] <= epochs):
        raise ValueError("Invalid checkpoint training state")
    elapsed = state["seconds"]
    opt = qml.AdamOptimizer(stepsize=config.lr)
    adam = state["adam"]
    if adam is not None:
        opt.accumulation = dict(t=adam["t"],
                                fm=[pnp.array(adam["fm"], requires_grad=False)],
                                sm=[pnp.array(adam["sm"], requires_grad=False)])
    nodes = {}

    def node_for(depth):
        if depth not in nodes:
            nodes[depth] = circuit(config, depth, device)
        return nodes[depth]

    def predict(node, w, X):
        return (1 - pnp.array([node(w, row) for row in X])) / 2

    def bce(node, w):
        p = pnp.clip(predict(node, w, x), 1e-6, 1 - 1e-6)
        return -pnp.mean(y * pnp.log(p) + (1 - y) * pnp.log(1 - p))

    def persist():
        state["weights"] = weights.tolist()
        state["seconds"] = elapsed + time.monotonic() - start
        state["adam"] = None if opt.t is None else dict(
            t=opt.t, fm=np.asarray(opt.fm[0]).tolist(), sm=np.asarray(opt.sm[0]).tolist())
        checkpoint.save(state)

    def gradient_summary(gradient):
        grad = np.asarray(gradient)
        return dict(norm=float(np.linalg.norm(grad)),
                    rms=float(np.sqrt(np.mean(grad ** 2))))

    while state["epoch"] < epochs and state["stale"] < options["patience"]:
        if interrupted():
            persist()
            raise Interrupted
        depth, first = schedule(config, state["epoch"], options["stage_epochs"])
        if state["stage"] != [depth, first]:
            opt.reset()
            state["stage"] = [depth, first]
        node = node_for(depth)
        frozen = pnp.array(weights[:first], requires_grad=False)
        trainable = pnp.array(weights[first:depth], requires_grad=True)

        def cost(w):
            joined = pnp.concatenate((frozen, w), axis=0) if first else w
            return bce(node, joined)

        grad_fn = qml.grad(cost)
        grad = grad_fn(trainable)
        stats = gradient_summary(grad)
        if state["initial_gradient"] is None:
            state["initial_gradient"] = np.asarray(grad).tolist()
        weights[first:depth] = np.asarray(opt.apply_grad((grad,), (trainable,))[0])
        state["epoch"] += 1
        validation = None
        if stop is not None:
            prob = predict(node, pnp.array(weights[:depth], requires_grad=False), xv)
            validation = float(log_loss(data.y[stop], np.asarray(prob), labels=[0, 1]))
            if depth == config.layers:
                best = state["best"]
                if best is None or validation < best["loss"]:
                    state["best"] = dict(epoch=state["epoch"], loss=validation, weights=weights.tolist())
                    state["stale"] = 0
                else:
                    state["stale"] += 1
        loss = float(grad_fn.forward)
        if not np.isfinite(weights).all() or not np.isfinite([loss, stats["norm"]]).all():
            raise FloatingPointError("Nonfinite training state")
        state["history"].append(dict(train=loss, validation=validation, depth=depth,
                                     trainable=weights[first:depth].size, gradient=stats))
        if state["epoch"] % options["checkpoint_every"] == 0:
            persist()

    persist()
    best = state["best"]
    if stop is not None and best is None:
        raise ValueError("No full-depth validation point")
    if interrupted():
        raise Interrupted
    node = node_for(config.layers)
    terminal = pnp.array(weights, requires_grad=True)
    restored = pnp.array(best["weights"] if best else weights, requires_grad=True)

    def full_cost(w):
        return bce(node, w)

    final_gradient = gradient_summary(qml.grad(full_cost)(terminal))
    restored_gradient = final_gradient if best is None else gradient_summary(qml.grad(full_cost)(restored))
    pred = np.asarray(predict(node, restored, prep.transform(data.X[test])), dtype=float)
    if not np.isfinite(pred).all():
        raise FloatingPointError("Nonfinite probabilities")
    return dict(pred=pred.tolist(), seconds=elapsed + time.monotonic() - start,
                best_epoch=best["epoch"] if best else state["epoch"], epochs=state["epoch"],
                convergence="early_stop" if state["epoch"] < epochs else "budget_reached",
                history=state["history"], initial_gradient=state["initial_gradient"],
                final_gradient=final_gradient, restored_gradient=restored_gradient,
                resources=resources(config, node, restored, x.shape[1]))
