"""Reuse the historical DML score and run optional controlled nuisance fits."""
from types import FunctionType
from dataclasses import replace
import time

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score

from . import qnn_architectures as architectures
from .preprocessing import preprocessing
from .reuse import exp09
from .optimizers import minimize_joint

score = exp09()["evaluation"].score
compare = exp09()["evaluation"].compare


def adam_adapter(real_rows=None):
    """Reuse the audited training loop with isolated function globals; no source mutation."""
    source = exp09()["training"]
    globals_copy = dict(source.__dict__, circuit=architectures.circuit,
                        initialize=architectures.initial_weights,
                        resources=architectures.resources,
                        preprocessing=lambda model: preprocessing(model, real_rows=real_rows))
    globals_copy["fit_qnn"] = FunctionType(source.fit_qnn.__code__, globals_copy,
                                          source.fit_qnn.__name__, source.fit_qnn.__defaults__)
    return FunctionType(source.fit.__code__, globals_copy, source.fit.__name__, source.fit.__defaults__)


def fit(data, parts, candidate, seed, epochs, options, checkpoint, stop):
    import pennylane as qml
    from pennylane import numpy as pnp
    candidate.validate()
    if not np.isfinite(data.X).all() or not np.isfinite(data.y).all():
        raise ValueError("Missing or nonfinite fit data")
    started = time.monotonic()
    if candidate.optimizer == "adam":
        result = adam_adapter(options.get("real_training_rows"))(
            data, parts, candidate, seed, epochs, options, checkpoint, stop)
        result.update(objective_evaluations=result["epochs"], gradient_evaluations=result["epochs"],
                      diagnostic_gradient_evaluations=2 if parts[1] is not None else 1,
                      counter_scope="Optimizer full-batch objective/gradient calls. Excludes validation and diagnostics.")
        return result
    train, validation, test = parts
    previous = checkpoint.load()
    elapsed = previous["seconds"] if previous else 0.
    if validation is None:
        calls = epochs if candidate.optimizer == "cobyla" else 3 * epochs
        candidate = replace(candidate, max_objective_calls=min(candidate.max_objective_calls, calls))
    prep = preprocessing()
    x = prep.fit_transform(data.X[train])
    xv = prep.transform(data.X[validation]) if validation is not None else None
    node = architectures.circuit(candidate, candidate.layers)
    def predict(w, X):
        return (1 - pnp.array([node(w, row) for row in X])) / 2
    def objective(w):
        p = pnp.clip(predict(w, x), 1e-6, 1-1e-6)
        y = data.y[train]
        return -pnp.mean(y*pnp.log(p)+(1-y)*pnp.log(1-p))
    def val(w):
        return log_loss(data.y[validation], np.asarray(predict(w, xv)), labels=[0,1])
    initial = architectures.initial_weights(candidate, seed)
    initial_gradient = np.asarray(qml.grad(objective)(pnp.array(initial, requires_grad=True)))
    natural_direction = None
    if candidate.optimizer == "qng":
        make_tape = qml.workflow.construct_tape(node)
        gradient = qml.grad(objective)

        def natural_direction(weights, check):
            trainable = pnp.array(weights, requires_grad=True)
            shape = (weights.size, weights.size)
            metric = np.zeros(shape)
            for row in x:
                check()
                tape = make_tape(trainable, pnp.array(row, requires_grad=False))
                tapes, assemble = qml.metric_tensor(tape, approx="block-diag")
                # The metric uses covariance measurements. Only the loss
                # gradient uses the circuit's adjoint differentiation method.
                metric += np.asarray(assemble(qml.execute(tapes, node.device))).reshape(shape)
            metric /= len(x)
            metric += .01 * np.eye(weights.size)
            grad = np.asarray(gradient(trainable))
            return np.linalg.solve(metric, grad.ravel()).reshape(weights.shape)

    state = minimize_joint(objective, val if validation is not None else None, initial,
                           candidate, seed, epochs, options["patience"], checkpoint, stop,
                           natural_direction)
    if state["best"] is None:
        raise ValueError("No completed optimizer observation")
    best = state["best"]
    chosen = (best if validation is not None or candidate.optimizer != "qng" else
              dict(weights=state["weights"], epoch=state["epoch"]))
    weights = pnp.array(chosen["weights"], requires_grad=True)
    predictions = np.asarray(predict(weights, prep.transform(data.X[test])), dtype=float)
    final_gradient = np.asarray(qml.grad(objective)(weights))
    return dict(pred=predictions.tolist(), epochs=state["epoch"], best_epoch=chosen["epoch"],
                seconds=elapsed + time.monotonic() - started,
                objective_evaluations=state["objective_calls"], gradient_evaluations=state["gradient_calls"],
                metric_sample_evaluations=state["gradient_calls"] * len(x),
                diagnostic_gradient_evaluations_this_attempt=2, initial_gradient=initial_gradient.tolist(),
                final_gradient_norm=float(np.linalg.norm(final_gradient)), history=state["history"],
                resources=architectures.resources(candidate,node,weights,4),
                convergence="early_stop" if validation is not None and
                state["stale"] >= options["patience"] else "budget_or_optimizer_stop",
                continuation="deterministic_cached_replay" if candidate.optimizer=="cobyla" else "state_restore")
