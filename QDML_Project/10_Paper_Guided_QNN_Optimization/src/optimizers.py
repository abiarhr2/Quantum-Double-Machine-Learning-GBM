"""Optional joint-training SPSA and COBYLA with persisted state and honest replay."""
import time
import numpy as np
from scipy.optimize import minimize

from .common import digest
from .reuse import exp09

Interrupted = exp09()["training"].Interrupted


def rng_state(rng):
    state = rng.get_state()
    return [state[0], state[1].tolist(), state[2], state[3], state[4]]


def restore_rng(value):
    rng = np.random.RandomState()
    rng.set_state((value[0], np.asarray(value[1], dtype=np.uint32), *value[2:]))
    return rng


class EarlyStop(Exception):
    pass


def minimize_joint(objective, validation, initial, config, seed, epochs, patience, checkpoint, stop,
                   natural_direction=None):
    previous = checkpoint.load()
    state = previous or dict(weights=np.asarray(initial).tolist(), epoch=0, objective_calls=0,
                             gradient_calls=0, cache={}, history=[], best=None, stale=0,
                             rng=rng_state(np.random.RandomState(seed)), seconds=0.)
    started = time.monotonic()
    elapsed = state["seconds"]
    shape = np.asarray(initial).shape
    weights = np.asarray(state["weights"], dtype=float)
    rng = restore_rng(state["rng"])

    def save():
        state["rng"] = rng_state(rng)
        state["seconds"] = elapsed + time.monotonic() - started
        checkpoint.save(state)

    def check():
        if stop():
            save()
            raise Interrupted

    def compute(w):
        if config.optimizer == "cobyla":
            check()
        value = float(objective(np.asarray(w).reshape(shape)))
        if not np.isfinite(value):
            raise FloatingPointError("Nonfinite objective")
        state["objective_calls"] += 1
        return value

    def observe(w, loss):
        state["weights"] = np.asarray(w).reshape(shape).tolist()
        val = float(validation(np.asarray(w).reshape(shape))) if validation else loss
        if not np.isfinite(val):
            raise FloatingPointError("Nonfinite validation loss")
        if state["best"] is None or val < state["best"]["loss"]:
            state["best"] = dict(loss=val, weights=state["weights"], epoch=state["epoch"])
            state["stale"] = 0
        else:
            state["stale"] += 1
        state["history"].append(dict(train=loss, validation=val if validation else None,
                                     objective_calls=state["objective_calls"]))
        save()

    if config.optimizer == "qng":
        while state["epoch"] < epochs and state["objective_calls"] + 2 <= config.max_objective_calls:
            check()
            if validation and state["stale"] >= patience:
                break
            direction = natural_direction(weights, check)
            if not np.isfinite(direction).all():
                raise FloatingPointError("Nonfinite natural gradient")
            weights -= config.lr * direction
            state["gradient_calls"] += 1
            state["objective_calls"] += 1
            state["epoch"] += 1
            observe(weights, compute(weights))
    elif config.optimizer == "spsa":
        while state["epoch"] < epochs and state["objective_calls"] + 3 <= config.max_objective_calls:
            check()
            if validation and state["stale"] >= patience:
                break
            k = state["epoch"] + 1
            direction = rng.choice([-1., 1.], size=weights.shape)
            ck = config.spsa_c / k ** .101
            ak = config.spsa_a / (k + 10) ** .602
            plus, minus = compute(weights + ck * direction), compute(weights - ck * direction)
            weights -= ak * ((plus - minus) / (2 * ck)) * direction
            state["epoch"] += 1
            observe(weights, compute(weights))
    elif config.optimizer == "cobyla":
        # SciPy exposes no serializable COBYLA trust-region state. Replay from x0,
        # returning cached objective values for identical points. Never claim mid-state restoration.
        def cobyla_cost(flat):
            check()
            key = digest(np.asarray(flat).tolist())
            if key in state["cache"]:
                return state["cache"][key]
            if state["objective_calls"] >= config.max_objective_calls:
                raise EarlyStop
            loss = compute(flat)
            state["cache"][key] = loss
            state["epoch"] += 1
            observe(flat, loss)
            if validation and state["stale"] >= patience:
                raise EarlyStop
            return loss
        try:
            minimize(cobyla_cost, np.asarray(initial).ravel(), method="COBYLA",
                     options=dict(maxiter=config.max_objective_calls, rhobeg=config.rhobeg,
                                  tol=config.cobyla_tol))
        except EarlyStop:
            pass
    else:
        raise ValueError("This engine supports QNG, SPSA and COBYLA")
    save()
    return state
