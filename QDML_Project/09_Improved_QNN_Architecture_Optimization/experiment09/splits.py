"""Use common partitions and reject invalid patient allocations."""
import numpy as np
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, StratifiedShuffleSplit

from .storage import fingerprint


class InvalidSplit(ValueError):
    pass


def validate(data, parts):
    seen = set()
    for part in parts:
        patients = set(data.patients[part])
        if seen & patients:
            raise InvalidSplit("A patient is present in multiple partitions")
        seen.update(patients)
        for name in ("g", "m"):
            if len(np.unique(data.target(name)[part])) != 2:
                raise InvalidSplit(f"Partition lacks both classes for {name}")


def crossfit(data, count, seed, grouped=False):
    cls = StratifiedGroupKFold if grouped else StratifiedKFold
    try:
        folds = list(cls(count, shuffle=True, random_state=seed).split(
            data.X, data.d, data.patients if grouped else None))
    except ValueError as exc:
        raise InvalidSplit(str(exc)) from exc
    if sorted(np.concatenate([test for _, test in folds]).tolist()) != list(range(len(data.d))):
        raise InvalidSplit("Test partitions do not cover the sample exactly once")
    for train, test in folds:
        validate(data, (train, test))
    return folds


def nested(data, cfg):
    for outer, (train, _) in enumerate(crossfit(data, cfg["outer_folds"], cfg["split_seed"])):
        inner_data = data.sample(train)
        for inner, (pool, assess) in enumerate(crossfit(inner_data, cfg["inner_folds"],
                                                        cfg["split_seed"] + outer)):
            # Only patients from the inner training pool enter the stopping split.
            for fit, stop in StratifiedShuffleSplit(
                    n_splits=32, test_size=cfg["stop_fraction"],
                    random_state=cfg["split_seed"] + 100 * outer + inner
            ).split(inner_data.X[pool], inner_data.d[pool]):
                parts = (train[pool[fit]], train[pool[stop]], train[assess])
                try:
                    validate(data, parts)
                except InvalidSplit:
                    continue
                yield outer, inner, parts
                break
            else:
                raise InvalidSplit(f"No valid stopping split for {outer}/{inner}")


def split_id(data, parts):
    return fingerprint([None if a is None else [a.tolist(), data.patients[a].tolist()]
                        for a in parts])
