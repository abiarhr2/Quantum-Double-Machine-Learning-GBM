"""Validate manifests and cached results without altering Experiment 09."""
from collections import defaultdict
from pathlib import Path
import math

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score

from .common import checked, digest, read, source_hashes
from .reuse import SOURCE09, exp09

PHASES = ("phase_a", "phase_b", "phase_c", "phase_d1", "phase_d2", "evaluation", "bootstrap")
SELECTION = PHASES[:5]


def phase_directory(source, run, phase):
    root = Path(source) / "results" / run
    return root / "phase_d" / phase if phase.startswith("phase_d") else root / phase


def parse(source=SOURCE09, run="exp09", workbook=None):
    source = Path(source).resolve()
    if not run or Path(run).name != run or run in (".", ".."):
        raise ValueError("Invalid run name")
    modules = exp09(source)
    data = None
    loaded_workbook = None
    units, problems, manifests, state, failures = [], [], {}, {}, []
    source_code = source_hashes(source)
    for phase in PHASES:
        directory = phase_directory(source, run, phase)
        manifest = directory / "plan.json"
        state[phase] = dict(status="missing", complete=0, expected=0, approved=False)
        if not manifest.exists():
            continue
        try:
            plan = read(manifest)
            if plan["phase"] != phase:
                raise ValueError("Manifest phase mismatch")
            if plan["identity"]["code"] != source_code:
                raise ValueError("The local source differs from the recorded Experiment 09 code")
            requested = Path(workbook or plan["workbook"])
            if not requested.is_file():
                raise ValueError("Recorded workbook inaccessible. Supply a local --workbook copy.")
            candidate_data = modules["data"].load(requested)
            if not np.isfinite(candidate_data.X).all():
                raise ValueError("Workbook contains missing or nonfinite features")
            if candidate_data.identity() != plan["identity"]["data"]:
                raise ValueError("Workbook data hash mismatch")
            if data is not None and data.identity() != candidate_data.identity():
                raise ValueError("Phases refer to different patients/data")
            data = candidate_data
            loaded_workbook = str(requested.resolve())
            manifests[phase] = dict(path=str(manifest), sha256=__import__("hashlib").sha256(
                manifest.read_bytes()).hexdigest(), fingerprint=digest(plan), plan=plan)
            for prior, fingerprint in plan.get("upstream", {}).items():
                p = phase_directory(source, run, prior)
                prior_plan = read(p / "plan.json")
                prior_review = checked(p / "review.json", digest(prior_plan))
                if digest(prior_review) != fingerprint:
                    raise ValueError(f"Inconsistent upstream review {prior}")
                approval = read(p / "approval.json")
                if approval != dict(phase=prior, review=fingerprint):
                    raise ValueError(f"Unapproved upstream phase {prior}")
        except Exception as exc:
            problems.append(dict(phase=phase, file=str(manifest), reason=str(exc)))
            state[phase]["status"] = "invalid_manifest"
            manifests.pop(phase, None)
            continue
        plan_id = digest(plan)
        failed_units = set()
        for path in sorted((directory / "tasks").glob("*.failure.*.json")):
            try:
                record = read(path)
                if record.get("checksum") != digest(record.get("value")) or record["key"]["plan"] != plan_id:
                    raise ValueError("Invalid failure receipt")
                value = record["value"]
                failed_units.add(value.get("active_uid"))
                failures.append(dict(phase=phase, file=str(path), **value))
            except Exception as exc:
                problems.append(dict(phase=phase, file=str(path), reason=str(exc)))
        if phase == "bootstrap":
            count = 0
            for iteration in plan["units"]:
                path = directory / "draws" / f"{iteration:04d}.json"
                if path.exists():
                    try:
                        row = checked(path, dict(plan=plan_id, iteration=iteration))
                        if row["iteration"] != iteration or row["status"] not in ("accepted", "rejected"):
                            raise ValueError("Invalid draw record")
                        idx, sample, folds, invalid = modules["worker"].bootstrap.draw(
                            data, iteration, plan["identity"]["options"])
                        if row["indices"] != idx.tolist() or row["sample_id"] != sample.identity():
                            raise ValueError("Bootstrap sample identity mismatch")
                        if (row["status"] == "accepted") != (invalid is None):
                            raise ValueError("Bootstrap acceptance differs from deterministic validation")
                        if invalid is None:
                            expected_folds = [modules["splits"].split_id(sample, pair) for pair in folds]
                            if row["fold_ids"] != expected_folds:
                                raise ValueError("Bootstrap folds differ")
                            if set(row["inference"]["models"]) != set(modules["worker"].MODELS):
                                raise ValueError("Incomplete paired bootstrap models")
                        count += 1
                    except Exception as exc:
                        problems.append(dict(phase=phase, file=str(path), reason=str(exc)))
            state[phase].update(expected=len(plan["units"]), complete=count)
        else:
            seen = set()
            for spec in plan["units"]:
                key, uid = spec["key"], spec["uid"]
                path = source / "checkpoints" / run / uid / "result.json"
                cfg = key["config"]
                row = dict(unit_id=uid, configuration_id=digest(cfg), phase=phase,
                           lr=cfg["lr"], layers=cfg["layers"], initialization_distribution="gaussian",
                           initialization_std=cfg["std"], encoding="reupload" if cfg["reupload"] else "single",
                           training_strategy="layerwise" if cfg["layerwise"] else "joint",
                           outer=key["outer"], inner=key["inner"], seed=key["seed"],
                           nuisance=key["target"], model=key["model"], configuration=cfg,
                           role=spec.get("role", "primary"), source_file=str(path),
                           manifest_file=str(manifest), manifest_fingerprint=plan_id,
                           source_data_hash=plan["identity"]["data"],
                           source_split_hash=key["split"], planned_epochs=key["epochs"],
                           status="missing", LL=None, AUC=None, combined_validation_logloss=None)
                try:
                    occurrence = (uid, row["role"]) if phase == "evaluation" else uid
                    if occurrence in seen:
                        raise ValueError("Duplicate training-unit ID within a phase")
                    seen.add(occurrence)
                    if digest(key) != uid or key["identity"] != plan["identity"]:
                        raise ValueError("Unit identity differs from its manifest")
                    parts = tuple(None if part is None else np.asarray(part, dtype=int) for part in spec["parts"])
                    valid_parts = tuple(part for part in parts if part is not None)
                    modules["splits"].validate(data, valid_parts)
                    if modules["splits"].split_id(data, parts) != key["split"]:
                        raise ValueError("Split fingerprint mismatch")
                    if key["sample"] != data.identity():
                        raise ValueError("Sample fingerprint mismatch")
                    outer_test = modules["splits"].crossfit(
                        data, plan["identity"]["options"]["outer_folds"],
                        plan["identity"]["options"]["split_seed"])[key["outer"]][1]
                    if phase in SELECTION and set(np.concatenate(valid_parts)) & set(outer_test):
                        raise ValueError("Outer-test patients entered the search")
                    if phase in SELECTION and set(np.concatenate(valid_parts)) != set(range(len(data.y))) - set(outer_test):
                        raise ValueError("Inner partitions do not cover the outer training patients")
                    if phase in SELECTION and key["model"] != "selection":
                        raise ValueError("Unexpected search model")
                    if path.exists():
                        value = checked(path, key)
                        predictions = np.asarray(value["pred"], dtype=float)
                        labels = data.target(key["target"])[parts[-1]]
                        if predictions.shape != labels.shape or not np.isfinite(predictions).all():
                            raise ValueError("Missing or nonfinite held-out predictions")
                        if ((predictions < 0) | (predictions > 1)).any():
                            raise ValueError("Out-of-range probability")
                        for metric in ("seconds", "best_epoch"):
                            if not math.isfinite(value[metric]):
                                raise ValueError(f"Invalid {metric}")
                        row.update(status="complete",
                                   LL=float(log_loss(labels, predictions, labels=[0, 1])),
                                   AUC=float(roc_auc_score(labels, predictions)),
                                   epochs=value.get("epochs", value["best_epoch"]),
                                   best_epoch=value["best_epoch"], runtime=value["seconds"],
                                   convergence=value.get("convergence", "not_recorded"),
                                   gradient_initial=value.get("initial_gradient"),
                                   history=value.get("history"), test_indices=parts[-1].tolist(),
                                   predictions=predictions.tolist(), labels=labels.tolist(),
                                   failure_history=uid in failed_units)
                    else:
                        checkpoint = path.with_name("checkpoint.json")
                        if checkpoint.exists():
                            checked(checkpoint, key)
                            row["status"] = "checkpoint"
                        if uid in failed_units:
                            row["status"] = "failed"
                except Exception as exc:
                    row.update(status="inconsistent", reason=str(exc))
                    problems.append(dict(phase=phase, file=str(path), unit_id=uid, reason=str(exc)))
                units.append(row)
            subset = [u for u in units if u["phase"] == phase]
            state[phase].update(expected=len(subset), complete=sum(r["status"] == "complete" for r in subset))
        complete = state[phase]["expected"] > 0 and state[phase]["expected"] == state[phase]["complete"]
        state[phase]["status"] = "complete" if complete else "incomplete"
        try:
            review = checked(directory / "review.json", plan_id)
            approval = read(directory / "approval.json")
            state[phase]["approved"] = approval == dict(phase=phase, review=digest(review))
            state[phase]["review"] = review
        except FileNotFoundError:
            pass
        except Exception as exc:
            problems.append(dict(phase=phase, file=str(directory / "review.json"), reason=str(exc)))
    # Pair per-fold nuisances for descriptive local losses. Rankings use pooled losses below.
    paired = defaultdict(dict)
    for row in units:
        if row["phase"] in SELECTION:
            paired[row["phase"], row["configuration_id"], row["outer"], row["inner"], row["seed"]][row["nuisance"]] = row
    for group in paired.values():
        if set(group) == {"g", "m"} and all(r["status"] == "complete" for r in group.values()):
            loss = (group["g"]["LL"] + group["m"]["LL"]) / 2
            for row in group.values():
                row["combined_validation_logloss"] = loss
    pooled = aggregate(units, manifests, problems, data, modules)
    ready = all(state[p]["status"] == "complete" and state[p]["approved"] for p in SELECTION)
    return dict(status="READY_FOR_REVIEW" if ready and not problems else "INSUFFICIENT_RESULTS",
                source=str(source), run=run, workbook=loaded_workbook, phases=state, units=units,
                pooled=pooled, failures=failures, discrepancies=problems, manifests=manifests,
                completed_exp09=all(state[p]["status"] == "complete" for p in PHASES))


def aggregate(units, manifests, problems, data, modules):
    groups = defaultdict(list)
    for row in units:
        if row["phase"] in SELECTION:
            groups[row["phase"], row["configuration_id"], row["outer"], row["seed"]].append(row)
    pooled = []
    for (phase, cid, outer, seed), rows in groups.items():
        expected = manifests[phase]["plan"]["identity"]["options"]["inner_folds"]
        if len(rows) != 2 * expected or any(r["status"] != "complete" for r in rows):
            continue
        metrics = {}
        for target in ("g", "m"):
            subset = [r for r in rows if r["nuisance"] == target]
            indices = sum([r["test_indices"] for r in subset], [])
            options = manifests[phase]["plan"]["identity"]["options"]
            train, _ = modules["splits"].crossfit(data, options["outer_folds"], options["split_seed"])[outer]
            if (len(subset) != expected or len(set(indices)) != len(indices)
                    or set(indices) != set(train)):
                problems.append(dict(phase=phase, configuration=cid, reason="Invalid pooled inner coverage"))
                break
            y = sum([r["labels"] for r in subset], [])
            pred = sum([r["predictions"] for r in subset], [])
            metrics["LL_" + target] = float(log_loss(y, pred, labels=[0, 1]))
            metrics["AUC_" + target] = float(roc_auc_score(y, pred))
        else:
            pooled.append(dict(phase=phase, configuration_id=cid, configuration=rows[0]["configuration"],
                               outer=outer, seed=seed, **metrics,
                               combined=(metrics["LL_g"] + metrics["LL_m"]) / 2,
                               runtime=sum(r["runtime"] for r in rows),
                               mean_best_epoch=float(np.mean([r["best_epoch"] for r in rows])),
                               unit_ids=[r["unit_id"] for r in rows]))
    return pooled
