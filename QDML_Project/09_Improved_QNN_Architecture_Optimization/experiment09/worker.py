"""Plan, execute, review and report one manually authorized phase at a time."""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import traceback

import numpy as np

from . import bootstrap, evaluation, reporting
from .checkpoints import Checkpoint
from .circuits import Config
from .data import load, WORKBOOK
from .phases import PHASES, PREVIOUS, SELECTION, candidates
from .splits import nested, crossfit, split_id
from .storage import HOME, checked, fingerprint, lock, publish, read, write
from .training import fit, Interrupted

TARGETS = ("g", "m")
MODELS = ("optimized", *evaluation.COMPARATORS)
CONFIG = HOME / "configs" / "experiment09.json"
WALL = 75
PAUSED = 76


class Run:
    def __init__(self, name):
        if not name or not name.isascii() or not name.replace("-", "").replace("_", "").isalnum():
            raise ValueError("Invalid run name")
        self.name = name
        self.root = HOME / "results" / name
        self.cache = HOME / "checkpoints" / name

    def directory(self, phase):
        return self.root / ("phase_d" if phase.startswith("phase_d") else "") / phase

    def plan_path(self, phase):
        return self.directory(phase) / "plan.json"

    def review_path(self, phase):
        return self.directory(phase) / "review.json"

    def approval_path(self, phase):
        return self.directory(phase) / "approval.json"

    def control(self, phase):
        return self.directory(phase) / "control.json"

    def state(self, phase):
        path = self.control(phase)
        return read(path)["state"] if path.exists() else "active"

    def receipt(self, phase, task):
        return self.directory(phase) / "tasks" / f"{task:05d}.json"

    def unit_path(self, uid):
        return self.cache / uid / "result.json"

    def bootstrap_path(self, iteration):
        return self.directory("bootstrap") / "draws" / f"{iteration:04d}.json"


def identity(data, options):
    versions = {p: version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn",
                                        "pennylane", "pennylane-lightning", "openpyxl")}
    code = {p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in sorted(Path(__file__).parent.glob("*.py"))}
    return dict(data=data.identity(), code=code, versions=versions, options=options)


def unit(ident, data, parts, config, seed, epochs, outer, inner, target, model):
    key = dict(identity=ident, split=split_id(data, parts), sample=data.identity(),
               config=config.as_dict(), seed=seed, epochs=epochs, outer=outer,
               inner=inner, target=target, model=model)
    return dict(key=key, uid=fingerprint(key),
                parts=[None if p is None else p.tolist() for p in parts])


def prerequisite(run, phase):
    plan = read(run.plan_path(phase))
    review = checked(run.review_path(phase), fingerprint(plan))
    approval = read(run.approval_path(phase))
    if approval != dict(phase=phase, review=fingerprint(review)):
        raise ValueError(f"Phase {phase} needs an explicit approval of its current review")
    return review


def previous_for(phase):
    return {"phase_b": "phase_a", "phase_c": "phase_b", "phase_d1": "phase_c",
            "phase_d2": "phase_c"}[phase]


def selection_plan(data, options, ident, phase, reviews):
    rows = []
    for outer, inner, parts in nested(data, options):
        prior = [] if phase == "phase_a" else reviews[previous_for(phase)]["ranking"][str(outer)]
        seeds = options["seeds"] if phase in ("phase_a", "phase_b") else options["extended_seeds"]
        for cfg in candidates(phase, options, prior):
            for seed in seeds:
                for target in TARGETS:
                    rows.append(unit(ident, data, parts, cfg, seed, options["max_epochs"],
                                     outer, inner, target, "selection"))
    return rows


def finalists(run, reviews, options):
    winners = []
    for outer in range(options["outer_folds"]):
        pool = {}
        for phase in ("phase_c", "phase_d1", "phase_d2"):
            for row in reviews[phase]["ranking"][str(outer)][:1]:
                pool[fingerprint(row["config"])] = row
        best = min(pool.values(), key=lambda r: (r["combined"], fingerprint(r["config"])))
        winners.append(dict(config=best["config"], epochs=best["epochs"]))
    return winners


def evaluation_units(data, ident, folds, winners, seeds):
    for outer, (train, test) in enumerate(folds):
        winner = winners[outer]
        for model in MODELS:
            for seed in seeds:
                for target in TARGETS:
                    if model == "optimized":
                        config, epochs = Config(**winner["config"]), winner["epochs"][target]
                    else:
                        config, epochs = evaluation.COMPARATORS[model]
                    yield unit(ident, data, (train, None, test), config, seed,
                               epochs, outer, None, target, model)


def make_plan(run, phase, workbook, options):
    data = load(workbook)
    ident = identity(data, options)
    reviews = {p: prerequisite(run, p) for p in PREVIOUS.get(phase, ())}
    for previous in reviews:
        if read(run.plan_path(previous))["identity"] != ident:
            raise ValueError(f"{previous}: incompatible project code, configuration, data or environment")
    plan = dict(phase=phase, workbook=str(workbook.resolve()), identity=ident,
                upstream={p: fingerprint(r) for p, r in reviews.items()})
    if phase in SELECTION:
        plan["units"] = selection_plan(data, options, ident, phase, reviews)
    elif phase == "evaluation":
        winners = finalists(run, reviews, options)
        folds = crossfit(data, options["outer_folds"], options["split_seed"])
        plan["units"] = list(evaluation_units(data, ident, folds, winners, options["extended_seeds"]))
        plan["frozen"] = evaluation.frozen_choice(winners)
        frozen_rows = evaluation_units(data, ident, folds, [plan["frozen"]] * len(folds),
                                       [options["split_seed"]])
        plan["units"].extend(dict(r, role="frozen") for r in frozen_rows
                             if r["key"]["model"] == "optimized")
    else:
        plan["frozen"] = reviews["evaluation"]["frozen"]
        plan["units"] = list(range(options["n_bootstrap"]))
        plan["eligible"] = []
        for i in plan["units"]:
            _, _, folds, _ = bootstrap.draw(data, i, options)
            plan["eligible"].append(folds is not None)
    plan["chunk"] = 1 if phase == "bootstrap" else options["chunk_size"]
    path = run.plan_path(phase)
    with lock(path.with_suffix(".lock")):
        if path.exists() and read(path) != plan:
            raise ValueError("Existing plan differs. Use a new run name.")
        if not path.exists():
            write(path, plan)
    print(json.dumps(dict(phase=phase, units=len(plan["units"]),
                          tasks=array_count(plan), array=f"0-{array_count(plan)-1}")))


def array_count(plan):
    return (len(plan["units"]) + plan["chunk"] - 1) // plan["chunk"]


def result(run, row):
    return checked(run.unit_path(row["uid"]), row["key"])


def execute_unit(run, row, data, options, stop, phase):
    key, uid = row["key"], row["uid"]
    dest = run.unit_path(uid)
    with lock(dest.with_suffix(".lock")):
        if dest.exists():
            return result(run, row)
        if stop():
            raise Interrupted
        parts = tuple(None if a is None else np.asarray(a, dtype=int) for a in row["parts"])
        if split_id(data, parts) != key["split"] or data.identity() != key["sample"]:
            raise ValueError("Unit partitions differ from manifest")
        model_data = replace(data, y=data.target(key["target"]))
        cp = Checkpoint(dest.with_name("checkpoint.json"), key)
        value = fit(model_data, parts, Config(**key["config"]), key["seed"], key["epochs"],
                    options, cp, stop)
        if (len(value["pred"]) != len(parts[-1])
                or not all(np.isfinite(p) and 0 <= p <= 1 for p in value["pred"])):
            raise ValueError("Invalid prediction record")
        publish(dest, key, {**value, "phase_first_completed": phase})
        return value


def pooled(data, rows, values):
    tables = defaultdict(lambda: {t: np.full(len(data.d), np.nan) for t in TARGETS})
    for row, value in zip(rows, values, strict=True):
        key = row["key"]
        arr = tables[(key["model"], key["seed"])][key["target"]]
        test = row["parts"][-1]
        if np.isfinite(arr[test]).any():
            raise ValueError("Duplicate held-out predictions")
        arr[test] = value["pred"]
    for items in tables.values():
        if any(not np.isfinite(x).all() for x in items.values()):
            raise ValueError("Incomplete held-out predictions")
    return tables


def run_draw(run, plan, iteration, data, stop, track=None):
    options = plan["identity"]["options"]
    path = run.bootstrap_path(iteration)
    key = dict(plan=fingerprint(plan), iteration=iteration)
    if path.exists():
        return checked(path, key)
    idx, sample, folds, invalid = bootstrap.draw(data, iteration, options)
    if "eligible" in plan and plan["eligible"][iteration] != (invalid is None):
        raise ValueError("Bootstrap acceptance differs from the planned sample")
    record = dict(iteration=iteration, draw_seed=options["bootstrap_seed"] + iteration,
                  indices=idx.tolist(), sample_id=sample.identity())
    if invalid:
        record.update(status="rejected", reason=invalid)
    else:
        rows = list(evaluation_units(sample, plan["identity"], folds,
                                     [plan["frozen"]] * len(folds), [options["split_seed"]]))
        values = []
        for row in rows:
            if track is not None:
                track(row["uid"], len(values))
            values.append(execute_unit(run, row, sample, options, stop, "bootstrap"))
        table = pooled(sample, rows, values)
        predictions = {m: (table[m, options["split_seed"]]["g"],
                           table[m, options["split_seed"]]["m"]) for m in MODELS}
        record.update(status="accepted", fold_ids=[split_id(sample, fold) for fold in folds],
                      unit_ids=[r["uid"] for r in rows],
                      training_seconds=sum(v["seconds"] for v in values),
                      inference=evaluation.compare(sample, predictions, analytic=False))
    publish(path, key, record)
    return record


def progress(run, phase, plan, rows):
    if phase == "bootstrap":
        # Include the fit checkpoints of the current draw, without scanning unrelated draws.
        data = load(Path(plan["workbook"]))
        options = plan["identity"]["options"]
        units = []
        completed = 0
        for iteration in rows:
            if run.bootstrap_path(iteration).exists():
                completed += 1
            else:
                _, sample, folds, invalid = bootstrap.draw(data, iteration, options)
                if not invalid:
                    units.extend(evaluation_units(sample, plan["identity"], folds,
                                 [plan["frozen"]] * len(folds), [options["split_seed"]]))
        return completed * 1000000 + progress(run, "evaluation", plan, units)
    total = 0
    for row in rows:
        path = run.unit_path(row["uid"])
        if path.exists():
            total += row["key"]["epochs"] + 1
        elif path.with_name("checkpoint.json").exists():
            total += checked(path.with_name("checkpoint.json"), row["key"])["epoch"]
    return total


def verify_identity(plan, data):
    if identity(data, plan["identity"]["options"]) != plan["identity"]:
        raise ValueError("Data, code or dependency versions differ from plan")


def job_id():
    if "SLURM_ARRAY_JOB_ID" in os.environ:
        return f"{os.environ['SLURM_ARRAY_JOB_ID']}_{os.environ['SLURM_ARRAY_TASK_ID']}"
    return os.environ.get("SLURM_JOB_ID", "local")


def worker(run, phase, task, seconds=None):
    plan = read(run.plan_path(phase))
    expected = plan["identity"]["options"]
    if not 0 <= task < array_count(plan):
        raise ValueError("Task is outside the manifest")
    offset = task * plan["chunk"]
    rows = plan["units"][offset:offset + plan["chunk"]]
    receipt = run.receipt(phase, task)
    key = dict(plan=fingerprint(plan), task=task)
    deadline = time.monotonic() + (seconds if seconds is not None else
                                   expected["wall_seconds"] - expected["margin_seconds"])
    signalled = False
    terminated = False

    def on_signal(signum, _frame):
        nonlocal signalled, terminated
        signalled = True
        terminated |= signum != getattr(signal, "SIGUSR1", None)

    for name in ("SIGUSR1", "SIGTERM", "SIGINT"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), on_signal)

    def stop():
        return signalled or time.monotonic() >= deadline or run.state(phase) != "active"

    try:
        with lock(receipt.with_suffix(".lock"), blocking=False):
            old = checked(receipt, key) if receipt.exists() else {}
            if old.get("state") == "done":
                return 0
            if run.state(phase) != "active":
                return PAUSED
            stamp = dict(job=job_id(), restart=int(os.getenv("SLURM_RESTART_COUNT", "0")),
                         timestamp=time.time(), continuations=old.get("continuations", 0),
                         no_progress=old.get("no_progress", 0))
            if stamp["restart"] > expected["max_continuations"]:
                publish(receipt, key, dict(stamp, state="retry_limit"))
                return 74
            # An old continuation record is consumed by a new allocation.
            try:
                data = load(Path(plan["workbook"]))
                verify_identity(plan, data)
                before = progress(run, phase, plan, rows)
                publish(receipt, key, dict(stamp, state="running", progress=before))
                def track(uid, completed):
                    stamp.update(active_uid=uid, completed_fits=completed)
                    publish(receipt, key, dict(stamp, state="running", progress=before))

                for position, row in enumerate(rows):
                    if stop():
                        raise Interrupted
                    if phase == "bootstrap":
                        run_draw(run, plan, row, data, stop, track)
                    else:
                        track(row["uid"], position)
                        execute_unit(run, row, data, expected, stop, phase)
            except Interrupted:
                current = progress(run, phase, plan, rows)
                control = run.state(phase)
                state = ("stopped" if terminated else "walltime") if control == "active" else control
                if current > before:
                    stamp["no_progress"] = 0
                elif state == "walltime":
                    stamp["no_progress"] += 1
                publish(receipt, key, dict(stamp, state=state, progress=current))
                return WALL if state == "walltime" else PAUSED
            except Exception:
                failure = dict(stamp, state="failed", error=traceback.format_exc())
                publish(receipt.with_name(f"{task:05d}.failure.{time.time_ns()}.json"), key, failure)
                publish(receipt, key, failure)
                raise
            publish(receipt, key, dict(stamp, state="done"))
            return 0
    except BlockingIOError:
        print(f"Task {task} already has a worker", file=sys.stderr)
        return 73


def continue_task(run, phase, task, invoke=subprocess.run):
    receipt = run.receipt(phase, task)
    plan = read(run.plan_path(phase))
    options = plan["identity"]["options"]
    key = dict(plan=fingerprint(plan), task=task)
    # Serialize pause/cancel and continuation, then consume the exact allocation receipt.
    with lock(run.control(phase).with_suffix(".lock")), lock(receipt.with_suffix(".lock")):
        if run.state(phase) != "active":
            return PAUSED
        stamp = checked(receipt, key)
        if stamp["state"] != "walltime" or stamp["job"] != job_id() or stamp["restart"] != int(
                os.getenv("SLURM_RESTART_COUNT", "0")):
            return 73
        if (stamp["continuations"] >= options["max_continuations"]
                or stamp["no_progress"] >= options["max_no_progress"]):
            publish(receipt, key, dict(stamp, state="retry_limit"))
            return 74
        if "SLURM_ARRAY_JOB_ID" not in os.environ:
            raise ValueError("Continuation is available only inside the manually submitted SLURM array")
        # Consume the request before the scheduler call. An ambiguous failure requires manual recovery.
        publish(receipt, key, dict(stamp, state="requeue_requested",
                                  continuations=stamp["continuations"] + 1))
        response = invoke(["scontrol", "requeue", stamp["job"]], check=False)
        if response.returncode:
            publish(receipt, key, dict(stamp, state="requeue_failed"))
        return response.returncode


def set_control(run, phase, state):
    if not run.plan_path(phase).exists():
        raise ValueError("Plan the phase first")
    path = run.control(phase)
    with lock(path.with_suffix(".lock")):
        current = run.state(phase)
        if current == "cancelled" and state != "cancelled":
            raise ValueError("Cancelled phases are terminal. Create a new run to restart.")
        write(path, dict(state=state, timestamp=time.time()))


def finalize(run, phase):
    plan = read(run.plan_path(phase))
    data = load(Path(plan["workbook"]))
    verify_identity(plan, data)
    if phase in SELECTION:
        values = [result(run, r) for r in plan["units"]]
        review = reporting.selection(data, plan, values)
    elif phase == "evaluation":
        values = [result(run, r) for r in plan["units"]]
        main_rows, main_values, frozen_rows, frozen_values = [], [], [], []
        for row, value in zip(plan["units"], values, strict=True):
            if row.get("role") == "frozen":
                frozen_rows.append(row)
                frozen_values.append(value)
            else:
                main_rows.append(row)
                main_values.append(value)
        table = pooled(data, main_rows, main_values)
        frozen_table = pooled(data, frozen_rows, frozen_values)
        review = reporting.external(data, plan, table, frozen_table)
    else:
        draws = [checked(run.bootstrap_path(i), dict(plan=fingerprint(plan), iteration=i))
                 for i in plan["units"]]
        review = reporting.bootstrap_report(draws)
    path = run.review_path(phase)
    with lock(path.with_suffix(".lock")):
        reporting.export(run.directory(phase), phase, plan, review)
        if phase in SELECTION:
            reporting.diagnostics(run.directory(phase), plan["units"], values, review)
        publish(path, fingerprint(plan), review)
    print(path)


def status(run, phase):
    plan = read(run.plan_path(phase))
    counts = Counter()
    jobs = set()
    continuations = 0
    plan_hash = fingerprint(plan)
    receipts = {}
    for task in range(array_count(plan)):
        p = run.receipt(phase, task)
        if p.exists():
            receipt = checked(p, dict(plan=plan_hash, task=task))
            receipts[task] = receipt
            counts[receipt["state"]] += 1
            continuations += receipt["continuations"]
            if receipt["state"] in ("running", "requeue_requested", "external_queued"):
                jobs.add(receipt.get("successor", receipt["job"]))
        else:
            counts["pending"] += 1
    runtime = []
    newest = None
    if phase == "bootstrap":
        draws = [checked(run.bootstrap_path(i), dict(plan=plan_hash, iteration=i))
                 for i in plan["units"] if run.bootstrap_path(i).exists()]
        accepted = [row for row in draws if row["status"] == "accepted"]
        complete = len(draws)
        runtime = [row["training_seconds"] for row in accepted]
        complete_ids = {row["iteration"] for row in draws}
        partial = [receipt for task, receipt in receipts.items()
                   if plan["units"][task] not in complete_ids]
        finished_fits = sum(len(r["unit_ids"]) for r in accepted) + sum(
            r.get("completed_fits", 0) for r in partial)
        expected_fits = sum(plan["eligible"]) * plan["identity"]["options"]["outer_folds"] * 8
        unit_count = dict(draws=len(plan["units"]), complete_draws=complete,
                          accepted=len(accepted), rejected=complete - len(accepted),
                          fits=expected_fits, complete_fits=finished_fits)
        latest = max((p for p in run.cache.glob("*/checkpoint.json") if p.is_file()),
                     key=lambda p: p.stat().st_mtime, default=None)
        newest = (latest.stat().st_mtime, str(latest)) if latest else None
    else:
        partial = list(receipts.values())
        for unit_row in plan["units"]:
            p = run.unit_path(unit_row["uid"])
            cp = p.with_name("checkpoint.json")
            if cp.exists() and (newest is None or cp.stat().st_mtime > newest[0]):
                newest = cp.stat().st_mtime, str(cp)
            if p.exists():
                runtime.append(result(run, unit_row)["seconds"])
        complete = len(runtime)
        unit_count = dict(fits=len(plan["units"]), complete_fits=complete)
    seen = set()
    for label, state in (("running_fits", "running"), ("failed_fits", "failed")):
        active = {r["active_uid"] for r in partial if r["state"] == state and r.get("active_uid")}
        unit_count[label] = sum(not run.unit_path(uid).exists() for uid in active - seen)
        seen.update(active)
    unit_count["pending_fits"] = (unit_count["fits"] - unit_count["complete_fits"]
                                  - unit_count["running_fits"] - unit_count["failed_fits"])
    pending = len(plan["units"]) - complete
    print(json.dumps(dict(phase=phase, state=run.state(phase), tasks=dict(counts), counts=unit_count,
                          pending_plan_units=pending, jobs=sorted(jobs), continuations=continuations,
                          last_checkpoint=newest[1] if newest else None,
                          remaining_training_seconds_estimate=pending * float(np.median(runtime))
                          if runtime else None),
                     indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "array", "work", "continue", "status",
                                           "finalize", "approve", "pause", "resume", "cancel"))
    parser.add_argument("phase", choices=PHASES)
    parser.add_argument("run")
    parser.add_argument("--workbook", type=Path, default=WORKBOOK)
    parser.add_argument("--task", type=int)
    parser.add_argument("--seconds", type=float, help="Local interruption test only")
    args = parser.parse_args()
    run = Run(args.run)
    phase = args.phase
    if args.seconds is not None and ("SLURM_JOB_ID" in os.environ or args.action != "work"):
        parser.error("--seconds is for a local worker test only")
    if args.action == "plan":
        make_plan(run, phase, args.workbook, read(CONFIG))
    elif args.action == "array":
        print(f"0-{array_count(read(run.plan_path(phase)))-1}")
    elif args.action in ("work", "continue"):
        if args.task is None:
            parser.error("--task is required")
        return (worker(run, phase, args.task, args.seconds) if args.action == "work"
                else continue_task(run, phase, args.task))
    elif args.action == "finalize":
        finalize(run, phase)
    elif args.action == "approve":
        plan = read(run.plan_path(phase))
        review = checked(run.review_path(phase), fingerprint(plan))
        write(run.approval_path(phase), dict(phase=phase, review=fingerprint(review)))
    elif args.action == "status":
        status(run, phase)
    else:
        set_control(run, phase, {"pause": "paused", "resume": "active", "cancel": "cancelled"}[args.action])
    return 0


if __name__ == "__main__":
    sys.exit(main())
