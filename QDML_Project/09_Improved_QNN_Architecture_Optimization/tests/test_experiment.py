import importlib.util
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import pandas as pd

from experiment09 import bootstrap, evaluation, worker
from experiment09.checkpoints import Checkpoint
from experiment09.circuits import Config, circuit, initialize, resources
from experiment09.controller import cycle
from experiment09.data import Data, from_frame, load, preprocessing, WORKBOOK
from experiment09.splits import crossfit, nested, validate
from experiment09.storage import HOME, checked, fingerprint, publish, read, write
from experiment09.training import fit, Interrupted, schedule


def synthetic(n=60):
    rng = np.random.RandomState(19)
    return Data(rng.normal(size=(n, 12)), np.tile([0, 1, 1, 0], n // 4),
                np.tile([0, 1, 0, 1], n // 4), np.array([f"P{i}" for i in range(n)]))


class ScientificTests(unittest.TestCase):
    def test_target_definitions(self):
        df = pd.DataFrame({"name": ["A_GSM", "B_GBM"], "Edema": ["Y", "N"], "f": [1, None]})
        data = from_frame(df, ["f"])
        np.testing.assert_array_equal(data.y, [1, 0])
        np.testing.assert_array_equal(data.d, [1, 0])
        with self.assertRaises(ValueError):
            from_frame(pd.concat([df, df]), ["f"])

    def test_preprocessing_leakage(self):
        data = synthetic()
        train, stop, test = np.arange(36), np.arange(36, 48), np.arange(48, 60)
        data.X[4, 0] = np.nan
        base = preprocessing("pca").fit(data.X[train])
        x_ref = base.transform(data.X[train])
        data.X[np.r_[stop, test]] = 99999
        other = preprocessing("pca").fit(data.X[train])
        self.assertEqual(base["pca"].n_samples_, len(train))
        np.testing.assert_array_equal(base["simpleimputer"].statistics_,
                                      other["simpleimputer"].statistics_)
        np.testing.assert_array_equal(x_ref, other.transform(data.X[train]))

    def test_real_patient_split_preflight_without_training(self):
        cfg = read(worker.CONFIG)
        data = load(WORKBOOK)
        self.assertEqual((len(data.d), int(data.d.sum()), int(data.y.sum())), (183, 161, 83))
        self.assertTrue(np.isfinite(data.X).all())
        outer = crossfit(data, 5, cfg["split_seed"])
        triples = list(nested(data, cfg))
        self.assertEqual(len(triples), 15)
        for k, _, parts in triples:
            validate(data, (*parts, outer[k][1]))
        plan = worker.selection_plan(data, cfg, {}, "phase_a", {})
        self.assertEqual(len(plan), 540)
        self.assertEqual(len({r["uid"] for r in plan}), 540)

    def test_bootstrap_draw_group_identity(self):
        data = synthetic(120)
        cfg = read(worker.CONFIG)
        idx, sample, folds, reason = bootstrap.draw(data, 0, cfg)
        self.assertIsNone(reason)
        self.assertEqual(len(folds), 5)
        self.assertLess(len(set(sample.patients)), len(data.d))
        np.testing.assert_array_equal(idx, bootstrap.draw(data, 0, cfg)[0])
        predictions = {name: (np.full(120, .5), np.full(120, .5))
                       for name in worker.MODELS}
        result = evaluation.compare(sample, predictions)
        self.assertTrue(all(r["theta"] == 0 for r in result["differences"].values()))

    def test_circuit_encoding_and_initialization(self):
        cfg = Config()
        other = Config(std=.05, reupload=True)
        w = initialize(cfg, 42)
        self.assertEqual(w.shape, (3, 4, 3))
        np.testing.assert_array_equal(w / 2, initialize(other, 42))
        self.assertFalse(np.array_equal(w, initialize(cfg, 123)))
        once = resources(cfg, circuit(cfg, 3), w, 4)
        many = resources(other, circuit(other, 3), w, 4)
        self.assertEqual(once["parameters"], many["parameters"])
        self.assertEqual(once["gates"]["CNOT"], many["gates"]["CNOT"])
        self.assertEqual(many["gates"]["RY"] - once["gates"]["RY"], 8)
        self.assertEqual([schedule(Config(layerwise=True), e, 30) for e in (0, 30, 60)],
                         [(1, 0), (2, 1), (3, 0)])

    def test_exact_resume_and_historical_baseline(self):
        cfg = read(worker.CONFIG)
        cfg.update(checkpoint_every=1, stage_epochs=1, patience=2)
        data = synthetic(24)
        parts = (np.arange(12), np.arange(12, 18), np.arange(18, 24))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            for qcfg in (Config(), Config(layerwise=True), Config(reupload=True)):
                full = fit(data, parts, qcfg, 42, 5, cfg, Checkpoint(path / "full.json", {"x": 1}),
                           lambda: False)
                # Fresh path for each architecture. Stop after two completed updates.
                checkpoint = Checkpoint(path / "resume.json", {"x": 2})
                with self.assertRaises(Interrupted):
                    fit(data, parts, qcfg, 42, 5, cfg, checkpoint,
                        lambda: (checkpoint.load() or {}).get("epoch", 0) >= 2)
                state = checkpoint.load()
                self.assertEqual(state["epoch"], 2)
                self.assertIsNotNone(state["adam"])
                resumed = fit(data, parts, qcfg, 42, 5, cfg, checkpoint, lambda: False)
                np.testing.assert_array_equal(full["pred"], resumed["pred"])
                self.assertEqual(full["history"], resumed["history"])
                self.assertEqual(full["best_epoch"], resumed["best_epoch"])
                self.assertEqual(full["convergence"], resumed["convergence"])
                (path / "full.json").unlink()
                (path / "resume.json").unlink()

            spec = importlib.util.spec_from_file_location(
                "historical07", HOME.parent / "07_QNN_PCA_Optimization" / "common.py")
            historical = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(historical)
            ref_cfg = dict(components=4, layers=3, epochs=120, lr=.05)
            small_train, small_test = np.arange(8), np.arange(8, 12)
            expected, *_ = historical.fit_predict(data.X[small_train], data.y[small_train],
                                                 data.X[small_test], ref_cfg, 42)
            actual = fit(data, (small_train, None, small_test), Config(), 42, 120, cfg,
                         Checkpoint(path / "baseline.json", {"model": "historical"}),
                         lambda: False)
            self.assertEqual(actual["epochs"], 120)
            np.testing.assert_allclose(actual["pred"], expected, rtol=0, atol=1e-12)
            print(f"Synthetic historical 120-epoch fit: {actual['seconds']:.3f} s")


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run = worker.Run("test")
        self.run.root = Path(self.tmp.name) / "results"
        self.run.cache = Path(self.tmp.name) / "checkpoints"

    def test_checkpoint_identity_integrity(self):
        path = self.run.cache / "a.json"
        cp = Checkpoint(path, {"seed": 42})
        cp.save({"epoch": 4, "stale": 2})
        self.assertEqual(cp.load()["stale"], 2)
        with self.assertRaises(ValueError):
            Checkpoint(path, {"seed": 1}).load()
        damaged = read(path)
        damaged["value"]["epoch"] = 99
        write(path, damaged)
        with self.assertRaises(ValueError):
            cp.load()
        self.assertEqual(list(path.parent.iterdir()), [path])

    def test_phase_dependency(self):
        with self.assertRaises(FileNotFoundError):
            worker.prerequisite(self.run, "phase_a")
        plan = {"identity": {}}
        write(self.run.plan_path("phase_a"), plan)
        review = {"ranking": {}}
        publish(self.run.review_path("phase_a"), fingerprint(plan), review)
        with self.assertRaises(FileNotFoundError):
            worker.prerequisite(self.run, "phase_a")
        write(self.run.approval_path("phase_a"), dict(phase="phase_a", review="wrong"))
        with self.assertRaises(ValueError):
            worker.prerequisite(self.run, "phase_a")
        write(self.run.approval_path("phase_a"), dict(phase="phase_a", review=fingerprint(review)))
        self.assertEqual(worker.prerequisite(self.run, "phase_a"), review)

    def test_worker_walltime_failure_and_recovery(self):
        data = synthetic()
        cfg = read(worker.CONFIG)
        tr, te = np.arange(48), np.arange(48, 60)
        ident = {"options": cfg}
        rows = [worker.unit(ident, data, (tr, None, te), Config(), s, 4,
                            0, 0, "g", "selection") for s in (1, 42)]
        plan = dict(phase="phase_a", workbook="synthetic.xlsx", identity=ident, units=rows, chunk=2)
        write(self.run.plan_path("phase_a"), plan)
        calls = []

        def fake_fit(data, parts, cfg, seed, epochs, opts, cp, stop):
            calls.append(seed)
            self.assertFalse(stop())
            if seed == 42 and calls.count(42) == 1:
                raise RuntimeError("simulated failure")
            return {"pred": [.5] * len(parts[-1]), "seconds": .01}

        with patch.object(worker, "load", return_value=data), patch.object(worker, "identity", return_value=ident):
            self.assertEqual(worker.worker(self.run, "phase_a", 0, 0), worker.WALL)
            with patch.object(worker, "fit", side_effect=fake_fit):
                with self.assertRaisesRegex(RuntimeError, "simulated"):
                    worker.worker(self.run, "phase_a", 0, 120)
                self.assertEqual(worker.worker(self.run, "phase_a", 0, 120), 0)
                self.assertEqual(worker.worker(self.run, "phase_a", 0, 120), 0)
        self.assertEqual(calls, [1, 42, 42])

    def test_two_minute_worker_checkpoint_simulation(self):
        data = synthetic(24)
        cfg = dict(read(worker.CONFIG), checkpoint_every=1)
        ident = {"options": cfg}
        parts = (np.arange(12), np.arange(12, 18), np.arange(18, 24))
        row = worker.unit(ident, data, parts, Config(), 42, 4, 0, 0, "g", "selection")
        plan = dict(phase="phase_a", workbook="synthetic.xlsx", identity=ident, units=[row], chunk=1)
        write(self.run.plan_path("phase_a"), plan)
        cp = Checkpoint(self.run.unit_path(row["uid"]).with_name("checkpoint.json"), row["key"])

        def simulated_time():
            return 121 if (cp.load() or {}).get("epoch", 0) >= 2 else 0

        import time
        with patch.object(worker, "load", return_value=data), patch.object(worker, "identity", return_value=ident):
            with patch.object(worker, "time", SimpleNamespace(monotonic=simulated_time, time=time.time,
                                                             time_ns=time.time_ns)):
                self.assertEqual(worker.worker(self.run, "phase_a", 0, 120), worker.WALL)
            self.assertEqual(cp.load()["epoch"], 2)
            self.assertEqual(worker.worker(self.run, "phase_a", 0, 120), 0)
            self.assertEqual(worker.result(self.run, row)["epochs"], 4)

    def test_paired_bootstrap_worker_reuses_single_draw(self):
        data = synthetic(120)
        cfg = read(worker.CONFIG)
        plan = {"identity": {"options": cfg},
                "frozen": {"config": Config().as_dict(), "epochs": {"g": 4, "m": 4}}}
        calls = []

        def fake_fit(run, row, sample, options, stop, phase):
            calls.append(row["key"])
            self.assertEqual(sample.identity(), row["key"]["sample"])
            return {"pred": [.5] * len(row["parts"][-1]), "seconds": .1}

        with patch.object(worker, "execute_unit", side_effect=fake_fit):
            first = worker.run_draw(self.run, plan, 0, data, lambda: False)
            second = worker.run_draw(self.run, plan, 0, data, lambda: False)
        self.assertEqual(first, second)
        self.assertEqual(first["status"], "accepted")
        self.assertEqual(len(calls), 40)
        self.assertEqual(len({r["split"] for r in calls}), 5)
        self.assertEqual(len({r["sample"] for r in calls}), 1)
        self.assertTrue(all(d["theta"] == 0 for d in first["inference"]["differences"].values()))

    def test_complete_phase_planning_and_reporting_on_synthetic_records(self):
        data = synthetic(120)
        cfg = dict(read(worker.CONFIG), outer_folds=2, inner_folds=2, chunk_size=1000,
                   n_bootstrap=1)
        ident = {"options": cfg}

        def fast_fit(data, parts, config, seed, epochs, options, cp, stop):
            curve = dict(train=.65, validation=.68, gradient={"norm": .2, "rms": .1})
            return dict(pred=np.where(data.y[parts[-1]] == 1, .6, .4).tolist(),
                        best_epoch=1, seconds=.01, epochs=1, convergence="budget_reached",
                        initial_gradient=[.1], final_gradient={"norm": .1, "rms": .1},
                        history=[curve], resources={"parameters": config.layers * config.qubits * 3,
                                                    "depth": config.layers, "gates": {"CNOT": 4}})

        with patch.object(worker, "load", return_value=data), \
                patch.object(worker, "identity", return_value=ident), \
                patch.object(worker, "fit", side_effect=fast_fit):
            for phase in worker.PHASES:
                worker.make_plan(self.run, phase, Path("synthetic.xlsx"), cfg)
                plan = read(self.run.plan_path(phase))
                for task in range(worker.array_count(plan)):
                    self.assertEqual(worker.worker(self.run, phase, task, 120), 0)
                worker.finalize(self.run, phase)
                review = checked(self.run.review_path(phase), fingerprint(plan))
                self.assertTrue((self.run.directory(phase) / "comparison.png").is_file())
                if phase in worker.SELECTION:
                    self.assertTrue((self.run.directory(phase) / "diagnostics.png").is_file())
                    self.assertEqual(len(review["ranking"]), 2)
                if phase == "evaluation":
                    self.assertIn("frozen_point_estimate", review)
                    self.assertEqual(len(review["by_seed"]), 5)
                if phase == "bootstrap":
                    self.assertEqual(review["n_accepted"], 1)
                    self.assertEqual(len(review["differences"]), 3)
                write(self.run.approval_path(phase), dict(phase=phase, review=fingerprint(review)))

    def test_requeue_is_single_and_pause_blocks_it(self):
        opts = read(worker.CONFIG)
        plan = {"identity": {"options": opts}, "units": [0], "chunk": 1}
        write(self.run.plan_path("phase_a"), plan)
        receipt = self.run.receipt("phase_a", 0)
        key = dict(plan=fingerprint(plan), task=0)
        wall = dict(state="walltime", job="12_0", restart=0, continuations=0, no_progress=0)
        publish(receipt, key, wall)
        calls = []

        def fake_scheduler(args, **kwargs):
            calls.append(args)
            return SimpleNamespace(returncode=0)

        with patch.dict(os.environ, SLURM_ARRAY_JOB_ID="12", SLURM_ARRAY_TASK_ID="0",
                        SLURM_RESTART_COUNT="0"):
            worker.set_control(self.run, "phase_a", "paused")
            self.assertEqual(worker.continue_task(self.run, "phase_a", 0, fake_scheduler), worker.PAUSED)
            worker.set_control(self.run, "phase_a", "active")
            self.assertEqual(worker.continue_task(self.run, "phase_a", 0, fake_scheduler), 0)
            self.assertEqual(worker.continue_task(self.run, "phase_a", 0, fake_scheduler), 73)
            publish(receipt, key, dict(wall, no_progress=opts["max_no_progress"]))
            self.assertEqual(worker.continue_task(self.run, "phase_a", 0, fake_scheduler), 74)
        self.assertEqual(calls, [["scontrol", "requeue", "12_0"]])

    def test_external_controller_does_not_submit_twice(self):
        opts = read(worker.CONFIG)
        plan = {"identity": {"options": opts}, "units": [0], "chunk": 1}
        write(self.run.plan_path("phase_a"), plan)
        key = dict(plan=fingerprint(plan), task=0)
        publish(self.run.receipt("phase_a", 0), key,
                dict(state="walltime", job="12_0", restart=0, continuations=0, no_progress=0))
        submitted = []

        def fake_scheduler(command, **kwargs):
            if command[0] == "sbatch":
                submitted.append(command)
                return SimpleNamespace(returncode=0, stdout="13\n", stderr="")
            return SimpleNamespace(stdout="13_0\n" if submitted else "")

        self.assertTrue(cycle(self.run, "phase_a", "12", fake_scheduler))
        self.assertTrue(cycle(self.run, "phase_a", "12", fake_scheduler))
        self.assertEqual(len(submitted), 1)
