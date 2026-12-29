from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from src import experiment_planner, worker
from src.benchmark import ADAM_RATES
from src.bootstrap import paired_oof
from src.common import read
from src.evaluation import fit as fit_qnn
from src.matched_mlp import fit as fit_mlp
from src.optimizers import Interrupted
from src.qnn_architectures import Candidate
from src.reuse import HOME, SOURCE09, exp09
from test_infrastructure import synthetic


class MatchedBenchmarkTests(unittest.TestCase):
    def test_screen_has_identical_partitions_and_budget(self):
        data = synthetic()
        families = ("benchmark", "optimizer", "initialization", "topology", "encoding")
        with TemporaryDirectory(dir=HOME / "tests") as directory:
            root = Path(directory)
            with (
                patch("src.experiment_planner.HOME", root),
                patch.object(exp09()["data"], "load", return_value=data),
            ):
                plan = experiment_planner.build(None, "fixture", "screen", families,
                                                workbook=root / "fixture.xlsx")
        by_model = {}
        primary_by_model = {}
        for row in plan["units"]:
            k = row["key"]
            by_model.setdefault(k["model"], Counter())[k["parts"], k["seed"], k["target"]] += 1
            if k["primary_adam"]:
                primary_by_model.setdefault(k["model"], Counter())[
                    k["parts"], k["seed"], k["target"], k["candidate"]["lr"]
                ] += 1
                if k["model"] == "candidate":
                    self.assertEqual(k["candidate"]["optimizer"], "adam")
        self.assertEqual(by_model["candidate"], by_model["mlp_pca"])
        self.assertEqual(primary_by_model["candidate"], primary_by_model["mlp_pca"])
        self.assertEqual(sum(primary_by_model["candidate"].values()), 25 * 5 * 3 * 3 * 2)
        self.assertEqual(len({r["uid"] for r in plan["units"]}), len(plan["units"]))
        self.assertEqual(len(ADAM_RATES), 25)

    def test_qng_and_mlp_resume_from_completed_update(self):
        data = synthetic(16)
        parts = (np.arange(8), np.arange(8, 12), np.arange(12, 16))
        options = dict(read(SOURCE09 / "configs" / "experiment09.json"), checkpoint_every=1)
        for trainer, candidate in (
            (fit_qnn, Candidate(layers=1, optimizer="qng", lr=.01)),
            (fit_mlp, dict(mlp_width=32, mlp_alpha=10., lr=.01)),
        ):
            with self.subTest(trainer=trainer.__module__), TemporaryDirectory(dir=HOME / "tests") as directory:
                root = Path(directory)
                full = worker.Checkpoint(root / "full.json", "full")
                resume = worker.Checkpoint(root / "resume.json", "resume")
                expected = trainer(data, parts, candidate, 42, 2, options, full, lambda: False)
                with self.assertRaises(Interrupted):
                    trainer(data, parts, candidate, 42, 2, options, resume,
                            lambda: (resume.load() or {}).get("epoch", 0) >= 1)
                actual = trainer(data, parts, candidate, 42, 2, options, resume, lambda: False)
                np.testing.assert_array_equal(expected["pred"], actual["pred"])
                self.assertEqual(actual["epochs"], 2)
                if trainer is fit_qnn:
                    self.assertEqual(actual["metric_sample_evaluations"], 16)

    def test_identical_probabilities_give_zero_paired_interval(self):
        data = synthetic(16)
        p = {"g": np.full(16, .4), "m": np.full(16, .3)}
        predicted = {("optimized", 42): p, ("mlp_pca", 42): p}
        result = paired_oof(data, predicted, [42], dict(bootstrap_seed=1, n_bootstrap=40))
        self.assertEqual(result["contrasts"][0]["ci"], [0., 0.])
