"""Synthetic fixtures exercise mechanics only; no GBM/GSM training or SLURM commands."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import os
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

from src import analysis, bootstrap, experiment_planner, worker
from src.common import HOME, checked, digest, read, source_hashes
from src.dataset_audit import audit
from src.evaluation import fit
from src.exp09_results_parser import parse
from src.hyperparameter_importance import empirical_anova, analyze, budget_predictiveness
from src.initialization import initialize
from src.optimizers import minimize_joint, Interrupted
from src.preprocessing import preprocessing
from src.qnn_architectures import Candidate, circuit, initial_weights, resources
from src.reuse import SOURCE09, exp09
from src.surrogate_validation import validate_surrogate
from src.visualizations import plot_results


def synthetic(n=80):
    rng=np.random.RandomState(42)
    return exp09()["data"].Data(rng.normal(size=(n,12)),np.tile([0,1,1,0],n//4),
                                np.tile([0,1],n//2),np.array([f"S{i}" for i in range(n)]))


def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,allow_nan=False),encoding="utf-8")


class Fixture:
    def __init__(self,root):
        self.source=root/"source09"
        self.run="fixture"
        self.modules=exp09()
        self.data=synthetic()
        for file in (SOURCE09/"experiment09").glob("*.py"):
            destination=self.source/"experiment09"/file.name
            destination.parent.mkdir(parents=True,exist_ok=True)
            destination.write_bytes(file.read_bytes())
        self.options=read(SOURCE09/"configs"/"experiment09.json")
        self.options.update(outer_folds=2,inner_folds=2,seeds=[1,42],learning_rates=[.01,.05])
        dump(self.source/"configs"/"experiment09.json",self.options)
        (self.source/"requirements.txt").write_bytes((SOURCE09/"requirements.txt").read_bytes())
        self.workbook=root/"workbook.placeholder"
        self.workbook.touch()
        ident=self.modules["worker"].identity(self.data,self.options)
        self.plan=dict(phase="phase_a",identity=ident,workbook=str(self.workbook),chunk=10,upstream={},
                       units=self.modules["worker"].selection_plan(self.data,self.options,ident,"phase_a",{}))
        self.directory=self.source/"results"/self.run/"phase_a"
        dump(self.directory/"plan.json",self.plan)

    def complete(self):
        results=[]
        for row in self.plan["units"]:
            k=row["key"]
            labels=self.data.target(k["target"])[row["parts"][-1]]
            p=np.where(labels==1,.6,.4)
            value=dict(pred=p.tolist(),seconds=1.,best_epoch=2,epochs=4,
                       history=[dict(gradient=dict(norm=.1,rms=.01))],initial_gradient=[.1,.2],
                       final_gradient=dict(norm=.1,rms=.01),
                       resources=dict(parameters=36),convergence="budget_reached")
            path=self.source/"checkpoints"/self.run/row["uid"]/"result.json"
            dump(path,dict(key=k,checksum=digest(value),value=value))
            results.append(value)
        review=self.modules["worker"].reporting.selection(self.data,self.plan,results)
        dump(self.directory/"review.json",dict(key=digest(self.plan),checksum=digest(review),value=review))
        dump(self.directory/"approval.json",dict(phase="phase_a",review=digest(review)))

    def parsed(self):
        with patch("src.exp09_results_parser.exp09",return_value=self.modules), \
                patch.object(self.modules["data"],"load",return_value=self.data):
            return parse(self.source,self.run,self.workbook)


class ParserTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.fixture=Fixture(Path(self.temp.name))

    def test_missing_complete_and_source_aggregation(self):
        before=self.fixture.parsed()
        self.assertTrue(all(r["status"]=="missing" for r in before["units"]))
        self.assertEqual(before["status"],"INSUFFICIENT_RESULTS")
        self.fixture.complete()
        after=self.fixture.parsed()
        self.assertEqual(after["phases"]["phase_a"]["status"],"complete")
        self.assertTrue(after["phases"]["phase_a"]["approved"])
        self.assertFalse(after["discrepancies"])
        self.assertEqual(len(after["pooled"]),8)
        for row in after["pooled"]:
            self.assertAlmostEqual(row["combined"],-np.log(.6))
            self.assertEqual(row["AUC_g"],1.)
        self.assertEqual(after["status"],"INSUFFICIENT_RESULTS")
        with self.assertRaises(FileNotFoundError):
            experiment_planner.validated_analysis(HOME/"tests"/"nonexistent.json")

    def test_corrupt_duplicate_and_failed_records_are_visible(self):
        self.fixture.complete()
        row=self.fixture.plan["units"][0]
        path=self.fixture.source/"checkpoints"/self.fixture.run/row["uid"]/"result.json"
        record=read(path)
        record["value"]["pred"][0]=float("inf")
        # Write Infinity deliberately to simulate malformed third-party output.
        path.write_text(json.dumps(record),encoding="utf-8")
        result=self.fixture.parsed()
        self.assertTrue(result["discrepancies"])
        self.assertEqual(result["units"][0]["status"],"inconsistent")
        self.fixture.plan["units"].append(self.fixture.plan["units"][1])
        dump(self.fixture.directory/"plan.json",self.fixture.plan)
        result=self.fixture.parsed()
        self.assertTrue(any("Duplicate training" in r.get("reason","") for r in result["units"]))
        missing=self.fixture.plan["units"][2]
        missing_path=self.fixture.source/"checkpoints"/self.fixture.run/missing["uid"]/"result.json"
        missing_path.unlink()
        failure=dict(state="failed",active_uid=missing["uid"],error="fixture failure")
        dump(self.fixture.directory/"tasks"/"0.failure.1.json",
             dict(key=dict(plan=digest(self.fixture.plan)),checksum=digest(failure),value=failure))
        result=self.fixture.parsed()
        self.assertTrue(result["failures"])
        self.assertTrue(any(r["status"]=="failed" for r in result["units"]))

    def test_outer_test_leakage_rejected(self):
        row=self.fixture.plan["units"][0]
        outer=self.fixture.modules["splits"].crossfit(self.fixture.data,2,42)[0][1]
        row["parts"][0][0]=int(outer[0])
        parts=tuple(np.asarray(p) for p in row["parts"])
        row["key"]["split"]=self.fixture.modules["splits"].split_id(self.fixture.data,parts)
        row["uid"]=digest(row["key"])
        dump(self.fixture.directory/"plan.json",self.fixture.plan)
        result=self.fixture.parsed()
        self.assertTrue(any("Outer-test" in r.get("reason","") for r in result["units"]))

    def test_lightweight_stage_a_end_to_end_and_fixture_plots(self):
        self.fixture.complete()
        with TemporaryDirectory(dir=HOME/"tests") as directory:
            out=Path(directory)
            with patch("src.exp09_results_parser.exp09",return_value=self.fixture.modules), \
                 patch.object(self.fixture.modules["data"],"load",return_value=self.fixture.data), \
                 patch("src.dataset_audit.audit",return_value={"complete":True,"scope":"synthetic_fixture"}), \
                 patch("src.analysis.HOME",out):
                report=analysis.run_analysis(self.fixture.source,self.fixture.run,self.fixture.workbook)
            self.assertEqual(report["status"],"INSUFFICIENT_RESULTS")
            self.assertTrue((out/"reports"/"EXP09_ANALYSIS_READINESS.md").exists())
            self.assertAlmostEqual(report["validated_internal_rankings"]["phase_a"]["0"][0]["score"],-np.log(.6))
            figures=plot_results(self.fixture.parsed(),out/"fixture_figures",fixture=True)
            self.assertEqual(len(figures),3)
            self.assertTrue(all(Path(p).stat().st_size>1000 for p in figures))


class MethodTests(unittest.TestCase):
    def test_reviewed_screen_plan_has_exact_fit_count(self):
        data=synthetic()
        config=exp09()["worker"].Config().as_dict()
        ranked={"ranking":{str(o):[dict(config=config,combined=.5,epochs={"g":10,"m":8})]
                           for o in range(5)}}
        report=dict(status="READY_FOR_REVIEW",source=str(SOURCE09),workbook="synthetic.placeholder",
                    phases={p:dict(review=ranked) for p in ("phase_c","phase_d1","phase_d2")})
        with TemporaryDirectory(dir=HOME/"tests") as directory:
            root=Path(directory)
            # The production gate is separately tested to reject incomplete evidence.
            # Here a reviewed synthetic analysis exercises only deterministic planning.
            with patch("src.experiment_planner.HOME",root), \
                 patch("src.experiment_planner.validated_analysis",return_value=report), \
                 patch.object(exp09()["data"],"load",return_value=data):
                plan=experiment_planner.build(root/"analysis.json","fixture","screen",
                                              ("initialization","topology"))
            self.assertEqual(len(plan["units"]),270)
            self.assertEqual(len({r["uid"] for r in plan["units"]}),270)
            self.assertTrue(all(r["key"]["candidate"]["model"]=="pca" for r in plan["units"]))
            self.assertTrue(all("reupload" not in r["key"]["candidate"] for r in plan["units"]))
            self.assertEqual(plan["encoding_policy"], "single_stage")

    def test_single_encoding_for_every_architecture_and_progressive_depth(self):
        import pennylane as qml
        x = np.array([.2, -.3, .4, .1])
        for layers in (1, 2, 3, 4):
            for topology in ("strong_default", "linear_cnot"):
                for encoding in ("RY", "RX", "IQP"):
                    cfg = Candidate(layers=layers, topology=topology, encoding=encoding)
                    weights = initial_weights(cfg, 42)
                    for active in range(1, layers + 1):
                        node = circuit(cfg, active)
                        tape = qml.workflow.construct_tape(node)(weights, x)
                        names = [op.name for op in tape.operations]
                        with self.subTest(layers=layers, topology=topology, encoding=encoding, active=active):
                            if encoding in ("RY", "RX"):
                                self.assertEqual(names.count("AngleEmbedding"), 1)
                                self.assertEqual(names[0], "AngleEmbedding")
                                np.testing.assert_array_equal(tape.operations[0].data[0], x)
                                tail = names[1:]
                            else:
                                self.assertEqual(names[:14], ["Hadamard"] * 4 + ["RZ"] * 4 + ["IsingZZ"] * 6)
                                tail = names[14:]
                            self.assertTrue(set(tail) <= {"StronglyEntanglingLayers", "Rot", "CNOT"})
                            self.assertEqual(resources(cfg, node, weights, 4)["encoding_stages"], 1)

    def test_reuploading_is_rejected_in_new_candidates(self):
        config = exp09()["worker"].Config().as_dict()
        converted = Candidate.from_mapping(config)
        self.assertNotIn("reupload", converted.as_dict())
        config["reupload"] = True
        with self.assertRaisesRegex(ValueError, "single data encoding"):
            Candidate.from_mapping(config)
        with self.assertRaises(TypeError):
            Candidate(reupload=True)
        variants = experiment_planner.variants(Candidate(), ("initialization", "optimizer", "topology", "encoding"))
        self.assertEqual(len(variants), 7)
        self.assertTrue(all("reupload" not in row.as_dict() for row in variants))
        self.assertEqual(len(variants) * 5 * 3 * 3 * 2, 630)

    def test_baseline_uses_eligible_source_without_changing_its_epochs(self):
        baseline = exp09()["worker"].Config().as_dict()
        repeated = dict(baseline, reupload=True)
        progressive = dict(baseline, layerwise=True)
        ranks = {
            "phase_c": [dict(config=baseline, combined=.5, epochs={"g":10,"m":8})],
            "phase_d1": [dict(config=repeated, combined=.1, epochs={"g":99,"m":99}),
                         dict(config=baseline, combined=.5, epochs={"g":10,"m":8})],
            "phase_d2": [dict(config=progressive, combined=.4, epochs={"g":70,"m":75})]}
        report = {"phases": {p: {"review": {"ranking": {str(o): rows for o in range(5)}}}
                             for p, rows in ranks.items()}}
        winners = experiment_planner.source_winners(report)
        for winner in winners.values():
            self.assertFalse(winner["config"]["reupload"])
            self.assertEqual(winner["source_phase"], "phase_d2")
            self.assertEqual(winner["epochs"], {"g":70,"m":75})
        self.assertTrue(report["phases"]["phase_d1"]["review"]["ranking"]["0"][0]["config"]["reupload"])

    def test_historical_d1_can_report_improvement_or_deterioration(self):
        base = exp09()["worker"].Config().as_dict()
        for change, expected in ((-.1, "lower_logloss"), (.1, "higher_logloss")):
            rows = []
            for seed in (1,42):
                for enabled in (False,True):
                    config = dict(base, reupload=enabled)
                    loss = .5 + (change if enabled else 0)
                    rows.append(dict(phase="phase_d1", configuration_id=digest(config), configuration=config,
                                     outer=0, seed=seed, combined=loss, LL_g=loss, LL_m=loss, runtime=1.))
            parsed = dict(pooled=rows, phases={"phase_d1":{"status":"complete"}})
            output = analyze(parsed)
            self.assertEqual(output["exp09_d1_assessment"]["comparisons"][0]["validation_direction"], expected)

    def test_experiment09_source_is_unchanged(self):
        snapshot=read(HOME/"reports"/"EXP09_SOURCE_SHA256.json")
        for name,expected in snapshot.items():
            self.assertEqual(hashlib.sha256((SOURCE09/name).read_bytes()).hexdigest(),expected)

    def test_anova_factorial_and_confounded_support(self):
        points=[dict(configuration=dict(lr=lr,layers=layer),combined=lr)
                for lr in (1,2,3) for layer in (1,2)]
        result=empirical_anova(points,("lr","layers"))
        self.assertAlmostEqual(result["first_order"]["lr"],1.)
        self.assertAlmostEqual(result["first_order"]["layers"],0.)
        self.assertEqual(empirical_anova(points[:-1],("lr","layers"))["status"],"NON_FACTORIAL_SUPPORT")
        self.assertEqual(validate_surrogate([[i] for i in range(8)],range(8),range(8))["status"],
                         "INSUFFICIENT_CONFIGURATIONS")
        self.assertFalse(budget_predictiveness([])["hyperband_enabled"])

    def test_preprocessing_isolation_and_real_dataset_preflight(self):
        report=audit()
        self.assertEqual((report["rows"],report["shape"],report["patients_unique"]),(183,[183,12],183))
        self.assertTrue(report["complete"])
        sample=synthetic()
        train=np.arange(50)
        base=preprocessing().fit(sample.X[train])
        expected=base.transform(sample.X[train])
        sample.X[50:]=999999
        other=preprocessing().fit(sample.X[train])
        np.testing.assert_array_equal(expected,other.transform(sample.X[train]))
        sample.X[0,0]=np.nan
        with self.assertRaises(ValueError):
            preprocessing().fit(sample.X)

    def test_patient_grouped_paired_bootstrap(self):
        sample=synthetic(120)
        options=read(SOURCE09/"configs"/"experiment09.json")
        def predict(data,folds):
            for parts in folds:
                exp09()["splits"].validate(data,parts)
            return {name:(np.full(len(data.y),.5),np.full(len(data.y),.5))
                    for name in ("optimized","exp09","pca07","mlp")}
        one=bootstrap.one_draw(sample,0,options,predict)
        two=bootstrap.one_draw(sample,0,options,predict)
        self.assertEqual(one,two)
        self.assertEqual(bootstrap.summarize([one])["differences"]["mlp"]["ci"],[0.,0.])

    def test_moment_matching_and_circuit_controls(self):
        beta=initialize((100000,),42,family="beta_standardized",std=.05)
        self.assertAlmostEqual(float(beta.mean()),0.,delta=.001)
        self.assertAlmostEqual(float(beta.std()),.05,delta=.001)
        cfg=Candidate()
        np.testing.assert_array_equal(initial_weights(cfg,42),exp09()["training"].initialize(
            exp09()["worker"].Config(),42))
        weights=initial_weights(cfg,42)
        x=np.array([.2,-.3,.4,.1])
        expected=exp09()["training"].circuit(exp09()["worker"].Config(),3)(weights,x)
        self.assertAlmostEqual(float(circuit(cfg,3)(weights,x)),float(expected),places=13)
        for topology in ("strong_default","linear_cnot"):
            for encoding in ("RY","RX","IQP"):
                alt=replace(cfg,topology=topology,encoding=encoding)
                node=circuit(alt,3)
                self.assertTrue(np.isfinite(float(node(weights,x))))
                res=resources(alt,node,weights,4)
                self.assertEqual(res["parameters"],36)
                self.assertGreater(res["entangling_gates"],0)
        linear=resources(replace(cfg,topology="linear_cnot"),circuit(
            replace(cfg,topology="linear_cnot"),3),weights,4)
        self.assertEqual(linear["gate_counts"]["CNOT"],9)


class OptimizerTests(unittest.TestCase):
    def test_worker_deadline_resume_and_completed_fit_skip(self):
        sample=synthetic()
        options=read(SOURCE09/"configs"/"experiment09.json")
        outer,inner,parts=next(exp09()["splits"].nested(sample,options))
        key=dict(outer=outer,inner=inner,parts=exp09()["splits"].split_id(sample,parts),
                 candidate=Candidate().as_dict(),seed=42,target="g",model="candidate",
                 epochs=3,data=sample.identity())
        row=dict(key=key,uid=digest(key),parts=[p.tolist() for p in parts])
        plan=dict(units=[row],source=str(SOURCE09),workbook="synthetic.placeholder",
                  data_hash=sample.identity(),training_options=options)
        with TemporaryDirectory(dir=HOME/"tests") as directory:
            root=Path(directory)
            with patch("src.worker.HOME",root),patch("src.worker.validated_plan",return_value=plan), \
                    patch.object(exp09()["data"],"load",return_value=sample):
                self.assertEqual(worker.work("fixture","screen",0,seconds=0),worker.WALL)
                self.assertEqual(worker.work("fixture","screen",0,seconds=120),0)
                output=worker.directory("fixture","screen")/"units"/"00000.json"
                before=output.read_bytes()
                self.assertEqual(worker.work("fixture","screen",0,seconds=0),0)
                self.assertEqual(output.read_bytes(),before)

    def test_optional_optimizer_quantum_fit_smoke(self):
        sample=synthetic(16)
        parts=(np.arange(8),np.arange(8,12),np.arange(12,16))
        options=read(SOURCE09/"configs"/"experiment09.json")
        for name in ("spsa","cobyla"):
            config=Candidate(layers=1,optimizer=name,max_objective_calls=20)
            with TemporaryDirectory(dir=HOME/"tests") as directory:
                result=fit(sample,parts,config,42,3,options,
                           worker.Checkpoint(Path(directory)/"state.json",{"fixture":name}),lambda:False)
                self.assertEqual(len(result["pred"]),4)
                self.assertTrue(np.isfinite(result["pred"]).all())
                self.assertLessEqual(result["objective_evaluations"],20)
                self.assertEqual(result["gradient_evaluations"],0)

    def test_adam_restores_exactly_for_alternate_circuit(self):
        data=synthetic(24)
        parts=(np.arange(12),np.arange(12,18),np.arange(18,24))
        options=dict(read(SOURCE09/"configs"/"experiment09.json"),checkpoint_every=1)
        cfg=Candidate(encoding="RX")
        with TemporaryDirectory(dir=HOME/"tests") as directory:
            folder=Path(directory)
            first=worker.Checkpoint(folder/"full.json",{"fixture":1})
            resumed=worker.Checkpoint(folder/"resume.json",{"fixture":2})
            full=fit(data,parts,cfg,42,4,options,first,lambda:False)
            with self.assertRaises(Interrupted):
                fit(data,parts,cfg,42,4,options,resumed,
                    lambda:(resumed.load() or {}).get("epoch",0)>=2)
            actual=fit(data,parts,cfg,42,4,options,resumed,lambda:False)
            np.testing.assert_array_equal(full["pred"],actual["pred"])
            self.assertEqual(full["history"],actual["history"])

    def test_spsa_and_cobyla_checkpoint_recovery(self):
        for name in ("spsa","cobyla"):
            cfg=Candidate(optimizer=name,max_objective_calls=40)
            initial=np.array([.5,-.3,.1])
            objective=lambda w:float(np.sum(w*w))
            with TemporaryDirectory(dir=HOME/"tests") as directory:
                folder=Path(directory)
                cp=worker.Checkpoint(folder/"partial.json",{"fixture":name})
                full=minimize_joint(objective,None,initial,cfg,42,8,30,
                                    worker.Checkpoint(folder/"full.json",{"fixture":"full"}),lambda:False)
                cutoff=2 if name=="spsa" else 8
                with self.assertRaises(Interrupted):
                    minimize_joint(objective,None,initial,cfg,42,8,30,cp,
                                   lambda:(cp.load() or {}).get("epoch",0)>=cutoff)
                resumed=minimize_joint(objective,None,initial,cfg,42,8,30,cp,lambda:False)
                np.testing.assert_array_equal(full["weights"],resumed["weights"])
                self.assertEqual(full["history"],resumed["history"])
                self.assertEqual(full["objective_calls"],resumed["objective_calls"])

    def test_checkpoint_checksum_and_manual_gate(self):
        with TemporaryDirectory(dir=HOME/"tests") as directory:
            path=Path(directory)/"state.json"
            cp=worker.Checkpoint(path,{"code":"a"})
            cp.save({"epoch":2})
            with self.assertRaises(ValueError):
                worker.Checkpoint(path,{"code":"b"}).load()
            report=Path(directory)/"analysis.json"
            dump(report,dict(status="INSUFFICIENT_RESULTS"))
            with self.assertRaisesRegex(ValueError,"INSUFFICIENT_RESULTS"):
                experiment_planner.validated_analysis(report)

    def test_scheduler_duplicate_and_pause_controls_are_mocked(self):
        with TemporaryDirectory(dir=HOME/"tests") as directory:
            root=Path(directory)
            path=root/"results"/"fixture"/"screen"/"units"/"00000.state.json"
            receipt=dict(state="walltime",job="10_0",restart=0,continuations=0,no_progress=0)
            dump(path,receipt)
            calls=[]
            def fake(args,**kwargs):
                calls.append(args)
                return SimpleNamespace(returncode=0)
            with patch("src.worker.HOME",root),patch.dict(os.environ,
                    SLURM_ARRAY_JOB_ID="10",SLURM_ARRAY_TASK_ID="0",SLURM_RESTART_COUNT="0"):
                self.assertEqual(worker.continue_task("fixture","screen",0,fake),0)
                self.assertEqual(worker.continue_task("fixture","screen",0,fake),73)
                dump(path,receipt)
                dump(path.parents[1]/"control.json",dict(state="paused"))
                self.assertEqual(worker.continue_task("fixture","screen",0,fake),worker.STOPPED)
            self.assertEqual(calls,[["scontrol","requeue","10_0"]])


if __name__=="__main__":
    unittest.main()
