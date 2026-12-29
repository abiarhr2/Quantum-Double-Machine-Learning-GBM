"""Synthetic records and mocked SLURM only. Never optimize a model or contact a cluster."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import os
import unittest
from unittest.mock import patch

import numpy as np
from experiment09 import worker
from experiment09.data import Data
from experiment09.storage import read, write, publish, fingerprint, lock
from experiment09.training import schedule
from automation09 import pipeline
from automation09.orchestrator import Engine, ORDER, seal, main
from automation09.scheduler import Scheduler
from automation09.validation import preflight, scientific_review, validate_plan, validate_fit, approve_checked


class FakeScheduler:
    def __init__(self):
        self.calls = []
        self.jobs = {}
        self.fail = False

    def live(self):
        return self.jobs.copy()

    def submit(self, args):
        self.calls.append(args)
        if self.fail:
            raise RuntimeError('simulated lost scheduler response')
        return str(100 + len(self.calls))


class RevisionContractTests(unittest.TestCase):
    def test_phase_sequence_omits_data_reuploading(self):
        self.assertEqual(ORDER, ('phase_a', 'phase_b', 'phase_c', 'phase_d2', 'evaluation', 'bootstrap'))

    def test_only_single_encoded_four_qubit_pca_is_admitted(self):
        from experiment09.circuits import Config
        config = Config().as_dict()
        self.assertEqual(pipeline.single(config).qubits, 4)
        with self.assertRaisesRegex(ValueError, 'Only four-qubit'):
            pipeline.single(dict(config, reupload=True))
        with self.assertRaisesRegex(ValueError, 'Only four-qubit'):
            pipeline.single(dict(config, model='qnn12'))


class AutomationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.run = pipeline.Run('exp09')
        self.run.root = self.root / 'results' / 'exp09'
        self.run.cache = self.root / 'checkpoints' / 'exp09'
        cfg = dict(read(worker.CONFIG), learning_rates=[.01, .05], layers=[1, 2],
                   initialization_std=[.05, .1], seeds=[1], extended_seeds=[1, 42],
                   outer_folds=2, inner_folds=2, max_epochs=3, stage_epochs=1,
                   patience=1, chunk_size=8, n_bootstrap=2)
        self.cfg = cfg
        config = self.root / 'options.json'
        write(config, cfg)
        rng = np.random.RandomState(9)
        self.data = Data(rng.normal(size=(183, 12)), np.arange(183) % 2,
                         (np.arange(183) // 2) % 2, np.array(['p' + str(i) for i in range(183)]))
        refs = {}
        for b in range(cfg['n_bootstrap']):
            idx, _, folds = pipeline.historical_draw(self.data, b, cfg)
            models = {name: dict(theta=.1 + b / 100., se=.05) for name in
                      ('MLP', 'QNN_original', 'QNN_12_optimized', 'PCA_QNN')}
            refs[str(b)] = dict(idx_hash=pipeline.digest(idx), fold_hash=pipeline.fold_digest(folds, len(idx)),
                                seed=b, models=models)
        from automation09.historical import LIMITATIONS
        self.bundle = dict(iterations=refs, limitations=LIMITATIONS,
                           legacy07_data_hash=dict(recorded='fixture', locally_recomputed='fixture',
                                                   pandas_version='fixture', matches=True),
                           legacy07_data_hash_note='Synthetic test fixture.')
        for context in (patch.object(worker, 'CONFIG', config), patch.object(worker, 'load', return_value=self.data),
                        patch.object(worker, 'fit', side_effect=self.fake_fit),
                        patch.object(pipeline, 'contract', return_value={'revision': pipeline.REVISION}),
                        patch('automation09.historical.audit', return_value={'iterations': cfg['n_bootstrap']}),
                        patch('automation09.historical.load_bundle', return_value=self.bundle)):
            context.start(); self.addCleanup(context.stop)
        self.scheduler = FakeScheduler()
        self.engine = Engine(self.run, self.scheduler, now=lambda: 10000)
        worker.make_plan(self.run, 'phase_a', Path('synthetic.xlsx'), cfg)
        self.complete('phase_a')

    def fake_fit(self, data, parts, config, seed, epochs, opts, checkpoint, stop):
        # Deliberately synthetic fixed predictions. No circuit, gradient or fitting.
        result = dict(pred=np.where(data.y[parts[-1]], .6, .4).tolist(), seconds=1., best_epoch=1)
        if config.model == 'mlp':
            return result
        point = dict(train=.6, validation=.6 if parts[1] is not None else None,
                     depth=config.layers, trainable=config.layers * config.qubits * 3,
                     gradient=dict(norm=.1, rms=.1))
        history = [dict(point, depth=schedule(config, epoch, opts['stage_epochs'])[0]) for epoch in range(epochs)]
        weights = np.zeros((config.layers, config.qubits, 3)).tolist()
        best_epoch = (config.layers - 1) * opts['stage_epochs'] + 1 if config.layerwise else 1
        result['best_epoch'] = best_epoch if parts[1] is not None else epochs
        best = dict(epoch=best_epoch, loss=.6, weights=weights) if parts[1] is not None else None
        depth, first = schedule(config, epochs - 1, opts['stage_epochs'])
        moments = np.zeros((depth - first, config.qubits, 3)).tolist()
        step_count = epochs - ((depth - 1) * opts['stage_epochs'] if config.layerwise else 0)
        state = dict(epoch=epochs, weights=weights, adam=dict(t=step_count, fm=moments, sm=moments),
                     stage=[depth, first], best=best, stale=0, history=history, initial_gradient=[.1], seconds=1.)
        checkpoint.save(state)
        result.update(epochs=epochs, history=history, convergence='budget_reached', initial_gradient=[.1],
                      final_gradient=dict(norm=.1, rms=.1), restored_gradient=dict(norm=.1, rms=.1),
                      resources=dict(parameters=config.layers * config.qubits * 3, depth=config.layers, gates={'CNOT': 4}))
        return result

    def complete(self, phase):
        plan = read(self.run.plan_path(phase))
        for task in range(worker.array_count(plan)):
            run_task = worker.worker if phase == 'phase_a' else pipeline.worker
            self.assertEqual(run_task(self.run, phase, task, 120), 0)

    def state(self, index=0):
        state = dict(schema=1, run='exp09', state='active', index=index, cap=8, seal=seal(),
                     submissions={}, controllers=[], approved={}, events=[], retry_allowed=True)
        self.engine.save(state)
        return state

    def advance_a(self):
        state = self.state()
        self.assertEqual(self.engine.tick(state, self.data, self.cfg, {}), 'advanced')
        return state

    def test_revised_phase_transitions_and_report(self):
        state = self.state()
        while state['state'] != 'complete':
            phase = ORDER[state['index']]
            result = self.engine.tick(state, self.data, self.cfg, {})
            if result == 'submitted':
                if phase == 'phase_c':
                    self.engine = Engine(self.run, self.scheduler, now=lambda: 10000)
                    state = self.engine.load()  # Simulate controller process loss and state-only recovery.
                self.complete(phase)
        self.assertEqual(list(state['approved']), list(ORDER))
        self.assertEqual(len(self.scheduler.calls), 5)
        self.assertTrue(all('phase_a' not in call for call in self.scheduler.calls))
        self.assertTrue(all('phase_d1' not in call for call in self.scheduler.calls))
        self.assertTrue((self.engine.directory / 'EXPERIMENT_09_AUTOMATED_FINAL_REPORT.md').exists())
        self.assertEqual(read(self.engine.directory / 'final_results.json')['bootstrap']['n_requested'], 2)

    def test_missing_checkpoint_blocks_a(self):
        plan = read(self.run.plan_path('phase_a'))
        self.run.unit_path(plan['units'][0]['uid']).with_name('checkpoint.json').unlink()
        with self.assertRaises(FileNotFoundError):
            scientific_review(self.run, 'phase_a', plan, self.data)
        self.assertFalse(self.run.approval_path('phase_a').exists())

    def test_phase_a_audit_metadata_does_not_change_phase_a_artifacts(self):
        original_a = self.run.directory('phase_a')
        before = {p.relative_to(original_a).as_posix(): p.read_bytes()
                  for p in original_a.rglob('*') if p.is_file()}
        self.engine.tick(self.state(), self.data, self.cfg, {})
        after = {p.relative_to(original_a).as_posix(): p.read_bytes()
                 for p in original_a.rglob('*') if p.is_file()}
        self.assertEqual(before, after)
        self.assertTrue(self.run.review_path('phase_a').exists())
        self.assertTrue(self.run.approval_path('phase_a').exists())

    def test_inconsistent_checkpoint_blocks_a(self):
        plan = read(self.run.plan_path('phase_a'))
        row = plan['units'][0]
        path = self.run.unit_path(row['uid']).with_name('checkpoint.json')
        record = read(path)
        record['value']['epoch'] += 1
        publish(path, row['key'], record['value'])
        with self.assertRaisesRegex(ValueError, 'disagree'):
            scientific_review(self.run, 'phase_a', plan, self.data)

    def test_inconsistent_adam_counter_blocks_a(self):
        plan = read(self.run.plan_path('phase_a'))
        row = plan['units'][0]
        path = self.run.unit_path(row['uid']).with_name('checkpoint.json')
        record = read(path); record['value']['adam']['t'] += 1
        publish(path, row['key'], record['value'])
        with self.assertRaisesRegex(ValueError, 'update count'):
            validate_fit(self.run, row, True)

    def test_d2_best_epoch_uses_only_full_depth(self):
        from experiment09.circuits import Config
        base = read(self.run.plan_path('phase_a'))['units'][0]
        parts = tuple(np.asarray(p) for p in base['parts'])
        row = worker.unit(base['key']['identity'], self.data, parts, Config(layerwise=True), 1, 3, 0, 0, 'g', 'selection')
        worker.execute_unit(self.run, row, self.data, self.cfg, lambda: False, 'phase_d2')
        result_path = self.run.unit_path(row['uid'])
        checkpoint_path = result_path.with_name('checkpoint.json')
        result = read(result_path)['value']; state = read(checkpoint_path)['value']
        for value in (result, state):
            value['history'][0]['validation'] = .1
            value['history'][1]['validation'] = .2
        publish(result_path, row['key'], result); publish(checkpoint_path, row['key'], state)
        self.assertEqual(validate_fit(self.run, row, True)['best_epoch'], 3)

    def test_missing_result_never_retrains_a(self):
        plan = read(self.run.plan_path('phase_a'))
        self.run.unit_path(plan['units'][0]['uid']).unlink()
        with self.assertRaises(FileNotFoundError):
            self.engine.tick(self.state(), self.data, self.cfg, {})
        self.assertFalse(self.scheduler.calls)

    def test_corruption_and_existing_review_not_overwritten(self):
        plan = read(self.run.plan_path('phase_a'))
        publish(self.run.review_path('phase_a'), fingerprint(plan), {'ranking': {}})
        before = self.run.review_path('phase_a').read_bytes()
        with self.assertRaisesRegex(ValueError, 'refusing overwrite'):
            approve_checked(self.run, 'phase_a', plan, self.data)
        self.assertEqual(before, self.run.review_path('phase_a').read_bytes())
        self.assertFalse(self.run.approval_path('phase_a').exists())

    def test_invalid_checksum_blocks_approval(self):
        plan = read(self.run.plan_path('phase_a'))
        path = self.run.unit_path(plan['units'][0]['uid'])
        r = read(path); r['value']['pred'][0] = .9; write(path, r)
        with self.assertRaises(ValueError):
            scientific_review(self.run, 'phase_a', plan, self.data)

    def test_corrupted_csv_blocks_approval(self):
        plan = read(self.run.plan_path('phase_a'))
        worker.finalize(self.run, 'phase_a')
        path = self.run.directory('phase_a') / 'summary.csv'
        path.write_text(path.read_text(encoding='utf-8') + 'corruption\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'CSV differs'):
            approve_checked(self.run, 'phase_a', plan, self.data)
        self.assertFalse(self.run.approval_path('phase_a').exists())

    def test_corrupted_plot_blocks_approval(self):
        plan = read(self.run.plan_path('phase_a'))
        worker.finalize(self.run, 'phase_a')
        path = self.run.directory('phase_a') / 'comparison.png'
        payload = bytearray(path.read_bytes()); payload[-1] ^= 1; path.write_bytes(payload)
        with self.assertRaisesRegex(ValueError, 'Corrupted PNG'):
            approve_checked(self.run, 'phase_a', plan, self.data)
        self.assertFalse(self.run.approval_path('phase_a').exists())

    def test_nonfinite_result_blocks_approval(self):
        from automation09.validation import finite
        self.assertFalse(finite({'x': [float('inf')]}))
        self.assertFalse(finite({'x': float('nan')}))

    def test_configuration_mismatch(self):
        write(worker.CONFIG, dict(self.cfg, split_seed=99))
        with self.assertRaisesRegex(ValueError, 'Configuration differs'):
            preflight(self.run)

    def test_source_mismatch_before_scheduler(self):
        with patch.object(worker, 'identity', return_value={'data': 'x', 'code': {}, 'versions': {}, 'options': self.cfg}):
            with self.assertRaisesRegex(ValueError, 'identity mismatch'):
                self.engine.start(8)
        self.assertFalse(self.scheduler.calls)

    def test_dry_run_has_no_writes_or_scheduler(self):
        before = {str(p): p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        with patch.object(pipeline, 'Run', return_value=self.run), patch('sys.argv', ['x', 'start', 'exp09', '--dry-run']), \
                patch.object(Scheduler, 'live', side_effect=AssertionError('scheduler called')), \
                patch.object(Scheduler, 'submit', side_effect=AssertionError('submission called')):
            main()
        self.assertEqual(before, {str(p): p.read_bytes() for p in self.root.rglob('*') if p.is_file()})

    def test_recovery_submits_only_unfinished_tasks(self):
        state = self.advance_a()
        self.engine.tick(state, self.data, self.cfg, {})
        plan = read(self.run.plan_path('phase_b'))
        state['retry_allowed'] = True
        state['submissions']['phase_b'][-1]['time'] = 0
        # Persist one completed cache entry before a crash; the worker must reuse it.
        row = plan['units'][0]
        self.assertEqual(worker.worker(self.run, 'phase_b', 0, 120), 0)
        before = self.run.unit_path(row['uid']).read_bytes()
        self.engine = Engine(self.run, self.scheduler, now=lambda: 10000)
        reloaded = self.engine.load()
        reloaded['retry_allowed'] = True
        reloaded['submissions']['phase_b'][-1]['time'] = 0
        self.engine.tick(reloaded, self.data, self.cfg, {})
        self.assertIn('--array=1,2,3%8', self.scheduler.calls[-1])
        self.complete('phase_b')
        self.assertEqual(before, self.run.unit_path(row['uid']).read_bytes())
        self.assertEqual(len(self.scheduler.calls), 2)

    def test_failed_allocation_stops_until_explicit_resume(self):
        state = self.advance_a()
        self.engine.tick(state, self.data, self.cfg, {})
        state['submissions']['phase_b'][-1]['time'] = 0
        plan = read(self.run.plan_path('phase_b'))
        publish(self.run.receipt('phase_b', 0), dict(plan=fingerprint(plan), task=0), {'state': 'failed', 'job': '101_0'})
        with self.assertRaisesRegex(ValueError, 'rerun start'):
            self.engine.tick(state, self.data, self.cfg, {})
        self.assertEqual(len(self.scheduler.calls), 1)

    def test_active_job_prevents_duplicate(self):
        state = self.advance_a()
        self.engine.tick(state, self.data, self.cfg, {})
        self.assertEqual(self.engine.tick(state, self.data, self.cfg, {'101': {'name': self.engine.tag('phase_b')}}), 'waiting')
        self.assertEqual(len(self.scheduler.calls), 1)

    def test_requeue_visibility_gap_waits_then_stops_without_resubmission(self):
        state = self.advance_a()
        self.engine.tick(state, self.data, self.cfg, {})
        state['submissions']['phase_b'][-1]['time'] = 0
        self.assertEqual(self.engine.tick(state, self.data, self.cfg, {}), 'waiting')
        state['absent_since']['phase_b'] = 0
        with self.assertRaisesRegex(ValueError, 'rerun start'):
            self.engine.tick(state, self.data, self.cfg, {})
        self.assertEqual(len(self.scheduler.calls), 1)

    def test_ambiguous_submission_is_not_repeated(self):
        state = self.advance_a()
        self.scheduler.fail = True
        with self.assertRaises(RuntimeError):
            self.engine.tick(state, self.data, self.cfg, {})
        self.assertIn('pending_submission', self.engine.load())
        with self.assertRaisesRegex(ValueError, 'Ambiguous'):
            self.engine.reconcile_live(self.engine.load(), {})
        self.assertEqual(len(self.scheduler.calls), 1)

    def test_ambiguous_live_submission_adopted_once(self):
        state = self.state()
        state['pending_submission'] = dict(kind='training', phase='phase_b', name=self.engine.tag('phase_b'))
        self.engine.reconcile_live(state, {'88': {'name': self.engine.tag('phase_b')}})
        self.assertNotIn('pending_submission', state)
        self.assertEqual(state['submissions']['phase_b'][0]['job'], '88')

    def test_existing_controller_prevents_duplicate_start(self):
        self.scheduler.jobs = {'88': {'name': self.engine.tag()}}
        self.engine.start(8)
        self.assertFalse(self.scheduler.calls)

    def test_controller_queue_visibility_delay_does_not_duplicate(self):
        self.engine.start(8)
        self.engine.start(8)
        self.assertEqual(len(self.scheduler.calls), 1)

    def test_guard_dependency_and_reuse(self):
        state = self.state()
        self.engine.ensure_guard(state, '77', {})
        self.assertIn('--dependency=afterany:77', self.scheduler.calls[0])
        self.engine.ensure_guard(state, '77', {'101': {'name': self.engine.tag()}})
        self.assertEqual(len(self.scheduler.calls), 1)

    def test_controller_failure_blocks_standby_without_extending_chain(self):
        self.state()
        plan = read(self.run.plan_path('phase_a'))
        self.run.unit_path(plan['units'][0]['uid']).with_name('checkpoint.json').unlink()
        with patch.dict(os.environ, SLURM_JOB_ID='77'):
            with self.assertRaises(FileNotFoundError):
                self.engine.controller()
        self.assertEqual(self.engine.load()['state'], 'blocked')
        with patch.dict(os.environ, SLURM_JOB_ID='101'):
            self.engine.controller()
        self.assertEqual(len(self.scheduler.calls), 1)

    def test_controller_interruption_leaves_guard_and_resumes_without_duplicate_training(self):
        self.state()
        def interrupt(_):
            training = [e for e in self.engine.load()['events'] if e.get('submission_kind') == 'training'][-1]
            self.scheduler.jobs[training['job']] = {'name': self.engine.tag('phase_b')}
            raise SystemExit('simulated controller termination')
        with patch.dict(os.environ, SLURM_JOB_ID='77'), patch('automation09.orchestrator.time.sleep', side_effect=interrupt):
            with self.assertRaises(SystemExit):
                self.engine.controller()
        self.assertEqual(self.engine.load()['state'], 'active')
        self.engine = Engine(self.run, self.scheduler, now=lambda: 10000)
        with patch.dict(os.environ, SLURM_JOB_ID='101'), patch('automation09.orchestrator.time.sleep', side_effect=SystemExit):
            with self.assertRaises(SystemExit):
                self.engine.controller()
        calls = [c for c in self.scheduler.calls if 'slurm/remaining_job.sh' in c]
        self.assertEqual(len(calls), 1)
        self.assertIn('phase_b', calls[0])

    def test_recovery_submission_limit_is_persistent(self):
        state = self.advance_a()
        state['submissions']['phase_b'] = [dict(job=str(i), time=0) for i in range(3)]
        state['retry_allowed'] = True
        with self.assertRaisesRegex(ValueError, 'limit reached'):
            self.engine.tick(state, self.data, self.cfg, {})
        self.assertFalse(self.scheduler.calls)

    def test_pause_not_overridden(self):
        state = self.advance_a()
        pipeline.make_plan(self.run, 'phase_b', Path('synthetic.xlsx'), self.cfg)
        worker.set_control(self.run, 'phase_b', 'paused')
        with self.assertRaisesRegex(ValueError, 'paused'):
            self.engine.tick(state, self.data, self.cfg, {})

    def test_cap_above_eight_rejected(self):
        with self.assertRaisesRegex(ValueError, 'between 1 and 8'):
            self.engine.start(9)
        self.assertFalse(self.scheduler.calls)

    def test_script_seal_change_stops_resume(self):
        self.state()
        with patch('automation09.orchestrator.seal', return_value={}):
            with self.assertRaisesRegex(ValueError, 'changed'):
                self.engine.load()

    def test_scheduler_adapter_only_uses_injected_mock(self):
        calls = []
        def invoke(args, **kwargs):
            calls.append(args)
            return SimpleNamespace(stdout='123_0|name|RUNNING\n' if args[0] == 'squeue' else '124;cluster\n')
        scheduler = Scheduler(invoke)
        self.assertEqual(scheduler.live()['123']['name'], 'name')
        self.assertEqual(scheduler.submit(['file.sh']), '124')
        self.assertEqual(calls[1], ['sbatch', '--parsable', 'file.sh'])

    def test_sacct_reconciliation_accepts_array_elements_not_wrong_names(self):
        scheduler = Scheduler(lambda *args, **kwargs: SimpleNamespace(stdout=' 123_7 | e09-exp09-phase_b |\n'))
        scheduler.confirm('123', 'e09-exp09-phase_b')
        with self.assertRaises(ValueError):
            scheduler.confirm('123', 'other-phase')
        with self.assertRaises(ValueError):
            scheduler.confirm('12', 'e09-exp09-phase_b')


if __name__ == '__main__':
    unittest.main()
