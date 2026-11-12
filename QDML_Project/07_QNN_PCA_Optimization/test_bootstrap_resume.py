"""Local tests of resume orchestration, with the scientific routines stubbed."""
import json
import multiprocessing
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
import unittest
from unittest.mock import patch


def atomic_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value), encoding='utf-8')
    temporary.replace(path)


def unexpected(*args, **kwargs):
    raise AssertionError('Unexpected scientific or filesystem call')


class Draw(int):
    def __len__(self):
        return 183


# Avoid importing NumPy, scikit-learn or PennyLane for the orchestration tests.
common = ModuleType('common')
common.HOME = Path(__file__).parent
common.atomic_json = atomic_json
common.indices = lambda b, n: Draw(b)
common.digest = lambda idx: f'digest-{idx}'
common.valid = lambda idx, D: idx != 9
common.splits = lambda X, D, b, groups: (b, groups)
common.fold_hash = lambda folds, n: f'folds-{folds[0]}'
for name in ('evaluate', 'identity', 'load_data', 'output'):
    setattr(common, name, unexpected)
with patch.dict(sys.modules, {'common': common}):
    import bootstrap_qnn_pca as bootstrap


IDENTITY = {'config': {'components': 4}, 'n': 183}
ROWS = [0] * 183


def resume(out, b):
    return bootstrap.resume_iteration(out, b, ROWS, ROWS, ROWS,
                                      IDENTITY['config'], IDENTITY)


def evaluated(b):
    return dict.fromkeys(bootstrap.RESULT_METRICS, 0.5) | {'fold_hash': f'folds-{b}'}


def hold_lock(path, ready):
    with bootstrap.exclusive_lock(path):
        ready.set()
        multiprocessing.Event().wait()


def run_iteration(out, b, started, release, answers):
    def evaluate(X, Y, D, cfg, *, seed, groups):
        if seed != b or groups != b or cfg != IDENTITY['config']:
            raise AssertionError('Bootstrap arguments changed')
        started.set()
        if not release.wait(10):
            raise TimeoutError('Test worker was not released')
        return evaluated(b)

    with patch.object(bootstrap, 'evaluate', evaluate):
        answers.put(resume(out, b))


def publish_identity(out, ident, start, answers):
    if not start.wait(10):
        raise TimeoutError('Test worker was not started')
    try:
        bootstrap.freeze_identity(out, ident)
    except ValueError:
        answers.put(False)
    else:
        answers.put(True)


class TestBootstrapResume(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.out = Path(directory.name)
        self.context = multiprocessing.get_context('spawn')

    def iteration(self, b):
        return self.out / f'iteration_{b:04d}.json'

    def result(self, b):
        result = dict(b=b, idx_hash=f'digest-{b}', valid=b != 9,
                      identity=IDENTITY, temps_s=1.0)
        if result['valid']:
            result.update(evaluated(b))
        return result

    def start_worker(self, target, *args):
        process = self.context.Process(target=target, args=args)
        process.start()
        self.addCleanup(self.stop_worker, process)
        return process

    @staticmethod
    def stop_worker(process):
        if process.is_alive():
            process.kill()
        process.join(10)

    def assert_finished(self, process):
        process.join(10)
        self.assertEqual(process.exitcode, 0)

    def test_resume_preserves_existing_bytes_and_calculates_only_missing(self):
        path = self.iteration(0)
        path.write_text(json.dumps(self.result(0), indent=4), encoding='utf-8')
        before = path.read_bytes()
        with patch.object(bootstrap, 'evaluate', return_value=evaluated(1)) as evaluate:
            self.assertEqual([resume(self.out, b) for b in range(2)], [False, True])
        evaluate.assert_called_once_with(0, 0, 0, IDENTITY['config'], seed=1, groups=1)
        self.assertEqual(path.read_bytes(), before)
        self.assertFalse(resume(self.out, 1))

    def test_rejects_incompatible_or_incomplete_result_without_overwriting(self):
        path = self.iteration(0)
        cases = [('b', True), ('identity', {}), ('idx_hash', 'different'),
                 ('fold_hash', 'different'), ('valid', 1), ('theta', None),
                 ('theta', float('nan')), ('temps_s', None)]
        for field, value in cases:
            with self.subTest(field=field, value=value):
                result = self.result(0)
                result[field] = value
                atomic_json(path, result)
                before = path.read_bytes()
                with self.assertRaisesRegex(ValueError, field):
                    resume(self.out, 0)
                self.assertEqual(path.read_bytes(), before)
        path.write_bytes(b'{')
        with self.assertRaisesRegex(ValueError, 'JSON illisible'):
            resume(self.out, 0)
        self.assertEqual(path.read_bytes(), b'{')

    def test_invalid_draw_has_no_metrics_or_folds(self):
        self.assertTrue(resume(self.out, 9))
        result = bootstrap.read_json(self.iteration(9))
        self.assertFalse(result['valid'])
        self.assertNotIn('fold_hash', result)
        self.assertFalse(resume(self.out, 9))

    def test_check_only_reports_missing_without_creating_files(self):
        atomic_json(self.iteration(0), self.result(0))
        config = self.out / 'selected.json'
        atomic_json(config, IDENTITY['config'])
        args = ['bootstrap', '--check-only', '--end', '2', '--config', str(config),
                '--out-dir', str(self.out)]
        with (patch.object(sys, 'argv', args),
              patch.object(bootstrap, 'load_data', return_value=(ROWS, ROWS, ROWS)),
              patch.object(bootstrap, 'identity', return_value=IDENTITY),
              patch('builtins.print') as printed):
            bootstrap.main()
        printed.assert_called_once_with('1 JSON valides, 1 iterations manquantes')
        self.assertEqual(set(self.out.iterdir()), {config, self.iteration(0)})

    def test_interrupted_process_leaves_a_reusable_lock_file(self):
        lock = self.iteration(0).with_suffix('.lock')
        ready = self.context.Event()
        interrupted = self.start_worker(hold_lock, lock, ready)
        self.assertTrue(ready.wait(10))
        self.assertTrue(lock.exists())
        self.stop_worker(interrupted)
        self.assertTrue(lock.exists())
        started, release, answers = self.context.Event(), self.context.Event(), self.context.Queue()
        release.set()
        replacement = self.start_worker(run_iteration, self.out, 0, started, release, answers)
        self.assert_finished(replacement)
        self.assertTrue(answers.get(timeout=2))
        self.assertTrue(lock.exists())
        self.assertFalse(resume(self.out, 0))

    def test_parallel_workers_publish_iteration_only_once(self):
        first_started, second_started = self.context.Event(), self.context.Event()
        release, answers = self.context.Event(), self.context.Queue()
        first = self.start_worker(run_iteration, self.out, 0, first_started, release, answers)
        self.assertTrue(first_started.wait(10))
        second = self.start_worker(run_iteration, self.out, 0, second_started, release, answers)
        self.assertFalse(second_started.wait(0.5))
        self.assertFalse(self.iteration(0).exists())
        release.set()
        self.assert_finished(first)
        self.assert_finished(second)
        self.assertCountEqual([answers.get(timeout=2) for _ in range(2)], [True, False])
        self.assertFalse(second_started.is_set())
        self.assertFalse(resume(self.out, 0))

    def test_parallel_manifest_creation_accepts_only_one_identity(self):
        start, answers = self.context.Event(), self.context.Queue()
        incompatible = IDENTITY | {'n': 184}
        workers = [self.start_worker(publish_identity, self.out, ident, start, answers)
                   for ident in (IDENTITY, incompatible)]
        start.set()
        for worker in workers:
            self.assert_finished(worker)
        self.assertCountEqual([answers.get(timeout=2) for _ in range(2)], [True, False])
        manifest = self.out / 'identity.json'
        winning_identity = bootstrap.read_json(manifest)
        before = manifest.read_bytes()
        bootstrap.freeze_identity(self.out, winning_identity)
        self.assertEqual(manifest.read_bytes(), before)
        self.assertIn(winning_identity, (IDENTITY, incompatible))


if __name__ == '__main__':
    unittest.main()
