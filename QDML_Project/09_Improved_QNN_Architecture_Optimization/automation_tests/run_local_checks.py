"""Run orchestration and original non-training tests; block real QNN training."""
import ast
import importlib.util
import contextlib
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
HOME = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOME))
from experiment09 import worker
from experiment09 import training


def main():
    for folder in ('automation09', 'automation_tests', 'experiment09'):
        for path in (HOME / folder).glob('*.py'):
            ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    spec = importlib.util.spec_from_file_location('original_experiment_tests', HOME / 'tests' / 'test_experiment.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    suite = unittest.defaultTestLoader.discover(str(HOME / 'automation_tests'))
    original = unittest.defaultTestLoader.loadTestsFromModule(module)
    excluded = ('test_exact_resume_and_historical_baseline', 'test_two_minute_worker_checkpoint_simulation')
    for group in original:
        for case in group:
            if case._testMethodName not in excluded:
                suite.addTest(case)
    print('Excluded original tests that perform actual synthetic training:', ', '.join(excluded))
    with patch.object(training, 'fit_qnn', side_effect=AssertionError('Real QNN training prohibited in this verification')), \
            patch.object(worker, 'fit', side_effect=AssertionError('Real model training prohibited in this verification')), \
            contextlib.redirect_stdout(io.StringIO()) as captured:
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        print(captured.getvalue()[-6000:])
    print(f'Verified: {result.testsRun} tests; errors={len(result.errors)}; failures={len(result.failures)}; actual training blocked.')
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    raise SystemExit(main())
