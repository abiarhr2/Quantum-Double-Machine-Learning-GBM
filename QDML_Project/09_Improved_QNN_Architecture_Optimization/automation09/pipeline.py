"""Revision adapter: preserve A's immutable source identity; train no historical models.

All fitting, checkpoints, locks and continuation use the original worker. Only phase
dependencies, final selection, evaluation scope and bootstrap sampling are revised.
"""
import argparse
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from experiment09 import worker as original, reporting, evaluation
from experiment09.storage import read, write, publish, checked, fingerprint, lock
from experiment09.circuits import Config
from experiment09.splits import validate, crossfit

REVISION = 'single_encoding_historical_v2'
PHASES = ('phase_a', 'phase_b', 'phase_c', 'phase_d2', 'evaluation', 'bootstrap')
SELECTION = PHASES[:4]
PREVIOUS = dict(phase_b=('phase_a',), phase_c=('phase_b',), phase_d2=('phase_c',),
                evaluation=('phase_c', 'phase_d2'), bootstrap=('evaluation',))
MODELS = ('optimized',)
_original_progress = original.progress


def __getattr__(name):
    return getattr(original, name)


class Run(original.Run):
    def directory(self, phase):
        if phase == 'phase_a':
            return original.Run.directory(self, phase)
        return self.root / REVISION / phase

    def review_path(self, phase):
        if phase == 'phase_a':
            return self.root / REVISION / phase / 'review.json'
        return super().review_path(phase)

    def approval_path(self, phase):
        if phase == 'phase_a':
            return self.root / REVISION / phase / 'approval.json'
        return super().approval_path(phase)


def prerequisite(run, phase):
    if phase == 'phase_a':
        return original.prerequisite(run, phase)
    plan = read(run.plan_path(phase))
    review = checked(run.review_path(phase), fingerprint(plan))
    approval = read(run.approval_path(phase))
    if approval != dict(phase=phase, review=fingerprint(review)):
        raise ValueError(f'Phase {phase} needs an approval bound to its checked review')
    return review


def contract():
    config = read(original.HOME / 'configs' / 'remaining_workflow.json')
    if config['revision'] != REVISION or tuple(config['phases']) != PHASES or config['encoding'] != 'single_RY':
        raise ValueError('Unsupported revision/phase/encoding configuration')
    if config['bootstrap_models_to_train'] != ['optimized']:
        raise ValueError('Historical models must never be trained in this revision')
    source = {p.name: hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
              for p in sorted((original.HOME / 'automation09').glob('*.py'))}
    bundle = original.HOME / config['reference_bundle']
    return dict(config=config, implementation=source, reference_sha256=hashlib.sha256(bundle.read_bytes()).hexdigest())


def single(config):
    cfg = Config(**config) if isinstance(config, dict) else config
    if cfg.model != 'pca' or cfg.qubits != 4 or cfg.reupload:
        raise ValueError('Only four-qubit PCA QNNs with one RY encoding are permitted')
    return cfg


def finalists(run, reviews, options):
    winners = []
    for outer in range(options['outer_folds']):
        pool = [reviews[p]['ranking'][str(outer)][0] for p in ('phase_c', 'phase_d2')]
        best = min(pool, key=lambda r: (r['combined'], fingerprint(r['config'])))
        single(best['config'])
        winners.append(dict(config=best['config'], epochs=best['epochs']))
    return winners


def evaluation_units(data, ident, folds, winners, seeds):
    for outer, (train, test) in enumerate(folds):
        w = winners[outer]
        for seed in seeds:
            for target in original.TARGETS:
                yield original.unit(ident, data, (train, None, test), single(w['config']), seed,
                                    w['epochs'][target], outer, None, target, 'optimized')


def historical_draw(data, iteration, options):
    seed = options['bootstrap_seed'] + iteration
    idx = np.random.RandomState(seed).choice(len(data.d), len(data.d), replace=True)
    sample = data.sample(idx)
    # Match 04/05/07 exactly: numeric *original row* IDs, not lexically sorted names.
    if any(len(np.unique(idx[data.d[idx] == label])) < options['outer_folds'] for label in (0, 1)):
        raise ValueError('Historical iteration lacks sufficient distinct edema groups')
    folds = list(StratifiedGroupKFold(options['outer_folds'], shuffle=True, random_state=seed)
                 .split(sample.X, sample.d, groups=idx))
    for train, test in folds:
        validate(sample, (train, test))
    return idx, sample, folds


def digest(array):
    return hashlib.md5(np.asarray(array, dtype=np.int64).tobytes()).hexdigest()[:12]


def fold_digest(folds, n):
    labels = np.empty(n, dtype=np.int64)
    for i, (_, test) in enumerate(folds):
        labels[test] = i
    return digest(labels)


def bootstrap_units(plan, iteration, data):
    idx, sample, folds = historical_draw(data, iteration, plan['identity']['options'])
    seed = plan['identity']['options']['bootstrap_seed'] + iteration
    rows = list(evaluation_units(sample, plan['identity'], folds, [plan['frozen']] * len(folds), [seed]))
    # Distinguish the revised bootstrap from old fixed-seed/name-group caches.
    for row in rows:
        row['key']['model'] = 'optimized_historical_v2'
        row['uid'] = fingerprint(row['key'])
    return idx, sample, folds, rows


def build_plan(run, phase, workbook, options):
    if phase not in PHASES or phase == 'phase_a':
        raise ValueError('A is immutable; D1 is removed from the active workflow')
    data = original.load(workbook)
    ident = original.identity(data, options)
    reviews = {p: prerequisite(run, p) for p in PREVIOUS.get(phase, ())}
    if any(read(run.plan_path(p))['identity'] != ident for p in reviews):
        raise ValueError('Predecessor identity changed')
    plan = dict(phase=phase, workbook=str(Path(workbook).resolve()), identity=ident,
                upstream={p: fingerprint(r) for p, r in reviews.items()}, protocol=contract())
    if phase in SELECTION[1:]:
        plan['units'] = original.selection_plan(data, options, ident, phase, reviews)
    elif phase == 'evaluation':
        winners = finalists(run, reviews, options)
        folds = crossfit(data, options['outer_folds'], options['split_seed'])
        plan['frozen'] = evaluation.frozen_choice(winners)
        plan['units'] = list(evaluation_units(data, ident, folds, winners, options['extended_seeds']))
        plan['units'].extend(dict(r, role='frozen') for r in evaluation_units(
            data, ident, folds, [plan['frozen']] * len(folds), [options['split_seed']]))
    else:
        plan['frozen'] = reviews['evaluation']['frozen']
        plan['units'] = list(range(options['n_bootstrap']))
        plan['eligible'] = [True] * len(plan['units'])
        from .historical import audit
        plan['historical'] = audit(data, options)
    if phase != 'bootstrap':
        for row in plan['units']:
            single(row['key']['config'])
    plan['chunk'] = 1 if phase == 'bootstrap' else options['chunk_size']
    return plan


def make_plan(run, phase, workbook, options):
    if phase == 'phase_a':
        raise ValueError('Never regenerate Phase A')
    plan = build_plan(run, phase, workbook, options)
    path = run.plan_path(phase)
    with lock(path.with_suffix('.lock')):
        if path.exists() and read(path) != plan:
            raise ValueError('Existing revised plan differs; refusing overwrite')
        if not path.exists():
            write(path, plan)
    return plan


def run_draw(run, plan, iteration, data, stop, track=None):
    path = run.bootstrap_path(iteration)
    key = dict(plan=fingerprint(plan), iteration=iteration)
    if path.exists():
        return checked(path, key)
    idx, sample, folds, rows = bootstrap_units(plan, iteration, data)
    from .historical import load_bundle
    reference = load_bundle()['iterations'][str(iteration)]
    if reference['idx_hash'] != digest(idx) or reference['fold_hash'] != fold_digest(folds, len(idx)):
        raise ValueError('Historical sample/fold mismatch')
    values = []
    for row in rows:
        if track:
            track(row['uid'], len(values))
        values.append(original.execute_unit(run, row, sample, plan['identity']['options'], stop, 'bootstrap'))
    table = original.pooled(sample, rows, values)
    seed = plan['identity']['options']['bootstrap_seed'] + iteration
    p = table['optimized_historical_v2', seed]
    score, _ = evaluation.score(sample.y, sample.d, p['g'], p['m'])
    record = dict(iteration=iteration, status='accepted', draw_seed=seed, training_seed=seed,
        indices=idx.tolist(), idx_hash=digest(idx), fold_hash=fold_digest(folds, len(idx)),
        sample_id=sample.identity(), fold_ids=[original.split_id(sample, fold) for fold in folds],
        unit_ids=[r['uid'] for r in rows], training_seconds=sum(v['seconds'] for v in values),
        inference=dict(models=dict(optimized=score), differences={}))
    publish(path, key, record)
    return record


def progress(run, phase, plan, rows):
    if phase != 'bootstrap':
        return _original_progress(run, phase, plan, rows)
    data = original.load(Path(plan['workbook']))
    total = 0
    for iteration in rows:
        if run.bootstrap_path(iteration).exists():
            total += 1000000
        else:
            units = bootstrap_units(plan, iteration, data)[3]
            total += _original_progress(run, 'evaluation', plan, units)
    return total


@contextmanager
def dispatch():
    """Reuse the original single-process worker loop without copying its recovery logic."""
    old_draw, old_progress = original.run_draw, original.progress
    original.run_draw, original.progress = run_draw, progress
    try:
        yield
    finally:
        original.run_draw, original.progress = old_draw, old_progress


def worker(run, phase, task, seconds=None):
    if phase not in PHASES[1:]:
        raise ValueError('A cannot be trained; D1 is removed')
    plan = read(run.plan_path(phase))
    if plan['protocol'] != contract():
        raise ValueError('Revised workflow source/reference contract changed')
    if phase == 'bootstrap':
        from .historical import audit
        audit(original.load(Path(plan['workbook'])), plan['identity']['options'])
    with dispatch():
        return original.worker(run, phase, task, seconds)


def external_review(data, plan, values):
    main = [(r, v) for r, v in zip(plan['units'], values) if r.get('role') != 'frozen']
    frozen = [(r, v) for r, v in zip(plan['units'], values) if r.get('role') == 'frozen']
    table = original.pooled(data, *map(list, zip(*main)))
    fixed = original.pooled(data, *map(list, zip(*frozen)))
    by_seed = {}
    for (_, seed), p in sorted(table.items()):
        score, _ = evaluation.score(data.y, data.d, p['g'], p['m'])
        by_seed[str(seed)] = dict(models=dict(optimized=score), differences={})
    primary = plan['identity']['options']['split_seed']
    p = fixed['optimized', primary]
    score, _ = evaluation.score(data.y, data.d, p['g'], p['m'])
    variability = dict(models=dict(optimized={k: reporting.summary([r['models']['optimized'][k] for r in by_seed.values()])
        for k in next(iter(by_seed.values()))['models']['optimized'] if k != 'ci'}), differences={})
    return dict(primary_seed=primary, by_seed=by_seed, variability=variability, frozen=plan['frozen'],
                frozen_point_estimate=dict(models=dict(optimized=score), differences={}))


def finalize(run, phase):
    if phase == 'phase_a':
        return original.finalize(run, phase)
    from .validation import scientific_review
    plan = read(run.plan_path(phase)); data = original.load(Path(plan['workbook']))
    original.verify_identity(plan, data)
    review = scientific_review(run, phase, plan, data)
    with lock(run.review_path(phase).with_suffix('.lock')):
        reporting.export(run.directory(phase), phase, plan, review)
        if phase in SELECTION:
            reporting.diagnostics(run.directory(phase), plan['units'], [original.result(run, u) for u in plan['units']], review)
        publish(run.review_path(phase), fingerprint(plan), review)


def approve(run, phase):
    if phase == 'phase_a':
        # Validate A into this revision's metadata directory; leave A's result folder untouched.
        from .validation import scientific_review, require
        plan = read(run.plan_path('phase_a'))
        data = original.load(Path(plan['workbook']))
        original.verify_identity(plan, data)
        expected = scientific_review(run, phase, plan, data)
        review_path, approval_path = run.review_path(phase), run.approval_path(phase)
        if review_path.exists():
            require(checked(review_path, fingerprint(plan)) == expected, 'Existing Phase A audit differs; refusing overwrite')
        else:
            publish(review_path, fingerprint(plan), expected)
        approval = dict(phase=phase, review=fingerprint(expected))
        if approval_path.exists():
            require(read(approval_path) == approval, 'Existing Phase A audit approval differs; refusing overwrite')
        else:
            write(approval_path, approval)
        return expected
    plan = read(run.plan_path(phase))
    from .validation import scientific_review, require
    from .historical import export_comparison
    data = original.load(Path(plan['workbook']))
    expected = scientific_review(run, phase, plan, data)
    if phase == 'bootstrap':
        draws = [checked(run.bootstrap_path(i), dict(plan=fingerprint(plan), iteration=i)) for i in plan['units']]
        export_comparison(run.directory(phase), draws)
    if run.review_path(phase).exists():
        existing = checked(run.review_path(phase), fingerprint(plan))
        require(existing == expected, 'Existing review differs; refusing overwrite')
    else:
        require(not run.approval_path(phase).exists(), 'Approval exists without a review; refusing overwrite')
        finalize(run, phase)
    require(checked(run.review_path(phase), fingerprint(plan)) == expected, 'Finalized review differs')
    from .validation import verify_exports
    verify_exports(run, phase, plan, expected)
    approval = dict(phase=phase, review=fingerprint(expected))
    if run.approval_path(phase).exists():
        require(read(run.approval_path(phase)) == approval, 'Existing approval differs')
    else:
        write(run.approval_path(phase), approval)
    return expected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('work', 'continue', 'array', 'pause', 'resume', 'cancel'))
    p.add_argument('phase', choices=PHASES[1:]); p.add_argument('run'); p.add_argument('--task', type=int)
    a = p.parse_args(); run = Run(a.run)
    if a.action == 'work':
        if a.task is None: p.error('--task required')
        return worker(run, a.phase, a.task)
    if a.action == 'continue':
        if a.task is None: p.error('--task required')
        return original.continue_task(run, a.phase, a.task)
    if a.action == 'array':
        print(f"0-{original.array_count(read(run.plan_path(a.phase)))-1}")
    else:
        original.set_control(run, a.phase, dict(pause='paused', resume='active', cancel='cancelled')[a.action])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
