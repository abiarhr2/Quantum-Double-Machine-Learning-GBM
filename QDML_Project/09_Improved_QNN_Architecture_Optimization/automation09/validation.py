"""Read-only scientific gates. No scheduler calls or model training."""
from pathlib import Path
import csv
import io
import math
import struct
import zlib
import numpy as np

from experiment09 import reporting, evaluation
from . import pipeline as worker
from experiment09.storage import checked, read, fingerprint
from experiment09.splits import crossfit
from experiment09.circuits import Config
from experiment09.training import schedule


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value):
    if isinstance(value, dict):
        return all(finite(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite(v) for v in value)
    return not isinstance(value, (int, float)) or math.isfinite(value)


def preflight(run, workbook=None):
    plan = read(run.plan_path('phase_a'))
    options = read(worker.CONFIG)
    require(plan['identity']['options'] == options, 'Configuration differs from Phase A')
    data = worker.load(Path(workbook) if workbook is not None else Path(plan['workbook']))
    actual = worker.identity(data, options)
    differences = [name for name in ('data', 'code', 'versions', 'options')
                   if actual[name] != plan['identity'][name]]
    if 'code' in differences:
        differences.extend('code:' + n for n, h in plan['identity']['code'].items()
                           if actual['code'].get(n) != h)
    require(not differences, 'Phase A identity mismatch: ' + ', '.join(differences))
    require(data.X.shape == (183, 12) and np.isfinite(data.X).all(), 'Unexpected/incomplete source data')
    require(len(set(data.patients)) == 183, 'Duplicate patient identifiers')
    return data, options


def expected_plan(run, phase, data, options):
    """Reconstruct the original plan without writing it or changing any selection."""
    if phase != 'phase_a':
        return worker.build_plan(run, phase, Path(read(run.plan_path('phase_a'))['workbook']), options)
    ident = worker.identity(data, options)
    reviews = {p: worker.prerequisite(run, p) for p in worker.PREVIOUS.get(phase, ())}
    plan = dict(phase=phase, workbook=str(Path(read(run.plan_path('phase_a'))['workbook']).resolve()),
                identity=ident, upstream={p: fingerprint(r) for p, r in reviews.items()})
    if phase in worker.SELECTION:
        plan['units'] = worker.selection_plan(data, options, ident, phase, reviews)
    elif phase == 'evaluation':
        winners = worker.finalists(run, reviews, options)
        folds = crossfit(data, options['outer_folds'], options['split_seed'])
        plan['units'] = list(worker.evaluation_units(data, ident, folds, winners, options['extended_seeds']))
        plan['frozen'] = evaluation.frozen_choice(winners)
        extra = worker.evaluation_units(data, ident, folds, [plan['frozen']] * len(folds), [options['split_seed']])
        plan['units'].extend(dict(u, role='frozen') for u in extra if u['key']['model'] == 'optimized')
    else:
        plan['frozen'] = reviews['evaluation']['frozen']
        plan['units'] = list(range(options['n_bootstrap']))
        plan['eligible'] = [bootstrap.draw(data, i, options)[3] is None for i in plan['units']]
    plan['chunk'] = 1 if phase == 'bootstrap' else options['chunk_size']
    return plan


def validate_plan(run, phase, data, options):
    plan = read(run.plan_path(phase))
    require(plan == expected_plan(run, phase, data, options), phase + ': manifest differs from original methodology')
    if phase != 'bootstrap':
        # Evaluation can intentionally reference one UID twice (nested and frozen roles).
        ids = [u['uid'] for u in plan['units']]
        require(phase == 'evaluation' or len(ids) == len(set(ids)), 'Duplicate selection units')
    return plan


def inspect_tasks(run, phase, plan):
    tasks = []
    for task in range(worker.array_count(plan)):
        path = run.receipt(phase, task)
        tasks.append(checked(path, dict(plan=fingerprint(plan), task=task)) if path.exists() else {'state': 'missing'})
    return tasks


def validate_fit(run, unit, need_checkpoint):
    k = unit['key']
    require(unit['uid'] == fingerprint(k), 'UID mismatch')
    result = checked(run.unit_path(unit['uid']), k)
    require(finite(result), 'Nonfinite result ' + unit['uid'])
    pred = np.asarray(result['pred'], dtype=float)
    require(pred.shape == (len(unit['parts'][-1]),) and np.isfinite(pred).all()
            and ((pred >= 0) & (pred <= 1)).all(), 'Invalid prediction vector')
    require(result['seconds'] >= 0, 'Negative runtime')
    if k['config']['model'] != 'mlp':
        worker.single(k['config'])
        hist = result['history']
        epochs = result['epochs']
        require(epochs == len(hist) and 0 < epochs <= k['epochs'], 'Incomplete epoch history')
        require(1 <= result['best_epoch'] <= epochs, 'Invalid best epoch')
        opts = k['identity']['options']
        if unit['parts'][1] is not None:
            require(all(h['validation'] is not None for h in hist), 'Missing stop losses')
            best_loss = hist[result['best_epoch'] - 1]['validation']
            eligible = [h['validation'] for h in hist if h['depth'] == k['config']['layers']]
            require(eligible and hist[result['best_epoch'] - 1]['depth'] == k['config']['layers']
                    and abs(best_loss - min(eligible)) < 1e-12, 'Wrong restored full-depth epoch')
        if need_checkpoint:
            state = checked(run.unit_path(unit['uid']).with_name('checkpoint.json'), k)
            require(finite(state), 'Nonfinite checkpoint')
            require(state['epoch'] == epochs and state['history'] == hist, 'Result/checkpoint disagree')
            require(np.shape(state['weights']) == (k['config']['layers'], Config(**k['config']).qubits, 3), 'Wrong weight shape')
            config = Config(**k['config'])
            depth, first = schedule(config, epochs - 1, opts['stage_epochs'])
            start = (depth - 1) * opts['stage_epochs'] if config.layerwise else 0
            require(state['stage'] == [depth, first] and state['adam']['t'] == epochs - start, 'Wrong optimizer stage/update count')
            shape = (depth - first, config.qubits, 3)
            require(all(np.shape(state['adam'][f]) == shape for f in ('fm', 'sm')), 'Wrong Adam moment shape')
            if unit['parts'][1] is not None:
                require(state['best']['epoch'] == result['best_epoch']
                        and abs(state['best']['loss'] - best_loss) < 1e-12, 'Wrong best checkpoint')
                require(epochs == k['epochs'] or state['stale'] >= opts['patience'], 'Training stopped prematurely')
            else:
                require(epochs == k['epochs'], 'Incomplete fixed-budget training')
    return result


def scientific_review(run, phase, plan, data):
    """Recalculate all report content from checked predictions, not scheduler exit codes."""
    if phase in worker.SELECTION:
        values = [validate_fit(run, u, True) for u in plan['units']]
        # Explicit OOF coverage/disjointness for every config, outer, seed and target.
        groups = {}
        outer = crossfit(data, plan['identity']['options']['outer_folds'], plan['identity']['options']['split_seed'])
        for u in plan['units']:
            k = u['key']
            group = (k['outer'], fingerprint(k['config']), k['seed'], k['target'])
            groups.setdefault(group, []).extend(u['parts'][-1])
        for (o, *_), idx in groups.items():
            require(sorted(idx) == sorted(outer[o][0].tolist()), 'Inner assessment coverage differs')
        review = reporting.selection(data, plan, values)
        for rows in review['ranking'].values():
            require(rows and all(r['config']['model'] == 'pca' for r in rows), 'Invalid selected architecture')
            require([r['combined'] for r in rows] == sorted(r['combined'] for r in rows), 'Invalid ranking')
        return review
    if phase == 'evaluation':
        values = [validate_fit(run, u, True) for u in plan['units']]
        return worker.external_review(data, plan, values)
    draws = []
    for i in plan['units']:
        r = checked(run.bootstrap_path(i), dict(plan=fingerprint(plan), iteration=i))
        require(finite(r) and r['iteration'] == i, 'Invalid bootstrap draw')
        idx, sample, folds, units = worker.bootstrap_units(plan, i, data)
        require(r['indices'] == idx.tolist() and r['sample_id'] == sample.identity(), 'Bootstrap sample mismatch')
        require(plan['eligible'][i] and r['status'] == 'accepted', 'Missing accepted bootstrap result')
        require(len(units) == 2 * plan['identity']['options']['outer_folds'],
                'Bootstrap must train exactly one QNN per nuisance target and outer fold')
        expected_unit_ids = [u['uid'] for u in units]
        require(r['unit_ids'] == expected_unit_ids,
                f"Bootstrap fit identities differ from the frozen QNN plan at draw {i}: recorded={r['unit_ids']}, expected={expected_unit_ids}")
        require(r['fold_ids'] == [worker.split_id(sample, fold) for fold in folds], 'Bootstrap fold IDs differ')
        require(r['idx_hash'] == worker.digest(idx) and r['fold_hash'] == worker.fold_digest(folds, len(idx)), 'Historical hashes differ')
        vals = [validate_fit(run, u, True) for u in units]
        table = worker.pooled(sample, units, vals)
        seed = plan['identity']['options']['bootstrap_seed'] + i
        require(r['training_seed'] == seed, 'Historical training seed differs')
        p = table['optimized_historical_v2', seed]
        score, _ = evaluation.score(sample.y, sample.d, p['g'], p['m'])
        require(dict(models=dict(optimized=score), differences={}) == r['inference'], 'Bootstrap inference differs from saved predictions')
        draws.append(r)
    require(any(r['status'] == 'accepted' for r in draws), 'No accepted bootstrap draws')
    return reporting.bootstrap_report(draws)


def approve_checked(run, phase, plan, data):
    expected = scientific_review(run, phase, plan, data)
    require(finite(expected), 'Nonfinite scientific report')
    if run.review_path(phase).exists():
        require(checked(run.review_path(phase), fingerprint(plan)) == expected, 'Existing review differs; refusing overwrite')
    else:
        worker.finalize(run, phase)
    require(checked(run.review_path(phase), fingerprint(plan)) == expected, 'Finalized review differs')
    required = ['summary.csv', 'comparison.png']
    if phase in worker.SELECTION:
        required += ['seed_metrics.csv', 'fit_metrics.csv', 'diagnostics.png']
    for name in required:
        path = run.directory(phase) / name
        require(path.exists() and path.stat().st_size > 0, 'Missing report export: ' + name)
    verify_exports(run, phase, plan, expected)
    from experiment09.storage import write
    approval = dict(phase=phase, review=fingerprint(expected))
    if run.approval_path(phase).exists():
        require(read(run.approval_path(phase)) == approval, 'Existing approval differs')
    else:
        write(run.approval_path(phase), approval)
    return expected


def verify_exports(run, phase, plan, review):
    """Validate CSV contents against reconstructed results, and complete PNG chunk CRCs."""
    exports = {}
    if phase in worker.SELECTION:
        exports['summary.csv'] = [dict(outer=outer, rank=rank, **row['config'],
            **{k: v for k, v in row.items() if k not in ('config', 'by_seed', 'resources', 'epochs')},
            epochs_g=row['epochs']['g'], epochs_m=row['epochs']['m'])
            for outer, ranking in review['ranking'].items() for rank, row in enumerate(ranking, 1)]
        exports['seed_metrics.csv'] = [dict(outer=outer, rank=rank, **row['config'], **metric)
            for outer, ranking in review['ranking'].items() for rank, row in enumerate(ranking, 1)
            for metric in row['by_seed']]
        fits = []
        for u in plan['units']:
            k = u['key']; r = checked(run.unit_path(u['uid']), k)
            fits.append(dict(unit=u['uid'], outer=k['outer'], inner=k['inner'], seed=k['seed'], target=k['target'],
                **k['config'], best_epoch=r['best_epoch'], epochs=r['epochs'], seconds=r['seconds'],
                convergence=r['convergence'], parameters=r['resources']['parameters'], circuit_depth=r['resources']['depth'],
                gate_counts=r['resources']['gates'], initial_gradient=r['history'][0]['gradient']['norm'],
                final_gradient=r['final_gradient']['norm']))
        exports['fit_metrics.csv'] = fits
    elif phase == 'evaluation':
        rows = [dict(protocol='nested', seed=seed, kind=kind, name=name, **r)
                for seed, result in review['by_seed'].items() for kind, values in result.items() for name, r in values.items()]
        rows.extend(dict(protocol='frozen', seed=review['primary_seed'], kind=kind, name=name, **r)
                    for kind, values in review['frozen_point_estimate'].items() for name, r in values.items())
        exports['summary.csv'] = rows
    else:
        exports['draws.csv'] = review['distribution']
        exports['rejected.csv'] = review['rejected']
        exports['summary.csv'] = [dict(kind=kind, name=name, mean=r['mean'], sd=r['sd'], ci_low=r['ci'][0], ci_high=r['ci'][1])
            for kind in ('models', 'differences') for name, r in review[kind].items()]
    for name, rows in exports.items():
        path = run.directory(phase) / name
        if not rows:
            if path.exists():
                with path.open(encoding='utf-8') as stream:
                    require(not list(csv.DictReader(stream)), 'Unexpected rows: ' + name)
            continue
        fields = list(dict.fromkeys(k for r in rows for k in r))
        stream = io.StringIO(newline='')
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
        require(path.exists() and path.read_bytes() == stream.getvalue().encode('utf-8'), 'CSV differs from checked results: ' + name)
    for name in ('comparison.png', 'diagnostics.png') if phase in worker.SELECTION else ('comparison.png',):
        payload = (run.directory(phase) / name).read_bytes()
        require(payload.startswith(b'\x89PNG\r\n\x1a\n'), 'Invalid PNG: ' + name)
        offset = 8
        ended = False
        while offset + 12 <= len(payload):
            length = struct.unpack('>I', payload[offset:offset+4])[0]
            chunk = payload[offset+4:offset+8+length]
            require(offset + length + 12 <= len(payload), 'Truncated PNG: ' + name)
            crc = struct.unpack('>I', payload[offset+8+length:offset+12+length])[0]
            require(zlib.crc32(chunk) & 0xffffffff == crc, 'Corrupted PNG: ' + name)
            offset += length + 12
            if chunk[:4] == b'IEND':
                ended = True
                break
        require(ended and offset == len(payload), 'Incomplete PNG: ' + name)
