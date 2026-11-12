"""Resume the PCA bootstrap from validated, atomically published results."""
import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from common import (HOME, atomic_json, digest, evaluate, fold_hash, identity,
                    indices, load_data, output, splits, valid)


RESULT_METRICS = (
    'theta', 'se', 'ic_low', 'ic_high', 'g_logloss', 'm_logloss',
    'g_brier', 'm_brier', 'training_s', 'variance_explained',
)


@contextmanager
def exclusive_lock(path):
    # The OS releases the lock on process death. Keep the inode in place so
    # concurrent processes always lock the same file.
    with path.open('a+b') as handle:
        handle.seek(0)
        if os.name == 'nt':
            # Use a kernel lock on the first byte for local Windows runs.
            import errno
            import msvcrt

            while True:
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno != errno.EACCES:
                        raise
                    time.sleep(0.05)
        else:
            from fcntl import LOCK_EX, lockf

            lockf(handle, LOCK_EX)
        yield


def read_json(path):
    try:
        result = json.loads(path.read_text(encoding='utf-8'))
    except (ValueError, UnicodeError) as exc:
        raise ValueError(f'{path}: JSON illisible') from exc
    if not isinstance(result, dict):
        raise ValueError(f'{path}: objet JSON attendu')
    return result


def check_identity(path, ident):
    if read_json(path) != ident:
        raise ValueError(f'{path}: identite experimentale incompatible')


def freeze_identity(out, ident):
    path = out / 'identity.json'
    with exclusive_lock(path.with_suffix('.lock')):
        if path.exists():
            check_identity(path, ident)
        else:
            atomic_json(path, ident)


def check_iteration(path, b, X, D, idx, ident):
    result = read_json(path)
    is_valid = valid(idx, D)
    expected = dict(idx_hash=digest(idx), identity=ident)
    for key, value in expected.items():
        if result.get(key) != value:
            raise ValueError(f'{path}: {key} incompatible')
    if type(result.get('b')) is not int or result['b'] != b:
        raise ValueError(f'{path}: b incompatible')
    if result.get('valid') is not is_valid:
        raise ValueError(f'{path}: valid incompatible')

    metrics = ('temps_s',)
    if is_valid:
        metrics += RESULT_METRICS
        expected_fold_hash = fold_hash(splits(X[idx], D[idx], b, idx), len(idx))
        if result.get('fold_hash') != expected_fold_hash:
            raise ValueError(f'{path}: fold_hash incompatible ou manquant')
    for key in metrics:
        value = result.get(key)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f'{path}: {key} manquant ou non fini')


def resume_iteration(out, b, X, Y, D, cfg, ident):
    path = out / f'iteration_{b:04d}.json'
    idx = indices(b, len(Y))
    if path.exists():
        check_iteration(path, b, X, D, idx, ident)
        return False
    with exclusive_lock(path.with_suffix('.lock')):
        # Another worker may have finished while this worker waited.
        if path.exists():
            check_iteration(path, b, X, D, idx, ident)
            return False
        start = time.perf_counter()
        result = dict(b=b, idx_hash=digest(idx), valid=valid(idx, D), identity=ident)
        if result['valid']:
            result.update(evaluate(X[idx], Y[idx], D[idx], cfg, seed=b, groups=idx))
        result['temps_s'] = time.perf_counter() - start
        atomic_json(path, result)
        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--end', type=int, default=1000)
    parser.add_argument('--skip-original', action='store_true')
    parser.add_argument('--no-compare', action='store_true')
    parser.add_argument('--check-only', action='store_true',
                        help='Verifier les JSON existants et compter les iterations manquantes')
    parser.add_argument('--config', default=str(HOME / 'results/selection/selected.json'))
    parser.add_argument('--out-dir', default=str(HOME / 'results/bootstrap'))
    args = parser.parse_args()
    if not 0 <= args.start < args.end <= 1000:
        parser.error('0 <= start < end <= 1000')
    out = Path(args.out_dir).resolve()
    cfg = read_json(Path(args.config))
    X, Y, D = load_data()
    ident = identity(X, Y, D, cfg)
    batch = range(args.start, args.end)

    if args.check_only:
        manifest = out / 'identity.json'
        if manifest.exists():
            check_identity(manifest, ident)
        checked = 0
        for b in batch:
            path = out / f'iteration_{b:04d}.json'
            if path.exists():
                check_iteration(path, b, X, D, indices(b, len(Y)), ident)
                checked += 1
        print(f'{checked} JSON valides, {len(batch) - checked} iterations manquantes')
        return

    out = output(out)
    freeze_identity(out, ident)
    if not args.skip_original:
        original = out / 'original.json'
        with exclusive_lock(original.with_suffix('.lock')):
            if not original.exists():
                atomic_json(original, evaluate(X, Y, D, cfg))

    computed = sum(resume_iteration(out, b, X, Y, D, cfg, ident) for b in batch)
    print(f'{computed} iterations calculees, {len(batch) - computed} JSON valides conserves')
    if not args.no_compare and all((out / f'iteration_{b:04d}.json').exists() for b in range(1000)):
        subprocess.run([sys.executable, str(HOME / 'compare_qnn_pca.py'),
                        '--pca-dir', str(out)], check=True)


if __name__ == '__main__':
    main()
