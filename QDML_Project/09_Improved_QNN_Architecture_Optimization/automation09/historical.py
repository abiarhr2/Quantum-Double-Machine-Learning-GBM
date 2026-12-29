"""Read-only historical reuse. Never imports or executes historical training scripts."""
from pathlib import Path
import ast
import csv
import hashlib
import json
import math
import numpy as np
from experiment09.storage import read, write, fingerprint

HOME = Path(__file__).resolve().parents[1]
ROOT = HOME.parent

NAMES = ('MLP', 'QNN_original', 'QNN_12_optimized', 'PCA_QNN')
LIMITATIONS = {
    'MLP': 'No per-iteration sample/fold manifest or recorded execution environment in 04; source reconstruction alone cannot certify historical pairing.',
    'QNN_original': 'Same limitation as MLP (04); marginal saved estimates reused, paired intervals blocked.',
    'QNN_12_optimized': '05 records every sample hash but only a global fold fingerprint for b=0,1,2; per-iteration paired intervals blocked.',
    'PCA_QNN': '07 records per-iteration sample/fold hashes and a data/configuration/version identity; pairing checked on every iteration.'}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def load_bundle():
    config = read(HOME / 'configs' / 'remaining_workflow.json')
    envelope = read(HOME / config['reference_bundle'])
    need(fingerprint(envelope['payload']) == envelope['checksum'], 'Historical bundle checksum mismatch')
    return envelope['payload']


def audit(data, options, bundle=None):
    import pandas as pd
    from experiment09 import worker as original
    from . import pipeline
    if bundle is None:
        bundle = load_bundle()
    need(bundle['data_identity'] == data.identity(), 'Historical patient/data identity mismatch')
    need(len(bundle['iterations']) == options['n_bootstrap'], 'Incomplete historical bootstrap bundle')
    versions = original.identity(data, options)['versions']
    need(all(versions[k] == v for k, v in bundle['fold_versions'].items()), 'Historical split/numerical dependency mismatch')
    folds05 = hashlib.md5()
    for b in range(options['n_bootstrap']):
        r = bundle['iterations'][str(b)]
        idx, sample, folds = pipeline.historical_draw(data, b, options)
        need(r['idx_hash'] == pipeline.digest(idx), f'Historical patient draw differs: {b}')
        need(r['fold_hash'] == pipeline.fold_digest(folds, len(idx)), f'Historical folds differ: {b}')
        need(r['seed'] == options['bootstrap_seed'] + b, 'Historical training seed mismatch')
        if b < 3:
            labels = np.empty(len(idx), dtype=np.int64)
            for k, (_, test) in enumerate(folds): labels[test] = k
            folds05.update(labels.tobytes())
        need(set(r['models']) == set(NAMES), 'Missing historical model')
        for model in r['models'].values():
            need(all(math.isfinite(float(model[k])) for k in ('theta', 'se')) and model['se'] >= 0,
                 f'Nonfinite historical estimate: {b}')
    if options['n_bootstrap'] >= 3:
        need(folds05.hexdigest()[:12] == bundle['reference05_first_three_folds'], '05 reference fold fingerprint mismatch')
    legacy_hash = hashlib.sha256(pd.DataFrame(data.X).to_csv(index=False).encode()
        + data.y.tobytes() + data.d.tobytes()).hexdigest()
    legacy_check = dict(recorded=bundle['legacy07_data_hash'], locally_recomputed=legacy_hash,
        pandas_version=pd.__version__, matches=(legacy_hash == bundle['legacy07_data_hash']))
    return dict(bundle_checksum=fingerprint(bundle), iterations=len(bundle['iterations']),
                paired_verified_models=['PCA_QNN'], limitations=bundle['limitations'],
                legacy07_data_hash=legacy_check,
                source_files=len(bundle['source_hashes']), data_identity=bundle['data_identity'])


def rows_from_csv(directory):
    rows = {}
    for path in sorted(directory.glob('boot_*_*.csv')):
        with path.open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                b = int(row['b'])
                need(b not in rows, f'Duplicate historical iteration {b}: {path}')
                rows[b] = row
    need(set(rows) == set(range(1000)), 'Historical directory must contain the complete 1,000 iterations: ' + str(directory))
    return rows


def build_bundle(output=None):
    """Explicit local packaging step: consumes existing results, never trains anything."""
    import pandas as pd
    from experiment09.storage import fingerprint
    root = ROOT
    d04 = root / 'Projet_qdml_bootstrap/04_MLP_Optimized_vs_QNN_NonOptimized_Bootstrap'
    d05 = root / 'Projet_qdml_bootstrap/05_QNN_Optimized_Paired_Bootstrap'
    r04 = d04 / 'resultats_bootstrap_MLP_Optimized_Not_QNN_Optimized'
    r05 = d05 / 'resultats_bootstrap_QNN_OPT'  # Deliberately NOT the incomplete sibling copy.
    d07 = root / '07_QNN_PCA_Optimization'
    r07 = d07 / 'results/bootstrap'
    workbook = HOME.parent / 'data' / 'GBM_GBS.xlsx'
    source_tree = ast.parse((d05/'05_QNN_Optimized_Paired_Bootstrap.py').read_text(encoding='utf-8-sig'))
    columns = next(ast.literal_eval(n.value) for n in source_tree.body if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == 'SELECTED_RADIO' for t in n.targets))
    frame = pd.read_excel(workbook, header=3).rename(columns=str.strip).dropna(subset=['name'])
    patients = frame['name'].astype(str).str.strip().to_numpy()
    X = frame[columns].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
    y = frame['name'].astype(str).str.endswith('GSM').to_numpy(dtype=int)
    d = (frame['Edema'] == 'Y').to_numpy(dtype=int)
    need(len(patients) == 183 and len(set(patients)) == 183 and X.shape == (183, 12),
         'Unexpected historical patient/features table')
    data_identity = fingerprint([hashlib.sha256(a.tobytes()).hexdigest() for a in (X, y, d)] + [patients.tolist()])
    workbook04 = root / 'Projet_qdml_bootstrap/data/GBM_GBS.xlsx'
    need(hashlib.sha256(workbook.read_bytes()).hexdigest() == hashlib.sha256(workbook04.read_bytes()).hexdigest(),
         'Historical Excel files differ')
    old, optimized = rows_from_csv(r04), rows_from_csv(r05)
    config05 = read(r05 / 'config_QNN_OPT.json')
    cfg07 = read(r07 / 'identity.json')
    legacy_hash = hashlib.sha256(pd.DataFrame(X).to_csv(index=False).encode() + y.tobytes() + d.tobytes()).hexdigest()
    need(config05['n'] == cfg07['n'] == len(d) == 183, 'Historical cohort size mismatch')
    need(config05['boot_seed'] == cfg07['boot_seed'] == 0 and config05['n_folds'] == cfg07['folds'] == 5, 'Historical split settings differ')
    need(config05['sklearn'] == cfg07['sklearn'], 'Historical sklearn versions differ')
    files = list(r04.glob('boot_*_*.csv')) + list(r05.glob('boot_*_*.csv')) + list(r07.glob('iteration_*.json'))
    files += [r05/'config_QNN_OPT.json', r07/'identity.json',
        d04/'04_MLP_Optimized_vs_QNN_NonOptimized_Bootstrap.py', d05/'05_QNN_Optimized_Paired_Bootstrap.py',
        d07/'common.py', d07/'bootstrap_qnn_pca.py', workbook, workbook04]
    bundle = dict(schema=3, data_identity=data_identity,
        legacy07_data_hash=cfg07['data_hash'],
        legacy07_data_hash_note='The original value hashes pandas DataFrame.to_csv bytes; the pandas version was not recorded in the 07 identity. This Windows rebuild did not reproduce that CSV-byte hash with pandas 3.1.1, although stable numeric-array identity, exact source-workbook SHA, and all per-iteration sample/fold hashes match.',
        fold_versions={'scikit-learn': cfg07['sklearn']},
        configs=dict(QNN_12_optimized=config05, PCA_QNN=cfg07['config'],
                     MLP=dict(hidden=32, alpha=10, max_iter=500, seed='b'),
                     QNN_original=dict(qubits=12, layers=1, epochs=40, lr=.2, seed='b')),
        source_hashes={str(p.relative_to(root)).replace('\\', '/'): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)},
        complete05_directory=str(r05.relative_to(root)).replace('\\', '/'),
        reference05_first_three_folds=config05['fold_hash'], limitations=LIMITATIONS, iterations={})
    options = read(HOME / 'configs' / 'experiment09.json')
    for b in range(1000):
        pca = read(r07/f'iteration_{b:04d}.json')
        idx = np.random.RandomState(options['bootstrap_seed'] + b).choice(len(d), len(d), replace=True)
        idx_hash = hashlib.md5(np.asarray(idx, dtype=np.int64).tobytes()).hexdigest()[:12]
        need(pca['valid'] and pca['b'] == b and pca['identity'] == cfg07, f'Invalid PCA iteration {b}')
        need(pca['idx_hash'] == optimized[b]['idx_hash'] == idx_hash, f'Historical sampling mismatch {b}')
        models = dict(MLP=dict(theta=float(old[b]['NN']), se=float(old[b]['NN_se'])),
            QNN_original=dict(theta=float(old[b]['QNN']), se=float(old[b]['QNN_se'])),
            QNN_12_optimized=dict(theta=float(optimized[b]['QNN_OPT']), se=float(optimized[b]['QNN_OPT_se'])),
            PCA_QNN={k: pca[k] for k in ('theta', 'se', 'g_logloss', 'm_logloss')})
        need(not optimized[b].get('erreur'), f'Historical failure in iteration {b}')
        need(all(math.isfinite(v) for m in models.values() for v in m.values()), 'Nonfinite historical value')
        bundle['iterations'][str(b)] = dict(idx_hash=pca['idx_hash'], fold_hash=pca['fold_hash'], seed=b, models=models)
    from experiment09.data import Data
    validation = audit(Data(X, y, d, patients), options, bundle)
    destination = output or HOME/'historical_bootstrap/references.json'
    envelope = dict(checksum=fingerprint(bundle), payload=bundle)
    if destination.exists():
        previous = read(destination)
        if previous != envelope:
            need(fingerprint(previous.get('payload')) == previous.get('checksum'), 'Existing reference bundle checksum is invalid')
            old_payload = dict(previous['payload']); new_payload = dict(bundle)
            old_payload.pop('legacy07_data_hash', None); new_payload.pop('legacy07_data_hash', None)
            old_payload.pop('legacy07_data_hash_note', None); new_payload.pop('legacy07_data_hash_note', None)
            need(old_payload == new_payload, 'Existing reference bundle differs beyond hash metadata; refusing overwrite')
            write(destination, envelope)
    else:
        write(destination, envelope)
    return dict(path=str(destination), checksum=envelope['checksum'], iterations=1000,
                source_files=len(files), audit=validation)


def comparison(draws):
    bundle = load_bundle()
    need({r['iteration'] for r in draws} == {int(b) for b in bundle['iterations']}, 'Incomplete optimized bootstrap')
    series = {name: [] for name in ('optimized', *NAMES)}
    ses = {name: [] for name in series}
    merged = []
    for draw in sorted(draws, key=lambda r: r['iteration']):
        b = draw['iteration']; ref = bundle['iterations'][str(b)]
        need(draw['status'] == 'accepted' and draw['idx_hash'] == ref['idx_hash'] and draw['fold_hash'] == ref['fold_hash']
             and draw['training_seed'] == ref['seed'], 'New QNN does not match historical bootstrap conventions')
        models = dict(ref['models'], optimized=draw['inference']['models']['optimized'])
        for name, metrics in models.items():
            series[name].append(metrics['theta']); ses[name].append(metrics['se'])
            merged.append(dict(iteration=b, model=name, theta=metrics['theta'], se=metrics['se']))
    summary = []
    for name in series:
        theta = np.asarray(series[name]); se = np.asarray(ses[name])
        need(np.isfinite(theta).all() and np.isfinite(se).all(), 'Nonfinite comparison input')
        lo, hi = np.quantile(theta, [.025, .975], method='linear')
        summary.append(dict(model=name, n=len(theta), theta_mean=float(theta.mean()), theta_median=float(np.median(theta)),
            bootstrap_sd=float(theta.std(ddof=1)), mean_analytic_se=float(se.mean()), median_analytic_se=float(np.median(se)),
            ci_low=float(lo), ci_high=float(hi)))
    differences = []
    for name in NAMES:
        d = np.asarray(series['optimized']) - np.asarray(series[name])
        verified = name == 'PCA_QNN'
        lo, hi = np.quantile(d, [.025, .975], method='linear') if verified else (None, None)
        differences.append(dict(contrast='optimized - ' + name,
            status='paired_verified' if verified else 'blocked_insufficient_iteration_provenance',
            n_verified=len(d) if verified else 0, descriptive_difference_of_means=float(d.mean()),
            ci_low=float(lo) if verified else None, ci_high=float(hi) if verified else None,
            limitation=bundle['limitations'][name]))
    return dict(summary=summary, differences=differences, distribution=merged,
                limitations=bundle['limitations'], legacy07_data_hash=bundle['legacy07_data_hash'],
                legacy07_data_hash_note=bundle['legacy07_data_hash_note'],
                reference_checksum=fingerprint(bundle))


def export_comparison(directory, draws):
    from experiment09 import reporting
    result = comparison(draws)
    directory.mkdir(parents=True, exist_ok=True)
    write(directory/'historical_comparison.json', result)
    for name, rows in (('historical_summary.csv', result['summary']), ('historical_paired_differences.csv', result['differences']),
                       ('historical_bootstrap_estimates.csv', result['distribution'])):
        reporting.csv_export(directory/name, rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for row in result['summary']:
        name = row['model']
        vals = [r['theta'] for r in result['distribution'] if r['model'] == name]
        axes[0].hist(vals, bins=30, histtype='step', label=name)
    axes[0].set(xlabel='θ bootstrap', ylabel='Itérations'); axes[0].legend(fontsize=8)
    for i, r in enumerate(result['summary']):
        axes[1].plot([r['ci_low'],r['ci_high']], [i,i]); axes[1].plot(r['theta_mean'], i, 'o')
    axes[1].set_yticks(range(len(result['summary'])), [r['model'] for r in result['summary']])
    axes[1].axvline(0, color='black', ls=':'); axes[1].set_xlabel('θ moyen et IC percentile 95 %')
    fig.tight_layout(); fig.savefig(directory/'historical_comparison.png', dpi=160); plt.close(fig)
    lines = ['# Comparaison bootstrap — nouveau QNN et références historiques', '',
        'Les références historiques sont chargées, jamais réentraînées. Les seeds du nouveau QNN et les groupes numériques des plis suivent b=0,…,999.', '',
        '| Modèle | N | θ moyen | SD bootstrap | SE analytique moyen | IC percentile 95 % |', '|---|---|---|---|---|---|']
    for r in result['summary']:
        lines.append(f"| {r['model']} | {r['n']} | {r['theta_mean']:.6f} | {r['bootstrap_sd']:.6f} | {r['mean_analytic_se']:.6f} | [{r['ci_low']:.6f}, {r['ci_high']:.6f}] |")
    lines += ['', 'Le SD bootstrap estime la dispersion entre tirages ; le SE analytique moyen est la moyenne des SE enregistrés dans chaque tirage. Ce sont deux quantités distinctes.', '',
        '| Contraste | Statut | N vérifiés | Différence descriptive des moyennes | IC apparié 95 % |', '|---|---|---|---|---|']
    for r in result['differences']:
        ci = f"[{r['ci_low']:.6f}, {r['ci_high']:.6f}]" if r['ci_low'] is not None else 'Non calculé'
        lines.append(f"| {r['contrast']} | {r['status']} | {r['n_verified']} | {r['descriptive_difference_of_means']:.6f} | {ci} |")
    lines += ['', '## Limites de provenance et interprétation', '']
    lines.append(f"- Empreinte CSV historique 07 : `{result['legacy07_data_hash']}`. {result['legacy07_data_hash_note']}")
    lines += ['- ' + name + ': ' + reason for name, reason in result['limitations'].items()]
    lines += ['', 'Aucune AUC, log-loss ou prédiction historique absente n’est reconstruite à partir de θ. Une différence de θ ne mesure pas une amélioration prédictive ; un θ positif ne prouve pas un effet causal significatif.',
              'Petit échantillon (183), déséquilibre de l’œdème et hypothèses d’identification causale restent des limites. Le bootstrap conditionne sur une configuration figée ; il ne répète pas sa sélection.',
              'Le choix modal provient de la même cohorte. Ni le bootstrap conditionnel ni l’évaluation figée ne remplacent une validation indépendante.',
              'Le retrait de D1 est un choix conservateur pour limiter la complexité, sans preuve que le re-uploading entraîne nécessairement un surapprentissage.']
    (directory/'EXPERIMENT_09_HISTORICAL_COMPARISON.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return result


if __name__ == '__main__':
    print(json.dumps(build_bundle(), indent=2))
