"""Read-only audit of downloaded Experiment 09; never trains or submits jobs.

Run from this directory with dependencies in requirements.txt available:
python analyze_downloaded_results.py --download C:\\exp09
Outputs are written only beside this script. Existing experimental files are read only.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
from itertools import product
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
HOME = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(HOME / 'analysis_plots' / '.matplotlib'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import log_loss, roc_auc_score
from experiment09.data import load, WORKBOOK, preprocessing
from experiment09.splits import nested, split_id, crossfit
from experiment09.storage import fingerprint


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def snapshot(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob('*')) if p.is_file()}


def table(rows, fields):
    return '| ' + ' | '.join(fields) + ' |\n|' + '|'.join(['---'] * len(fields)) + '|\n' + '\n'.join(
        '| ' + ' | '.join(f'{r[f]:.6f}' if isinstance(r[f], float) else str(r[f]) for f in fields) + ' |' for r in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', type=Path, default=Path(r'C:\exp09'))
    args = parser.parse_args()
    root = args.download.resolve()
    before = snapshot(root)
    source_before = snapshot(HOME / 'experiment09')
    plotdir = HOME / 'analysis_plots'
    plotdir.mkdir(exist_ok=True)
    phase = root / 'results' / 'exp09' / 'phase_a'
    plan = read(phase / 'plan.json')
    data = load(WORKBOOK)
    warnings = []
    checks = Counter()

    def check(condition, name):
        if not condition:
            raise ValueError('Validation failed: ' + name)
        checks[name] += 1

    check(data.identity() == plan['identity']['data'], 'dataset_identity')
    check(np.isfinite(data.X).all(), 'finite_dataset')
    check(len(set(data.patients)) == len(data.y) == 183, 'unique_183_patients')
    code_diff = [name for name, sha in plan['identity']['code'].items()
                 if hashlib.sha256((HOME / 'experiment09' / name).read_bytes().replace(b'\r\n', b'\n')).hexdigest() != sha]
    if code_diff:
        warnings.append('Empreinte source DICO différente du code local : ' + ', '.join(code_diff) + '. Version exécutée à récupérer ; prétraitement historique exact non certifiable à partir du seul code local.')
    splits = {(o, i): p for o, i, p in nested(data, plan['identity']['options'])}
    outer_train = {o: tr for o, (tr, _) in enumerate(crossfit(data, 5, 42))}
    units = plan['units']
    check(len(units) == 540 and len({u['uid'] for u in units}) == 540, '540_unique_units')
    actual_grid = Counter((u['key']['outer'], u['key']['inner'], u['key']['seed'], u['key']['target'], u['key']['config']['lr']) for u in units)
    expected_grid = Counter(product(range(5), range(3), (1, 42, 123), ('g', 'm'), plan['identity']['options']['learning_rates']))
    check(actual_grid == expected_grid, 'exact_configuration_grid')
    check(all(u['key']['config'] == dict(lr=u['key']['config']['lr'], layers=3, std=.1, model='pca', reupload=False, layerwise=False) and u['key']['epochs'] == 300 for u in units), 'fixed_configuration')
    cached = root / 'checkpoints' / 'exp09'
    check({p.parent.name for p in cached.glob('*/result.json')} == {u['uid'] for u in units}, 'exact_result_inventory')
    check({p.parent.name for p in cached.glob('*/checkpoint.json')} == {u['uid'] for u in units}, 'exact_checkpoint_inventory')
    values = []
    fits = []
    pools = defaultdict(list)
    for u in units:
        k = u['key']
        uid = u['uid']
        check(fingerprint(k) == uid, 'unit_uid')
        check(k['identity'] == plan['identity'], 'unit_identity')
        check(k['sample'] == data.identity(), 'unit_sample')
        parts = [np.array(p, dtype=int) for p in u['parts']]
        check(all(np.array_equal(a, b) for a, b in zip(parts, splits[k['outer'], k['inner']], strict=True)), 'exact_nested_split')
        check(split_id(data, parts) == k['split'], 'split_hash')
        for suffix in ('result', 'checkpoint'):
            envelope = read(cached / uid / (suffix + '.json'))
            check(envelope['key'] == k and fingerprint(envelope['value']) == envelope['checksum'], suffix + '_checksum_key')
            if suffix == 'result':
                result = envelope['value']
            else:
                state = envelope['value']
        pred = np.array(result['pred'])
        check(len(pred) == len(parts[-1]) and np.isfinite(pred).all() and ((pred >= 0) & (pred <= 1)).all(), 'finite_valid_predictions')
        hist = result['history']
        check(result['epochs'] == state['epoch'] == len(hist) and hist == state['history'], 'checkpoint_history_epochs')
        check(state['adam']['t'] == state['epoch'], 'adam_step_count')
        check((result['convergence'] == 'early_stop' and state['stale'] >= 30 and state['epoch'] < 300) or (result['convergence'] == 'budget_reached' and state['epoch'] == 300), 'terminal_training_condition')
        check(result['best_epoch'] == state['best']['epoch'] and 1 <= result['best_epoch'] <= result['epochs'], 'best_epoch')
        check(np.isclose(min(h['validation'] for h in hist), state['best']['loss'], rtol=0, atol=1e-12), 'best_validation')
        check(all(np.isfinite(h['train']) and np.isfinite(h['validation']) for h in hist), 'finite_losses')
        check(np.isfinite(result['seconds']) and result['seconds'] >= 0, 'finite_runtime')
        for field in ('weights',):
            check(np.isfinite(state[field]).all() and np.isfinite(state['best'][field]).all(), 'finite_weights')
        check(all(np.isfinite(state['adam'][f]).all() for f in ('fm', 'sm')), 'finite_adam')
        best = hist[result['best_epoch'] - 1]
        y = data.target(k['target'])[parts[-1]]
        row = dict(record_type='fit', phase='A', status='completed_verified', uid=uid,
                   outer=k['outer'], inner=k['inner'], seed=k['seed'], target=k['target'],
                   **k['config'], qubits=4, log_loss=float(log_loss(y, pred, labels=[0, 1])),
                   auc=float(roc_auc_score(y, pred)), epochs=result['epochs'], best_epoch=result['best_epoch'],
                   seconds=result['seconds'], convergence=result['convergence'],
                   stop_loss=best['validation'], train_loss_preupdate=best['train'],
                   approximate_stop_train_gap=best['validation'] - best['train'],
                   source_file=str(cached / uid / 'result.json'), result_sha256=before[str((cached / uid / 'result.json').relative_to(root))])
        fits.append(row)
        pools[k['outer'], k['config']['lr'], k['seed'], k['target']].append((parts[-1], pred))
        values.append(result)
    tasks = sorted((phase / 'tasks').glob('*.json'))
    check(len(tasks) == 54, '54_task_receipts')
    task_ids = []
    for path in tasks:
        t = read(path)
        check(t['checksum'] == fingerprint(t['value']) and t['key']['plan'] == fingerprint(plan), 'task_checksum_plan')
        check(t['value']['state'] == 'done', 'task_done')
        task_ids.append(t['key']['task'])
        check(all((root / 'logs' / ('exp09_' + t['value']['job'] + suffix)).exists() for suffix in ('.out', '.err')), 'receipt_log_pair')
    check(sorted(task_ids) == list(range(54)), 'exact_task_ids')
    logs = list((root / 'logs').glob('*.out')) + list((root / 'logs').glob('*.err'))
    check(len(logs) == 108, '108_slurm_logs')
    nonempty_logs = [str(p) for p in logs if p.stat().st_size]
    if nonempty_logs:
        warnings.append('Journaux non vides à examiner : ' + ', '.join(nonempty_logs))
    warnings.append('Journaux SLURM vides : aucun diagnostic de sortie système ni état sacct disponible ; fin des calculs établie par résultats, checkpoints et reçus, pas par les logs seuls.')
    # Check local preprocessing without fitting any predictive model.
    for parts in splits.values():
        prep = preprocessing('pca')
        prep.fit(data.X[parts[0]])
        for part in parts:
            transformed = prep.transform(data.X[part])
            check(transformed.shape == (len(part), 4) and np.isfinite(transformed).all(), 'local_preprocessing_dimensions_finite')
    seeds = sorted({k[2] for k in pools})
    rates = sorted({k[1] for k in pools})
    seed_rows = []
    for outer in range(5):
        for lr in rates:
            for seed in seeds:
                row = dict(record_type='pooled_seed', phase='A', status='recomputed_inner_validation', outer=outer, lr=lr, seed=seed)
                for target in ('g', 'm'):
                    pairs = pools[outer, lr, seed, target]
                    idx = np.concatenate([p[0] for p in pairs])
                    pred = np.concatenate([p[1] for p in pairs])
                    check(sorted(idx.tolist()) == sorted(outer_train[outer].tolist()), 'inner_oof_coverage')
                    y = data.target(target)[idx]
                    ll = float(log_loss(y, pred, labels=[0, 1]))
                    manual = float(-np.mean(y * np.log(np.clip(pred, np.finfo(float).eps, 1 - np.finfo(float).eps)) + (1-y) * np.log(1 - np.clip(pred, np.finfo(float).eps, 1 - np.finfo(float).eps))))
                    check(abs(ll - manual) < 1e-12, 'independent_logloss_recalculation')
                    row['LL_' + target] = ll
                    row['AUC_' + target] = float(roc_auc_score(y, pred))
                row['combined'] = (row['LL_g'] + row['LL_m']) / 2
                seed_rows.append(row)
    ranking = []
    for outer in range(5):
        rows = []
        for lr in rates:
            sub = [r for r in seed_rows if r['outer'] == outer and r['lr'] == lr]
            row = dict(record_type='outer_config', phase='A', outer=outer, lr=lr,
                       status='reconstructed_not_approved', layers=3, std=.1, qubits=4,
                       seed_sd=float(np.std([r['combined'] for r in sub], ddof=1)))
            for metric in ('LL_g', 'LL_m', 'AUC_g', 'AUC_m', 'combined'):
                row[metric] = float(np.mean([r[metric] for r in sub]))
            rows.append(row)
        rows.sort(key=lambda r: (r['combined'], fingerprint(dict(lr=r['lr'], layers=3, std=.1, model='pca', reupload=False, layerwise=False))))
        for rank, row in enumerate(rows, 1):
            row['rank'] = rank
            row['proposed_for_B'] = rank <= 2
            ranking.append(row)
    # Independently match the original selector (no training imports are executed).
    from experiment09.reporting import selection
    original = selection(data, plan, values)['ranking']
    for row in ranking:
        expected = original[str(row['outer'])][row['rank'] - 1]
        check(expected['config']['lr'] == row['lr'] and abs(expected['combined'] - row['combined']) < 1e-12, 'matches_original_selector')
    missing = [str(phase / name) for name in ('review.json', 'approval.json', 'summary.csv', 'seed_metrics.csv') if not (phase / name).exists()]
    statuses = [dict(record_type='phase_status', phase='A', status='540_fits_verified_finalization_missing')]
    for ph in ('phase_b', 'phase_c', 'phase_d1', 'phase_d2', 'evaluation', 'bootstrap'):
        check(not (root / 'results' / 'exp09' / ph).exists(), 'later_phase_absent_' + ph)
        missing.append(str(root / 'results' / 'exp09' / ph))
        statuses.append(dict(record_type='phase_status', phase=ph, status='absent_from_download_remote_status_unknown'))
    warnings.append('Finalisation/approbation de A et phases ultérieures absentes du téléchargement ; aucune architecture finale validée.')
    all_rows = fits + seed_rows + ranking + statuses
    fields = list(dict.fromkeys(k for row in all_rows for k in row))
    with (HOME / 'EXPERIMENT_09_RESULTS_SUMMARY.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10})
    fig, ax = plt.subplots(figsize=(9, 5))
    for outer in range(5):
        sub = sorted([r for r in ranking if r['outer'] == outer], key=lambda r: r['lr'])
        ax.errorbar([r['lr'] for r in sub], [r['combined'] for r in sub], yerr=[r['seed_sd'] for r in sub], marker='o', capsize=3, label=f'Pli externe {outer+1}')
    ax.set(xscale='log', xlabel='Learning rate (Adam)', ylabel='Log-loss combinée, validation interne', title='Phase A : moyenne ± écart-type des 3 seeds')
    ax.legend()
    fig.tight_layout(); fig.savefig(plotdir / 'phase_a_learning_rates.png', dpi=170); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, target in zip(axes, ('g', 'm')):
        for outer in range(5):
            sub = sorted([r for r in ranking if r['outer'] == outer], key=lambda r: r['lr'])
            ax.plot([r['lr'] for r in sub], [r['LL_'+target] for r in sub], 'o-', label=f'Pli {outer+1}')
        ax.set(xscale='log', xlabel='Learning rate', ylabel='Log-loss interne', title=f'Cible {target}')
    axes[1].legend(); fig.tight_layout(); fig.savefig(plotdir / 'phase_a_targets.png', dpi=170); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].boxplot([[r['seconds'] for r in fits if r['lr'] == lr] for lr in rates], tick_labels=[str(lr) for lr in rates])
    axes[0].set(xlabel='Learning rate', ylabel='Secondes par fit', title='Temps enregistrés (90 fits / LR)')
    axes[1].boxplot([[r['approximate_stop_train_gap'] for r in fits if r['target'] == t] for t in ('g', 'm')], tick_labels=['g', 'm'])
    axes[1].axhline(0, color='black', ls=':'); axes[1].set(ylabel='Loss arrêt - loss entraînement (approx.)', title='Écart au meilleur epoch d’arrêt')
    fig.tight_layout(); fig.savefig(plotdir / 'phase_a_runtime_and_gaps.png', dpi=170); plt.close(fig)
    winners = [r for r in ranking if r['rank'] == 1]
    aggregate = []
    for lr in rates:
        sub = [r for r in ranking if r['lr'] == lr]
        fs = [r for r in fits if r['lr'] == lr]
        aggregate.append(dict(lr=lr, LL_g=float(np.mean([r['LL_g'] for r in sub])), LL_m=float(np.mean([r['LL_m'] for r in sub])), combined=float(np.mean([r['combined'] for r in sub])), sd_between_outer=float(np.std([r['combined'] for r in sub], ddof=1)), seconds_mean=float(np.mean([r['seconds'] for r in fs]))))
    auc_rows = [{k: r[k] for k in ('outer', 'lr', 'AUC_g', 'AUC_m')} for r in winners]
    top_two = [dict(outer=o, LR_1=next(r['lr'] for r in ranking if r['outer'] == o and r['rank'] == 1), LR_2=next(r['lr'] for r in ranking if r['outer'] == o and r['rank'] == 2)) for o in range(5)]
    warning_text = '\n'.join('- ' + w for w in warnings)
    missing_text = '\n'.join('- `' + x + '`' for x in missing)
    rank_text = table(ranking, ['outer', 'rank', 'lr', 'LL_g', 'LL_m', 'combined', 'seed_sd'])
    winner_text = table(winners, ['outer', 'lr', 'LL_g', 'LL_m', 'combined', 'seed_sd'])
    report = f'''# Expérience 09 — analyse des fichiers DICO téléchargés

## Conclusion et périmètre

Les **540 fits de la phase A sont présents et vérifiés**, avec 540 checkpoints cohérents et 54 reçus de tâches terminées. Aucun résultat des phases B, C, D1, D2, évaluation finale ou bootstrap n’est présent dans `{root}`. Cela ne prouve pas leur absence sur DICO. La sélection finale de A n’est pas matérialisée par un review/approval ; les classements ci-dessous sont **recalculés**, non approuvés. Il n’existe donc aucune architecture finale optimisée démontrée par ce téléchargement.

## Provenance et contrôles

Données locales : `{WORKBOOK}`, 183 patients, 12 variables radiomiques, cibles g = suffixe GSM (1, GBM = 0), m = œdème Y (1). Identité numérique et identifiants concordent exactement avec le manifeste DICO : `{data.identity()}`. Données explicatives toutes finies. Seeds d’initialisation : {seeds}. Les indices enregistrés concordent avec les 15 partitions imbriquées recalculées ; les patients de test externe sont exclus de chaque recherche interne.

Vérifications : identifiants uniques, inventaire exact des 540 résultats et checkpoints, clés et checksums SHA-256, empreintes des partitions, prédictions finies dans [0,1], couverture OOF interne sans doublon, historique/epoch identiques au checkpoint, meilleur epoch et loss d’arrêt cohérents, poids et moments Adam finis. Log-loss recalculées indépendamment et classement identique à `experiment09/reporting.py:24-77`. Les logs comprennent {len(logs)} fichiers stdout/stderr, tous vides. Les reçus correspondent aux tâches 0–53 ; leurs identifiants de jobs ne constituent pas une consultation de l’état actuel du cluster. Aucun accès DICO effectué.

**Réserves de reproductibilité** :

{warning_text}

Les versions DICO du manifeste sont : `{json.dumps(plan['identity']['versions'], ensure_ascii=False)}`. La concordance du hash des données ne résout pas la différence de version du prétraitement exécuté. Il faut récupérer le `data.py` exact de DICO pour certifier ce point. L’analyse des prédictions sauvegardées et leur classement restent vérifiables.

## Méthode et architecture

Le but général est d’estimer l’effet de l’œdème sur GBM/GSM par DML, en apprenant g(X) et m(X). A ne produit pas encore une estimation causale finale. Code local : `experiment09/data.py:22-70`, `splits.py:28-67`, `training.py:41-63,113-158`, `circuits.py:9-47`.

Le code local ajuste imputation médiane, StandardScaler, PCA(4, full), puis MinMaxScaler vers [−π,π] sur **le fit interne uniquement**. Arrêt et assessment sont seulement transformés ; aucune transformation ne doit être ajustée sur ces derniers. Le contrôle local des 15 prétraitements donne quatre composantes finies pour toutes les partitions ; ce contrôle ne réexécute aucun entraînement et ne remplace pas l’archive du `data.py` DICO manquant.

Schéma : 183 patients → 5 plis externes stratifiés sur m → dans chaque entraînement externe, 3 plis internes → chaque pool d’apprentissage interne séparé en fit (80 %) et arrêt (20 %) → fit du prétraitement et du QNN sur fit → early stopping sur arrêt → prédiction du pli interne assessment. Pour chaque seed, les 3 assessments internes sont réunis ; LL_g et LL_m sont calculées sur ce pool. Critère = moyenne des deux log-loss, puis moyenne sur 3 seeds. Les deux meilleurs LR **de chaque pli externe** sont proposés pour B. Les égalités suivent l’empreinte de configuration. Le test externe ne sert jamais au classement.

A teste uniquement LR = {rates}. Le reste est fixé : 4 qubits/4 composantes PCA, 3 couches StronglyEntanglingLayers (rotations entraînables et CNOT, portée variant avec la couche), 36 paramètres, encodage RY unique, mesure Z sur le premier qubit et p=(1−Z)/2, Adam full-batch, initialisation gaussienne centrée σ=0,1, entraînement conjoint, maximum 300 epochs, patience 30 et restauration des meilleurs poids d’arrêt. Ces paramètres ne sont **pas** optimisés par A.

Décompte : 6 LR × 5 plis externes × 3 plis internes × 3 seeds × 2 cibles = **540 fits**. Les 54 tâches comportent 10 fits chacune. Ce ne sont ni 540 architectures, ni 540 validations externes indépendantes.

## État des phases

| Phase | Recherche prévue par le code | Résultats reçus | Conclusion |
|---|---|---|---|
| A | 6 LR ; profondeur 3 et σ=0,1 fixes | 540/540 fits vérifiés | Calculs terminés ; finalisation non reçue |
| B | 2 LR retenus par pli × profondeurs 1,2,3,4 ; 3 seeds | Aucun | Non analysable ; 720 fits planifiés si grille standard |
| C | 2 couples LR/profondeur par pli × σ=0,01,0,05,0,1 ; 5 seeds | Aucun | Non analysable ; 900 fits planifiés si grille standard |
| D1 | Gagnant C : encodage unique vs re-uploading ; 5 seeds | Aucun | Aucune conclusion sur son effet ; 300 fits prévus si profondeur >1 partout |
| D2 | Gagnant C : conjoint vs progressif ; 5 seeds | Aucun | Aucune conclusion sur son effet ; même plafond 300 fits |
| Évaluation | QNN optimisé, référence PCA-QNN, QNN 12 qubits, MLP | Aucun | Aucune comparaison externe disponible |
| Bootstrap | 1 000 tirages conditionnels à une configuration figée | Aucun | Aucun θ ni intervalle final disponible |

Ces nombres ultérieurs sont des **plans**, pas des exécutions prouvées. Réutilisations de caches et profondeur 1 peuvent réduire les nouveaux fits, notamment D1/D2 (`phases.py:17-33`).

## Résultats de A

### Gagnants internes par pli externe (indices 0–4)

{winner_text}

Deux LR proposés pour B (sélection reconstruite, non approuvée) :

{table(top_two, ['outer', 'LR_1', 'LR_2'])}

AUC des gagnants (moyenne des trois seeds, prédictions internes regroupées) :

{table(auc_rows, ['outer', 'lr', 'AUC_g', 'AUC_m'])}

La discrimination de m reste proche du hasard (AUC autour de 0,5) chez ces gagnants. Une log-loss relativement faible pour une cible déséquilibrée ne garantit pas une bonne discrimination ; sans comparateur constant évalué sur les mêmes partitions, on ne chiffre pas de gain sur cette référence. Cela motive une inspection des probabilités/calibration et des performances externes, sans conclure à un échec causal du DML.

### Résumé descriptif des six LR sur les cinq plis

{table(aggregate, ['lr', 'LL_g', 'LL_m', 'combined', 'sd_between_outer', 'seconds_mean'])}

La dispersion entre plis n’est pas un intervalle de confiance : les ensembles d’apprentissage externes se chevauchent. La moyenne sur les cinq plis sert à décrire la sensibilité au LR, pas à choisir une configuration globale de déploiement. Les SD des seeds sont calculés avec ddof=1 sur trois observations seulement.

Dans ce budget précis (300 epochs, patience 30), LR=0,001 donne la plus forte loss moyenne ({aggregate[0]['combined']:.6f}), et 0,05 la plus faible ({aggregate[-1]['combined']:.6f}). L’écart descriptif est {aggregate[0]['combined']-aggregate[-1]['combined']:.6f}. Cela mesure la combinaison LR/budget/arrêt existante, pas la performance asymptotique à convergence de chaque LR. Les gagnants diffèrent selon le pli ; il serait injustifié de figer systématiquement 0,05 pour tous les futurs modèles sur cette seule moyenne.

### Classement complet recalculé

{rank_text}

Les rangs 1 et 2 sont candidats pour B ; les rangs 3 à 6 ne seraient pas propagés selon la règle existante. Cela ne démontre pas leur infériorité statistique. Les AUC g/m de chaque fit, de chaque pool seed et de chaque configuration/pli sont dans le CSV ; l’AUC ne sert pas à sélectionner les configurations. La métrique combinée est celle du protocole, aucune estimation de θ n’a été substituée au critère.

## Coût et diagnostic d’apprentissage

Temps cumulé enregistré : {sum(r['seconds'] for r in fits)/3600:.3f} heures-fit ; médiane {np.median([r['seconds'] for r in fits]):.2f} s/fit. Ce total n’est ni le temps mur du cluster ni le temps de file d’attente. Arrêts : {dict(Counter(r['convergence'] for r in fits))}. Epochs terminés : médiane {np.median([r['epochs'] for r in fits]):.1f}, plage {min(r['epochs'] for r in fits)}–{max(r['epochs'] for r in fits)}.

Au meilleur epoch d’arrêt, écart médian loss arrêt − entraînement : {np.median([r['approximate_stop_train_gap'] for r in fits]):.6f}. Il s’agit d’un indicateur **approximatif** : la loss train est mesurée avant la mise à jour et celle d’arrêt après. Ce n’est pas une comparaison exacte aux mêmes poids restaurés. L’arrêt est aussi sélectionné par early stopping ; on ne peut donc pas établir la généralisation finale ou une différence significative à partir de cet écart. Les courbes et pertes sauvegardées permettent un diagnostic, sans démontrer à elles seules un surapprentissage. Absence de métriques externes : performance finale inconnue.

## Comparaisons et limites

QNN optimisé vs QNN original : non disponible. QNN vs MLP : non disponible. D1 vs contrôle : non disponible. D2 vs contrôle : non disponible. Les résultats de l’expérience 07 ne sont pas substitués à ces comparateurs, car leurs partitions/protocoles ne sont pas les mêmes. Aucun effet bénéfique ou nocif du re-uploading n’est établi ici.

Échantillon limité (183), déséquilibre de l’œdème (Y={int(data.d.sum())}, N={int((1-data.d).sum())}), sélection adaptative, trois seeds en A et dépendance entre plis limitent la précision. Une bonne validation prédictive ne prouve pas un effet causal ; l’identification DML exige notamment les hypothèses de confusion observée suffisante, positivité et adéquation de l’estimand. Aucun résultat de bootstrap ou test de significativité n’est inventé.

## Fichiers à récupérer

{missing_text}

Pour chaque phase absente : récupérer `plan.json`, `review.json`, `approval.json` si créée, les tables exportées, `tasks/*.json`, les répertoires de checkpoints référencés par les UID du plan (avec `result.json` et `checkpoint.json`), et les logs correspondants. Sans les plans ultérieurs, leurs UID et noms de logs exacts ne sont pas déterminables. Récupérer aussi `experiment09/data.py` correspondant au hash `{plan['identity']['code']['data.py']}` et idéalement l’archive complète des sources DICO. Pour bootstrap, les sorties sont définies par le manifeste de cette phase ; ne pas inventer une série `iteration_*.json` provenant d’une autre expérience.

## Priorités provisoires pour l’expérience 10

1. Finaliser/documenter A, récupérer les phases suivantes et analyser B/C/D1/D2 ainsi que l’évaluation avant de définir une nouvelle grille. Ne pas répéter les six LR, profondeurs et σ déjà couverts par 09 sans justification.
2. Méthodologie de Moussa et al. : comparer l’importance des hyperparamètres avec un plan contrôlé et un surrogate validé, plutôt que conclure à partir d’une recherche adaptative partielle. Ici seule la sensibilité au LR est mesurable ; aucune importance relative LR/profondeur/initialisation ne peut être calculée sur ces seules données. [Article](https://link.springer.com/article/10.1007/s10994-023-06389-8).
3. Méthodologie de Herbst et al. : envisager des distributions d’initialisation avec contrôles de moyenne et variance et des comparaisons d’optimiseurs justifiées. Les gains éventuels d’une initialisation bêta, de COBYLA ou SPSA restent des hypothèses, pas des conclusions de 09 ; ce papier n’établit pas leur supériorité sur Adam pour cette cohorte. [Article](https://arxiv.org/abs/2403.18579).
4. Garder 4 qubits, PCA ajustée uniquement au fit, g/m inchangés, partitions communes et validation imbriquée ; objectif principal log-loss combinée. Privilégier une petite recherche contrôlée d’initialisation/optimiseur et éventuellement d’intrication simple, conditionnée aux résultats manquants. **Exclure le data re-uploading de la recherche 10** ; tout encodage alternatif doit rester à un seul étage. Le progressif ne mérite une extension que si D2 l’appuie.

## Reproduction de cette analyse

Script ajouté : `analyze_downloaded_results.py` (lecture seule sur `{root}`). Depuis le dossier de l’expérience, avec les dépendances de `requirements.txt` installées : `python analyze_downloaded_results.py --download C:\\exp09`. Il recalcule métriques, classements et figures ; aucun entraînement ni commande SLURM. Le JSON d’audit et les SHA-256 permettent de vérifier les fichiers analysés. Les indices CSV sont zéro-based. Le CSV contient 540 lignes fit, 90 lignes pooled_seed, 30 lignes outer_config et 7 lignes phase_status ; les champs non applicables sont vides, pas des zéros inventés.

Sources locales : [data.py](<{(HOME / 'experiment09' / 'data.py').as_posix()}:58>), [training.py](<{(HOME / 'experiment09' / 'training.py').as_posix()}:41>), [reporting.py](<{(HOME / 'experiment09' / 'reporting.py').as_posix()}:24>), [phases.py](<{(HOME / 'experiment09' / 'phases.py').as_posix()}:17>).
'''
    (HOME / 'EXPERIMENT_09_FINAL_REPORT.md').write_text(report, encoding='utf-8')
    presentation = f'''# Expérience 09 — synthèse pour présentation

**Conclusion : phase A calculée, expérience complète non démontrée.**

- Objectif : améliorer les modèles g et m du DML en conservant les 4 composantes PCA/4 qubits déjà retenus.
- Tests reçus : six learning rates Adam {rates}, trois seeds, cinq plis externes et trois plis internes, deux cibles ; 540 fits, 54 tâches. Profondeur 3, initialisation gaussienne σ=0,1, encodage RY unique et entraînement conjoint restent fixes.
- Sélection : log-loss interne OOF, moyenne de g et m puis des trois seeds ; les deux meilleurs LR par pli alimenteraient B. Les données de test externe ne sont pas utilisées.

{winner_text}

Ces gagnants sont reconstruits à partir des prédictions : les artefacts de finalisation/approbation de A ne sont pas reçus. Aucune configuration finale n’est figée ; ces résultats ne constituent pas une évaluation externe. Les écarts entre LR sont descriptifs, sans test de significativité.

**Ce qui manque :** B (profondeur), C (initialisation), D1 (re-uploading), D2 (progressif), évaluation QNN/références/MLP et bootstrap. On ne sait donc pas encore si D1 ou D2 aide, si le QNN bat le MLP, ni quel est l’effet DML final. L’absence concerne le téléchargement, pas nécessairement le cluster.

**Fiabilité :** résultats et checkpoints vérifiés, données identiques au hash DICO. Réserve : `data.py` local diffère de l’empreinte exécutée ; récupérer sa version DICO pour certifier le prétraitement. Les logs vides ne donnent pas l’état système SLURM. Les écarts train/arrêt disponibles sont approximatifs et ne démontrent pas seuls un surapprentissage.

**Suite :** récupérer/finaliser 09 avant de figer 10. Ensuite envisager une étude contrôlée d’importance des hyperparamètres (Moussa), d’initialisation à moments comparables et d’optimiseurs (Herbst), selon les résultats manquants. Ne pas répéter les grilles 09 sans raison ; garder un encodage unique et exclure le re-uploading de 10. Aucun code 10 modifié, aucun entraînement lancé.
'''
    (HOME / 'EXPERIMENT_09_PRESENTATION_SUMMARY.md').write_text(presentation, encoding='utf-8')
    check(snapshot(root) == before, 'downloaded_files_unchanged')
    check(snapshot(HOME / 'experiment09') == source_before, 'original_source_unchanged')
    audit = dict(download=str(root), workbook=str(WORKBOOK), dataset_identity=data.identity(), checks=dict(checks),
                 warnings=warnings, missing=missing, source_hash_differences=code_diff,
                 source_sha256=source_before, downloaded_sha256=before, winners=winners, aggregate=aggregate)
    (plotdir / 'analysis_audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(dict(verified_fits=len(fits), csv_rows=len(all_rows), winners=winners, aggregate=aggregate, warnings=warnings, checks=dict(checks)), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
