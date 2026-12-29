# Experiment 09 — reprise automatisée après Phase A

Cette révision utilise les résultats de Phase A déjà terminée, puis enchaîne **B → C → D2 → évaluation → bootstrap**. D1 est retirée du nouveau flux. Les circuits actifs ont quatre qubits, quatre composantes PCA et un seul encodage RY au début du circuit. L'ancien code et les données de Phase A restent à leur emplacement d'origine. Son audit et son approbation sont écrits dans `results/exp09/single_encoding_historical_v2/phase_a/`; les nouveaux manifests et rapports sont dans les autres dossiers de cette révision. Le cache de checkpoints existant est adressé par l'empreinte complète du fit : un fit strictement identique peut être réutilisé, tandis qu'une configuration différente a un identifiant distinct.

Le bootstrap réentraîne uniquement le QNN optimisé final (deux modèles de nuisance × cinq plis par tirage). Il réutilise les estimations déjà enregistrées de 04, du **dossier complet** 05 et de 07. Les comparaisons appariées ne sont publiées que lorsque l'identité des tirages et des plis est vérifiée; les fichiers historiques dépourvus de provenance suffisante restent des comparaisons descriptives, sans intervalle apparié. Aucune métrique historique absente n'est recréée.

## Préparer le ZIP depuis le projet local

Avant le transfert vers DICO, le bundle de référence est construit depuis les fichiers téléchargés existants. Cette commande ne lance aucun entraînement :

```bash
python -B -m automation09.historical
```

Elle vérifie les 1 000 tirages de chaque source, les identifiants patients, les empreintes de tirage/plis, les seeds et les versions de split, puis crée `historical_bootstrap/references.json`. Le ZIP de déploiement contient ce bundle, les nouveaux modules d'automatisation, `configs/remaining_workflow.json`, les deux wrappers SLURM révisés et ce guide. Il s'extrait par-dessus le projet existant; ne remplacez pas `experiment09/`, la Phase A, les anciens résultats ou l'environnement DICO.

## Vérification locale en lecture seule

Dans le dossier Experiment 09 :

```bash
python -B -m automation09.orchestrator start exp09 --dry-run
python -B automation_tests/run_local_checks.py
```

Le dry-run vérifie le manifeste et les artefacts A, la cohérence du bundle historique, les données, la configuration et tout manifeste révisé déjà présent. Il n'appelle pas SLURM, ne crée pas d'approbation et ne démarre aucun entraînement. Un plan aval ne peut être vérifié qu'après validation des résultats de ses prédécesseurs. Le dossier local de cette copie ne contient pas les fichiers téléchargés de Phase A; le dry-run réel d'A nécessite de les rapatrier ou de lancer la commande sur DICO.

Pour une copie téléchargée hors DICO, utilisez `--artifacts C:\\exp09-export --workbook C:\\path\\GBM_GBS.xlsx`; l'export doit contenir `results/exp09/` et `checkpoints/exp09/`. Un manifeste qui échoue au contrôle d'identité doit être vérifié ou restauré, jamais contourné.

## Déployer et lancer manuellement une seule fois

Le déploiement ne soumet aucun job. Après avoir extrait le ZIP et vérifié le répertoire sur DICO, depuis la racine existante du projet :

```bash
cd /home/caabir/projet_qdml_bootstrap/09_Improved_QNN_Architecture_Optimization
source "${EXP09_VENV:-$HOME/venv_qdml}/bin/activate"
python -B -m automation09.orchestrator start exp09 --dry-run
bash slurm/run_remaining_experiment.sh exp09
```

La dernière commande est le seul lancement manuel nécessaire. Elle soumet un contrôleur. Celui-ci vérifie Phase A et son approbation, puis planifie, exécute, valide et approuve automatiquement chaque phase avant de passer à la suivante. Il ne soumet jamais Phase A. Toute erreur de validation met le flux en état bloqué; aucune phase suivante ne part.

Le contrôleur limite chaque array à huit tâches simultanées au maximum (`EXP09_ARRAY_CAP=1..8`). Les tâches QNN gardent `#SBATCH --time=04:00:00`, checkpointent, puis ré-enfilent la même tâche lorsque le temps approche. Les contrôleurs se relaient avant quatre heures. L'exécution utilise l'environnement existant sans mise à niveau de dépendances.

## Suivi et reprise

```bash
bash slurm/monitor_remaining_experiment.sh exp09
bash slurm/monitor_remaining_experiment.sh exp09 failures
```

Les plans et validations se trouvent dans `results/exp09/single_encoding_historical_v2/<phase>/`; les checkpoints partagés restent dans `checkpoints/exp09/`. Une relance de `run_remaining_experiment.sh exp09` reprend l'état sauvegardé et les fits terminés. Après un échec scientifique ou une erreur SLURM ambiguë, inspectez d'abord le journal et les demandes en attente; le contrôleur bloque plutôt que de soumettre aveuglément une tâche dupliquée.

Pour suspendre ou annuler une tâche, utilisez le marqueur de contrôle du worker et les commandes SLURM usuelles seulement après avoir identifié l'array concerné. Une phase terminée est approuvée automatiquement; le contrôleur ne lance aucune phase au-delà de bootstrap. Consultez `EXPERIMENT_09_AUTOMATED_FINAL_REPORT.md` et `EXPERIMENT_09_HISTORICAL_COMPARISON.md` à la fin.

## Portée des comparaisons historiques

Les anciennes lignes 04 (MLP et QNN original) ne contiennent pas les manifestes individuels nécessaires à un appariement fiable. Les résultats 05 ont un hash par tirage, mais pas de hash de plis complet pour chacune des 1 000 lignes. 07 contient des hashes par tirage et par plis, vérifiés contre les nouveaux tirages. En conséquence, les écarts avec 04/05 sont descriptifs; le calcul d'un intervalle bootstrap apparié est limité à 07. Les références conservent θ et son erreur standard lorsqu'ils sont présents; AUC, prédictions et pertes historiques manquantes restent manquantes.

L'identité 07 stocke aussi un hash basé sur les octets `DataFrame.to_csv`, sans noter la version pandas. La reconstruction locale sous pandas 3.1.1 ne reproduit pas ces octets; l'identité stable des tableaux, le SHA-256 du classeur et les 1 000 hashes de tirages/plis concordent. Ce détail est conservé comme limite de provenance, pas traité comme une identité de données divergente.
