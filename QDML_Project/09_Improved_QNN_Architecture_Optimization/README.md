# Experiment 09 — QNN quatre qubits pour GBM/GSM

Le projet estime l'effet de l'œdème sur la probabilité GSM (versus GBM) par DML avec modèles de nuisance QNN. La cohorte comprend 183 patients et 12 variables radiomiques. Le protocole garde cinq plis externes et trois plis internes, avec prétraitement ajusté exclusivement sur les données d'entraînement.

## État et flux révisé

La Phase A (540 entraînements, 54 tâches) est déjà terminée sur DICO. **Ne la relancez pas.** La révision `single_encoding_historical_v2` continue automatiquement par B → C → D2 → évaluation externe → bootstrap → rapport final. D1 et le data re-uploading sont exclus de ce flux. Chaque QNN actif utilise 4 composantes PCA, 4 qubits et un unique encodage RY au début du circuit; les transformations gardent la logique du code source et sont ajustées au sein du pli d'entraînement.

Le bootstrap entraîne seulement le QNN final sélectionné. Les estimations historiques de MLP (04), QNN original (04), QNN optimisé 12 qubits (05) et PCA-QNN (07) sont chargées sans entraînement. Seul 07 permet ici un appariement complet par tirage et plis; les autres comparaisons sont descriptives quand leur provenance ne permet pas de certifier l'appariement.

Consultez [METHODOLOGY.md](METHODOLOGY.md) pour les choix statistiques et [AUTOMATION.md](AUTOMATION.md) pour construire le bundle, vérifier en local, déployer et lancer le workflow automatisé sur DICO.

## Environnement local

Utilisez l'environnement existant, correspondant au manifeste de Phase A. Ne mettez pas à niveau les dépendances d'une expérience déjà commencée. Les vérifications locales ne soumettent aucun job et n'entraînent aucun modèle :

```bash
python -B -m automation09.historical
python -B -m automation09.orchestrator start exp09 --dry-run
python -B automation_tests/run_local_checks.py
```

La première commande lit les résultats historiques téléchargés et produit le bundle de références embarqué dans le ZIP de déploiement. Elle ne lance pas le bootstrap.

## Intégrité

Ne modifiez pas `experiment09/`, les résultats ou checkpoints originaux de Phase A. Les plans et rapports du flux révisé sont versionnés sous `results/exp09/single_encoding_historical_v2/`. La commande DICO à exécuter manuellement se trouve dans `AUTOMATION.md`; aucun job ne part depuis une commande de vérification locale.
