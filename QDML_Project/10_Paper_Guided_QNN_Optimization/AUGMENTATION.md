# Augmentation appariée après l’expérience 10

Le suivi gèle, par pli externe, les réglages Adam et les budgets du MLP-PCA, du QNN-PCA avec encodage RY, et du QNN-PCA avec encodage IQP, gagnant de la recherche élargie en expérience 10. Le premier essai ajoute une ligne synthétique par ligne réelle d’entraînement. La PCA et le générateur sont ajustés uniquement sur les patients réels du pli d’entraînement. Pour chaque pli et graine, les trois modèles et les deux cibles partagent exactement les mêmes lignes synthétiques. Les patients externes réels servent au calcul des log losses, de theta et du bootstrap apparié conditionnel.

## Déploiement DICO

Après transfert de l’archive exp10_augmentation_iqp.tar.gz dans ~/qdml_exp10_adam/, exécuter depuis le dossier de production de l’expérience 10. Cette procédure place le suivi dans un dossier séparé et laisse les résultats de l’expérience 10 disponibles.

```bash
old="$PWD"
follow="$PWD/../10_Augmentation_IQP_Followup"
stage=$(mktemp -d)
tar -xzf ../../exp10_augmentation_iqp.tar.gz -C "$stage"
mkdir -p "$follow/configs/runs/exp10_adam_capstone" "$follow/results/exp10_adam_capstone/evaluate" "$follow/generator08"
cp -a "$stage/10_Paper_Guided_QNN_Optimization/src" "$stage/10_Paper_Guided_QNN_Optimization/slurm" "$follow/"
cp -a "$stage/08_QNN_Optimized_Data_Augmentation/." "$follow/generator08/"
cp "$old/configs/runs/exp10_adam_capstone"/evaluate*.json "$follow/configs/runs/exp10_adam_capstone/"
cp "$old/results/exp10_adam_capstone/evaluate/summary.json" "$follow/results/exp10_adam_capstone/evaluate/"
cd "$follow"
source ~/venv_qdml/bin/activate
export EXP10_VENV="$HOME/venv_qdml"
run=exp10_adam_iqp_aug100
python -m src.augmentation --parent exp10_adam_capstone --run "$run" --ratio 100 &&
python -m src.experiment_planner approve-plan --workbook ../data/GBM_GBS.xlsx --run "$run" --phase evaluate &&
bash slurm/submit_phase.sh evaluate "$run" > submit_augmentation.sh &&
bash -e submit_augmentation.sh
```

Une fois les 180 tâches terminées, lancer `python -m src.worker finalize evaluate "$run"`. Les résultats sont sous `results/exp10_adam_iqp_aug100/evaluate/`. Chaque allocation SLURM conserve la limite de quatre heures et le mécanisme de reprise de l’expérience 10. Le rapport compare les conditions avec et sans augmentation pour chacun des trois modèles, puis compare les QNN et le MLP dans les deux conditions et les deux encodages quantiques après augmentation. Il inclut les diagnostics du générateur et les intervalles bootstrap à prédictions hors pli fixes.
