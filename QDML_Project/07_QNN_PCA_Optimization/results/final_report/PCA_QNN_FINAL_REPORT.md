# Expérience 07 — QNN, ACP et Double Machine Learning

## Objectif et données

L’objectif est d’estimer, par Double Machine Learning (DML), l’effet de la présence
d’un œdème sur l’issue diagnostique GSM versus GBM, en ajustant pour les variables
radiomiques. Le manifeste indique **183 patients** ; le protocole utilise
**12 variables radiomiques**. Le code code le diagnostic en 1 si le nom se termine
par `GSM` (0 sinon), et l’œdème en 1 si `Edema == 'Y'` (0 sinon).

## Méthode

- **Prétraitement et ACP.** Dans le calcul original, pour chaque pli, `common.py`
  ajuste sur l’entraînement une imputation médiane, une standardisation, une ACP
  à SVD complète, puis une mise à l’échelle sur [−π, π] avec écrêtage. Le pli
  tenu à l’écart utilise ces transformations déjà ajustées. Le générateur de ce
  rapport ne charge aucune donnée patient et n’applique aucun prétraitement.
- **QNN.** Un qubit par composante, rotations Y pour encoder les entrées,
  `StronglyEntanglingLayers`, mesure Pauli Z du qubit 0 et conversion en
  probabilité par (1 − ⟨Z₀⟩)/2. Le simulateur PennyLane `lightning.qubit`
  utilise la différentiation adjointe. Les poids sont initialisés par des tirages
  gaussiens centrés (écart-type 0,1) avec la graine de l’évaluation ; Adam minimise
  l’entropie croisée binaire par lot complet, avec écrêtage des probabilités
  à [10⁻⁶, 1 − 10⁻⁶] dans la fonction de coût. Configuration retenue :
  **4 qubits, 3 couches,
  36 paramètres par réseau,
  120 époques et taux d’apprentissage 0,05**.
- **Validation croisée DML.** Le diagnostic g(X) et la propension à l’œdème m(X)
  sont estimés par deux réseaux distincts, sur 5 plis stratifiés
  sur l’œdème. Les prédictions hors pli donnent les résidus du diagnostic et
  de l’œdème ; le score DML est la pente de leur régression sans intercept.
  La propension est bornée à [0,01 ; 0,99] avant calcul du résidu. L’erreur
  standard enregistrée provient du score résiduel dans chaque tirage.
- **Bootstrap patient.** Chaque tirage de taille 183 rééchantillonne avec
  remise les indices patients, avec la graine égale à l’identifiant. Les variables,
  le diagnostic et l’œdème d’un patient sont tirés ensemble. Le rééchantillonnage
  utilise une stratification groupée des plis : toutes les copies d’un patient
  restent dans le même pli. Un tirage requiert au moins cinq patients distincts
  dans chaque classe d’œdème. Les hyperparamètres restent fixes. L’appariement
  des tirages et des plis avec d’autres expériences n’est pas établi ici ; aucun
  contraste apparié historique n’est rapporté.

## Sélection de la configuration

Sur les données d’origine, la sélection a comparé les dimensions ci-dessous, avec
une profondeur fixe et la graine enregistrée **42**. À chaque graine, la perte
est la moyenne des log-loss du diagnostic et de l’œdème. Le score ajoute à la
perte moyenne son écart-type entre graines ; pour une seule graine, le terme vaut
zéro par convention et ne renseigne pas sur la stabilité. Le rang départage
ensuite par temps moyen, nombre de composantes et profondeur.

| Rang | Composantes | Couches | Graines | Log-loss g | Log-loss m | Perte moyenne | Écart-type | Score |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4 | 3 | 1 | 0,5438 | 0,4004 | 0,4721 | 0,0000 | 0,4721 |
| 2 | 8 | 3 | 1 | 0,6575 | 0,5222 | 0,5899 | 0,0000 | 0,5899 |
| 3 | 6 | 3 | 1 | 0,6627 | 0,5465 | 0,6046 | 0,0000 | 0,6046 |
| 4 | 12 | 3 | 1 | 0,6756 | 0,5795 | 0,6276 | 0,0000 | 0,6276 |

![Pertes par configuration](PCA_QNN_SELECTION_COMPARISON.png)

## Résultats bootstrap

| Mesure | Valeur |
| :--- | ---: |
| Itérations attendues / fichiers lus | 1000 / 1000 |
| Valides / invalides selon l’audit | 1000 / 0 |
| Fichiers manquants / lignes avec anomalie / identifiants dupliqués | 0 / 0 / 0 |
| θ moyen / médian | 0,1524 / 0,1532 |
| Écart-type empirique de θ (n − 1) | 0,0839 |
| Erreur standard moyenne / médiane | 0,0762 / 0,0754 |
| IC percentile 95 % de θ | [-0,0126 ; 0,3164] |
| Log-loss diagnostic g : moyenne / médiane | 0,5480 / 0,5458 |
| Log-loss œdème m : moyenne / médiane | 0,4664 / 0,4642 |
| Variance expliquée moyenne par l’ACP | 76,44 % |
| θ positif / négatif / nul | 961 / 39 / 0 |

L’intervalle repose sur les quantiles à 2,5 % et 97,5 % avec interpolation
linéaire. La variance expliquée provient de la somme des ratios des composantes
retenues, moyennée dans les plis puis entre les tirages valides. La moyenne des
erreurs standards enregistrées est une statistique distincte de l’écart-type
des θ bootstrap.

![Distribution de θ](PCA_QNN_THETA_DISTRIBUTION.png)

## Interprétation et limites

L’intervalle contient zéro : à ce niveau, l’analyse ne permet pas d’écarter une valeur nulle. La majorité éventuelle de valeurs positives ne constitue pas une preuve d’effet causal.

L’effectif est faible et le déséquilibre de l’œdème peut limiter la précision
et le recouvrement des propensions. La sélection et le bootstrap partent de la
même cohorte ; l’intervalle est calculé avec la configuration fixée et ne
quantifie pas l’incertitude de sélection. Une interprétation causale suppose
notamment une temporalité et une définition de l’exposition compatibles avec
l’effet visé, l’absence de confusion non mesurée après ajustement, le
recouvrement des propensions et un modèle partiellement linéaire adapté.
Les résultats ne vérifient pas ces hypothèses et ne démontrent ni une
supériorité sur un QNN sans ACP ni un avantage quantique.

## Traçabilité

Sources locales : `common.py`, `select_qnn_pca.py`, `bootstrap_qnn_pca.py`,
`compare_qnn_pca.py` et les sorties enregistrées dans `results/selection/` et
`results/bootstrap/`. Le manifeste indique scikit-learn 1.9.1
et PennyLane 0.45.1. Le résumé JSON contient le classement,
les contrôles des valeurs de référence et les SHA-256 des fichiers lus.
Aucun réseau n’a été réentraîné ; aucun ajustement bootstrap n’a été relancé.

- 651 fichiers .lock ignorés ; 650 sont associés à un JSON d’itération.
- original.json est absent ; cette estimation distincte n’est pas requise pour le résumé bootstrap.
- Empreinte des données concordante dans les métadonnées ; non recalculée sur le classeur brut, hors du périmètre. Les empreintes des plis bootstrap sont contrôlées en format uniquement.
