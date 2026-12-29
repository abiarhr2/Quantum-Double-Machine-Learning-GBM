# Experiment 09 — protocole révisé

## Question et architecture

L'objectif est d'estimer l'effet de l'œdème sur la probabilité qu'une tumeur soit classée GSM plutôt que GBM, avec un score DML à deux modèles de nuisance : `g` prédit l'issue GBM/GSM et `m` prédit l'œdème. Le jeu comprend 183 patients et 12 variables radiomiques.

L'architecture conservée est à quatre composantes PCA et quatre qubits. Une seule couche de `RY AngleEmbedding` encode les quatre composantes avant les couches quantiques entraînables, la mesure PauliZ et la prédiction. Aucune donnée patient n'est réencodée entre les couches. Ce choix réduit la complexité pour un petit échantillon; il ne présume pas que le re-uploading cause nécessairement du surapprentissage.

La révision laisse les modules et l'identité d'origine de Phase A intacts. Un adaptateur de protocole restreint le workflow actif aux architectures à encodage unique et aux phases `phase_a`, `phase_b`, `phase_c`, `phase_d2`, `evaluation`, `bootstrap`. D1 n'est ni planifiée ni exécutée.

## Validation et sélection

La validation est imbriquée par patient : cinq plis externes évaluent la procédure et trois plis internes comparent les configurations. Les modèles de nuisance sont ajustés sur les partitions d'entraînement; le log-loss combiné des deux cibles est le critère primaire de sélection. Les plis externes d'évaluation ne servent pas au choix des hyperparamètres. La configuration de bootstrap est figée d'après les gagnants internes, sans consulter leur performance sur les plis externes.

Le prétraitement correspond au code historique de l'expérience : imputation médiane, standardisation, PCA à quatre composantes, puis normalisation angulaire. Chaque transformation est ajustée dans le pli d'entraînement par la routine de cross-fitting et appliquée ensuite à la partition tenue à l'écart. Le code source valide aussi les identifiants et les classes dans les partitions. Ne remplacez pas ces étapes dans cette révision, car cela modifierait la reproductibilité de Phase A.

Le flux reprend les résultats A déjà terminés, puis passe automatiquement par B, C, D2, évaluation et bootstrap. Chaque étape n'est approuvée qu'après contrôle des manifestes, des prédictions, des pertes, des checkpoints et des exports. Les détails des grilles, seeds et règles de choix sont dans `configs/experiment09.json`, `experiment09/phases.py` et les nouvelles validations de `automation09/pipeline.py`.

## Bootstrap et références historiques

Le bootstrap réentraîne seulement le QNN final figé, soit les deux modèles de nuisance sur chacun des cinq plis. Il réalise 1 000 tirages. Les identifiants de patients rééchantillonnés, les plis groupés et les seeds suivent les conventions historiques vérifiées. Les résultats déjà enregistrés de 04 (MLP et QNN original), du répertoire complet 05 (QNN optimisé 12 qubits) et de 07 (PCA-QNN) sont lus sans relancer leur entraînement ni leur bootstrap.

Le bundle historique valide les valeurs finies, unicité et complétude des 1 000 tirages, empreintes de données, patients, folds et configurations. Les comparaisons appariées d'estimations θ ne sont calculées que si les hashes par itération établissent le même tirage et les mêmes plis. Le dossier 07 contient cette provenance par itération. 04 ne conserve pas de manifestes individuels; 05 contient les hashes des tirages, mais pas un hash de plis par itération. Les comparaisons à 04 et 05 sont donc descriptives et aucun intervalle apparié n'est calculé.

Les fichiers historiques de référence ne contiennent pas nécessairement AUC, log-loss ou prédictions; le rapport ne les invente pas. Le SD empirique bootstrap de θ et les erreurs standards analytiques sont rapportés comme quantités distinctes. Le bootstrap conditionne sur l'architecture choisie et ne répète pas sa sélection.

## Limites

La taille de l'échantillon, le déséquilibre de la cible œdème, la variabilité de l'apprentissage et les hypothèses d'identification du DML limitent l'interprétation. Un θ positif n'établit ni significativité statistique ni causalité. Les estimations historiques ne sont pas toutes appariables; leurs différences de moyennes ne doivent pas être interprétées comme des contrastes contrôlés sans les informations de provenance manquantes.

Les jobs de calcul restent limités à quatre heures, checkpointent et reprennent uniquement les fits inachevés de la phase déjà autorisée. Le contrôleur automatique valide et approuve chaque phase avant de commencer la suivante, et bloque le flux en cas d'incohérence. Il ne soumet aucun job tant que la commande de lancement n'est pas exécutée manuellement sur DICO.
