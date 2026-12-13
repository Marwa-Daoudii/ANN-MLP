# Classification multiclasse du jeu de données Iris
## Étude comparative des réseaux de neurones ANN et MLP

**Réalisé par :** Marwa Daoudi  
**Encadrant :** Prof. Mostafa EZZIYYANI  
**Année universitaire :** 2026–2027

---

## 1. Présentation du projet

Ce projet étudie la classification des trois espèces d'Iris (Setosa, Versicolor et Virginica) à partir de quatre mesures morphologiques. L'objectif est de comparer un ANN sans couche cachée et plusieurs architectures MLP, puis d'analyser l'influence des fonctions d'activation, des initialisations, des hyperparamètres et de la régularisation sur l'apprentissage et la généralisation.

Les réseaux, la propagation avant, la rétropropagation, les optimiseurs et les métriques sont implémentés avec NumPy, sans utiliser de classificateur fourni par une bibliothèque de Machine Learning.

## 2. Ordre de lecture recommandé

Pour consulter le devoir sans exécuter le code :

| Ordre | Fichier | Contenu à consulter |
|:--:|---|---|
| 1 | `consigne/Devoir_ANN_MLP_illustre_equations_graphiques.pdf` | Énoncé et exigences du devoir. |
| 2 | `Rapport_Iris_Marwa_Daoudi.pdf` | Rapport final : théorie, préparation des données, expériences, interprétations, conclusion et annexes. |
| 3 | `ANN_MLP_Iris.ipynb` | Implémentation complète, avec les cellules, tableaux et graphiques déjà enregistrés. 


Le rapport PDF constitue le document principal à lire. Le notebook permet ensuite de vérifier la démarche, les formules et les résultats expérimentaux. Il n'est pas nécessaire de réexécuter le notebook pour consulter les sorties enregistrées.

## 3. Organisation du rapport

- **Chapitre 1 — Fondements théoriques :** ANN, MLP, activations, apprentissage, optimisation, régularisation et métriques.
- **Chapitre 2 — Description et préparation du jeu de données :** source Iris, dictionnaire des variables, qualité des données, encodage, découpage stratifié et standardisation.
- **Chapitre 3 — Implémentation et résultats expérimentaux :** ANN de référence, MLP, comparaison des activations et des hyperparamètres, profondeur, non-linéarité, ajustement et évaluation finale.
- **Conclusion et annexes :** bilan, limites, perspectives, extraits du code, compléments expérimentaux et réponses aux questions du devoir.

## 4. Comment lire le notebook

Les cellules doivent être lues et exécutées de haut en bas. Les dernières cellules réutilisent les fonctions et les variables définies dans les premières.

| Étape | Fonctions ou éléments à repérer | Objectif |
|---|---|---|
| Préparation | `read_csv`, `get_dummies`, `datasetTr`, `datasetVal`, `datasetTe` | Charger, analyser, encoder, répartir et standardiser les données. |
| A — ANN | `softmax`, `Output`, `OutputBinary`, `ComputeCost`, `Train` | Construire le modèle de référence 4 → 3. |
| B — Activations | `Forward`, `Loss`, `TrainMLP`, `Metrics`, `modeles` | Comparer Sigmoid, Tanh, ReLU, Leaky ReLU et ELU avec un MLP 4 → 8 → 3. |
| C — Hyperparamètres | `Initialisation`, `TrainGeneral`, `TableauResultats`, `CourbesComparaison` | Étudier les initialisations, le pas d'apprentissage, les époques, les lots, SGD/Adam/RMSprop, les neurones, les graines et la régularisation. |
| D — Profondeur | `InitialisationProfonde`, `ForwardDeep`, `TrainDeep` | Comparer les réseaux sans couche cachée et avec une, deux ou trois couches cachées ; étudier la non-linéarité. |
| E — Ajustement | `modele_underfit`, `modele_overfit`, `situations` | Identifier le sous-apprentissage, le bon ajustement et le surapprentissage. |
| F — Évaluation | `ConfusionMatrix`, `AllMetrics`, `ComputeROC`, `ComputePR` | Évaluer sur Test : matrice de confusion, Accuracy, Precision, Recall, F1, spécificité, ROC/AUC, PR et analyse des erreurs. |

Les dernières cellules contiennent également les vérifications de qualité et les tableaux récapitulatifs. Les lettres D, E et F sont des repères de lecture correspondant aux parties du devoir.

### Comment interpréter les sorties

- **Train :** utilisé pour apprendre les poids et les biais.
- **Validation :** utilisé pour comparer les configurations et sélectionner le modèle selon la plus faible Validation Loss.
- **Test :** utilisé pour l'évaluation finale, après sélection des configurations. Les comparaisons sur Test restent descriptives et ne servent pas à sélectionner le modèle.

Les courbes Train/Validation permettent de détecter les problèmes de généralisation. Avec Early Stopping, les métriques finales correspondent aux meilleurs paramètres restaurés, et pas nécessairement à ceux de la dernière époque exécutée.

## 5. Données et protocole expérimental

Source : [Iris, UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/53/iris) — [DOI : 10.24432/C56C76](https://doi.org/10.24432/C56C76).

| Ensemble | Observations | Par classe | Proportion |
|---|---:|---:|---:|
| Train | 105 | 35 | 70 % |
| Validation | 21 | 7 | 14 % |
| Test | 24 | 8 | 16 % |
| Total | 150 | 50 | 100 % |

Le découpage est stratifié, avec une graine fixée à 42. Les moyennes et écarts-types utilisés pour la standardisation sont calculés exclusivement sur Train, puis appliqués à Validation et Test afin d'éviter la fuite de données.

Le fichier `data/iris.data` fourni est une reconstruction documentée de la version historique UCI, le fichier local initial n'ayant pas été fourni. Consulter `data/SOURCE.txt` pour la provenance et la licence. Les résultats de référence sont reproductibles avec cette copie de travail.

## 6. Installation et exécution

### Prérequis

- Python 3.13 recommandé (le notebook indique Python 3.13.9).
- Un terminal (PowerShell, Terminal ou équivalent).
- Une connexion Internet lors de l'installation initiale des dépendances.

Décompresser l'archive, puis ouvrir un terminal **dans le dossier contenant `ANN_MLP_Iris.ipynb` et `requirements.txt`**.

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

### Linux / macOS

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m jupyterlab
```

Dans JupyterLab, ouvrir `ANN_MLP_Iris.ipynb`, choisir le noyau Python de l'environnement créé, puis utiliser **Kernel > Restart Kernel and Run All Cells** (ou l'action équivalente). Les sorties et les graphiques seront recalculés ; les CSV exportés seront écrits dans `resultats/`.

Conserver les dossiers `data/` et `resultats/` à côté du notebook. Ne pas changer le chemin relatif `data/iris.data`. Si un module est introuvable, vérifier que le noyau Jupyter correspond bien à l'environnement où les dépendances ont été installées.


Les durées d'exécution peuvent varier selon la machine et l'environnement logiciel.

## 7. Résultats de référence

L'architecture retenue sur Validation est le MLP **4 → 8 → 8 → 8 → 3**, comportant 211 paramètres entraînables.

| Indicateur | Résultat |
|---|---:|
| Validation Loss | 0,0282 |
| Accuracy Validation | 100 % (21/21) |
| Accuracy Test | 95,83 % (23/24) |
| F1-score macro Test | 95,82 % |
| AUC ROC macro Test | 99,48 % |
| Cross-Entropy Test | 0,2661 |

Le modèle commet une erreur sur Test : une fleur Versicolor est prédite Virginica. Les résultats doivent être interprétés en tenant compte de la petite taille de l'ensemble de test. Un modèle plus profond n'est pas nécessairement meilleur sur de nouvelles données.

**Lecture conseillée : rapport PDF → notebook .**
