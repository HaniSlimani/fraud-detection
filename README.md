# Détection de fraude bancaire

Projet de machine learning complet pour la détection de transactions frauduleuses, basé sur le dataset [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) de Kaggle.

---

## Contexte

Les fraudes bancaires représentent des milliards d'euros de pertes annuelles. Ce projet implémente un pipeline de bout en bout pour détecter automatiquement les transactions suspectes à partir de features anonymisées (composantes PCA V1–V28).

**Défi principal :** le dataset est extrêmement déséquilibré — environ **0.17% de fraudes** seulement. Une simple accuracy n'est donc pas une métrique fiable ; on privilégie le ROC-AUC et le PR-AUC.

---

## Structure du projet

```
fraud-detection/
├── data/                    # Dataset CSV (non versionné)
├── notebooks/
│   └── exploration.ipynb    # Analyse exploratoire interactive
├── src/
│   ├── data_loader.py       # Chargement et génération des données
│   ├── preprocessing.py     # Normalisation, split, SMOTE
│   ├── models.py            # Entraînement et évaluation des modèles
│   └── visualisation.py     # Génération de toutes les figures
├── outputs/
│   └── figures/             # Figures PNG générées automatiquement
├── tests/
│   ├── test_data_loader.py
│   ├── test_preprocessing.py
│   └── test_models.py
├── main.py                  # Point d'entrée — pipeline complet
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Installation

```bash
# Cloner le repo
git clone <url-du-repo>
cd fraud-detection

# Créer un environnement virtuel
python -m venv venv
source venv/bin/activate  # Windows : venv\Scripts\activate

# Installer les dépendances
pip install -r requirements.txt
```

---

## Lancer le projet

### Pipeline complet (recommandé)

```bash
python main.py
```

Le script :
1. Tente de télécharger le dataset via Kaggle CLI
2. Si indisponible, génère un dataset simulé réaliste (mêmes colonnes, distributions proches)
3. Effectue le prétraitement (normalisation + SMOTE)
4. Entraîne et compare 4 modèles
5. Sauvegarde 8 figures dans `outputs/figures/`

### Notebook d'exploration

```bash
jupyter notebook notebooks/exploration.ipynb
```

### Tests unitaires

```bash
pytest tests/ -v
```

---

## Données

| Colonne | Description |
|---------|-------------|
| `Time` | Secondes écoulées depuis la première transaction |
| `V1`–`V28` | Composantes PCA (anonymisées pour confidentialité) |
| `Amount` | Montant de la transaction (€) |
| `Class` | 0 = légitime, 1 = fraude |

**Statistiques clés (dataset réel) :**
- 284 807 transactions sur 2 jours
- 492 fraudes (0.172%)
- Montant moyen : 88.35€

---

## Approche technique

### Prétraitement
- **Normalisation** : `StandardScaler` sur `Amount` et `Time` (V1-V28 déjà normalisées par PCA)
- **Split stratifié** : 80% train / 20% test, stratifié sur la classe
- **SMOTE** (Synthetic Minority Over-sampling Technique) : appliqué uniquement sur le train set pour éviter le data leakage

### Modèles comparés

| Modèle | Avantages |
|--------|-----------|
| Régression Logistique | Interprétable, rapide, baseline solide |
| Random Forest | Robuste, gère bien le bruit |
| XGBoost | State-of-the-art sur données tabulaires |
| SVM (RBF) | Efficace en haute dimension |

### Métriques

Sur un dataset aussi déséquilibré, l'**accuracy est trompeuse** (un modèle prédisant "tout légitime" atteint 99.8% d'accuracy). On utilise :

- **ROC-AUC** : capacité à discriminer fraude/légitime à tous les seuils
- **PR-AUC** (Average Precision) : plus informative que ROC-AUC sur dataset déséquilibré
- **F1-score (classe fraude)** : équilibre précision/rappel sur les fraudes
- **Rappel fraude** : taux de fraudes effectivement détectées (critique métier)
- **Matrice de confusion** : visualisation des VP, FP, VN, FN

---

## Figures générées

| Fichier | Description |
|---------|-------------|
| `01_distribution_classes.png` | Déséquilibre légitime vs fraude |
| `02_distribution_amount.png` | Distribution et boxplot des montants |
| `03_correlation_heatmap.png` | Heatmap de corrélation V1-V28 |
| `04_correlation_features_class.png` | Corrélation de chaque feature avec Class |
| `05_matrices_confusion.png` | 4 matrices de confusion côte à côte |
| `06_courbes_roc.png` | Courbes ROC comparées |
| `07_courbes_precision_recall.png` | Courbes PR comparées |
| `08_comparaison_metriques.png` | Graphe comparatif ROC-AUC, PR-AUC, F1, Rappel |

---

## Stack technique

| Outil | Usage |
|-------|-------|
| Python 3.10+ | Langage principal |
| pandas / numpy | Manipulation des données |
| scikit-learn | Modèles ML, métriques, prétraitement |
| imbalanced-learn | SMOTE |
| XGBoost | Gradient boosting |
| matplotlib / seaborn | Visualisations |
| pytest | Tests unitaires |
| Jupyter | Notebook d'exploration |

---

## Auteur

Projet créé dans un cadre d'apprentissage data science. Dataset original : [ULB Machine Learning Group](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
