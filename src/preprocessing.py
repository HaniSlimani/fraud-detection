"""
Module de prétraitement des données.
Normalisation, split train/test, rééquilibrage SMOTE.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE


def preparer_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Sépare les features de la cible.
    Normalise Amount et Time (les seules colonnes non-PCA).
    """
    df = df.copy()

    scaler_amount = StandardScaler()
    scaler_time = StandardScaler()

    df["Amount_scaled"] = scaler_amount.fit_transform(df[["Amount"]])
    df["Time_scaled"] = scaler_time.fit_transform(df[["Time"]])

    # On supprime les colonnes originales non normalisées
    df.drop(columns=["Amount", "Time"], inplace=True)

    X = df.drop(columns=["Class"])
    y = df["Class"]

    return X, y


def splitter_donnees(X: pd.DataFrame, y: pd.Series,
                     taille_test: float = 0.2,
                     seed: int = 42) -> tuple:
    """Split stratifié pour conserver le ratio fraude/légitime dans chaque split."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=taille_test,
        random_state=seed,
        stratify=y
    )
    print(f"[INFO] Taille train : {len(X_train):,} | Taille test : {len(X_test):,}")
    print(f"[INFO] Fraudes dans train : {int(y_train.sum())} | dans test : {int(y_test.sum())}")
    return X_train, X_test, y_train, y_test


def appliquer_smote(X_train: pd.DataFrame, y_train: pd.Series,
                    seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """
    Applique SMOTE pour rééquilibrer les classes dans le jeu d'entraînement.
    SMOTE ne doit JAMAIS être appliqué sur le jeu de test.
    """
    smote = SMOTE(random_state=seed, k_neighbors=5)
    X_res, y_res = smote.fit_resample(X_train, y_train)

    print(f"[INFO] Après SMOTE — Légitimes : {int((y_res == 0).sum()):,} | "
          f"Fraudes : {int((y_res == 1).sum()):,}")
    return X_res, y_res


def pipeline_complet(df: pd.DataFrame,
                     taille_test: float = 0.2,
                     seed: int = 42) -> dict:
    """
    Pipeline de prétraitement de bout en bout.
    Retourne un dictionnaire avec toutes les données prêtes pour l'entraînement.
    """
    X, y = preparer_features(df)
    X_train, X_test, y_train, y_test = splitter_donnees(X, y, taille_test, seed)
    X_train_res, y_train_res = appliquer_smote(X_train, y_train, seed)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_smote": X_train_res,
        "y_train_smote": y_train_res,
    }
