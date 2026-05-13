"""
Module d'entraînement et d'évaluation des modèles.
Comparaison de : Régression Logistique, Random Forest, XGBoost, SVM.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, average_precision_score,
    roc_curve, precision_recall_curve
)
from xgboost import XGBClassifier


def construire_modeles() -> dict:
    """Instancie les 4 modèles avec des hyperparamètres raisonnables."""
    return {
        "Régression Logistique": LogisticRegression(
            max_iter=1000, random_state=42, class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, max_depth=10, random_state=42,
            n_jobs=-1, class_weight="balanced"
        ),
        "XGBoost": XGBClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            random_state=42, eval_metric="logloss",
            scale_pos_weight=50,  # compense le déséquilibre résiduel
            verbosity=0
        ),
        "SVM": SVC(
            kernel="rbf", probability=True, random_state=42,
            class_weight="balanced", C=1.0
        ),
    }


def entrainer_modele(nom: str, modele, X_train: np.ndarray,
                     y_train: np.ndarray) -> object:
    """Entraîne un modèle et affiche un message de progression."""
    print(f"  [→] Entraînement : {nom}...")
    modele.fit(X_train, y_train)
    print(f"  [✓] {nom} entraîné.")
    return modele


def evaluer_modele(nom: str, modele, X_test: np.ndarray,
                   y_test: np.ndarray) -> dict:
    """
    Évalue un modèle entraîné sur le jeu de test.
    Retourne les métriques clés adaptées aux datasets déséquilibrés.
    """
    y_pred = modele.predict(X_test)
    y_proba = modele.predict_proba(X_test)[:, 1]

    roc_auc = roc_auc_score(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred)
    rapport = classification_report(y_test, y_pred, output_dict=True)

    fpr, tpr, seuils_roc = roc_curve(y_test, y_proba)
    precision, recall, seuils_pr = precision_recall_curve(y_test, y_proba)

    tn, fp, fn, tp = cm.ravel()

    resultats = {
        "nom": nom,
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "confusion_matrix": cm,
        "classification_report": rapport,
        "fpr": fpr,
        "tpr": tpr,
        "precision_curve": precision,
        "recall_curve": recall,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "vp": int(tp),  # vrais positifs (fraudes détectées)
        "fp": int(fp),  # faux positifs
        "vn": int(tn),  # vrais négatifs
        "fn": int(fn),  # faux négatifs (fraudes manquées)
    }

    precision_fraude = rapport.get("1", {}).get("precision", 0)
    recall_fraude = rapport.get("1", {}).get("recall", 0)
    f1_fraude = rapport.get("1", {}).get("f1-score", 0)

    print(f"\n  {'─'*50}")
    print(f"  Modèle : {nom}")
    print(f"  ROC-AUC          : {roc_auc:.4f}")
    print(f"  PR-AUC           : {pr_auc:.4f}")
    print(f"  Précision fraude : {precision_fraude:.4f}")
    print(f"  Rappel fraude    : {recall_fraude:.4f}")
    print(f"  F1-score fraude  : {f1_fraude:.4f}")
    print(f"  Fraudes détectées: {tp}/{tp+fn} ({recall_fraude*100:.1f}%)")
    print(f"  {'─'*50}")

    return resultats


def entrainer_et_evaluer_tous(modeles: dict, X_train: np.ndarray,
                               y_train: np.ndarray, X_test: np.ndarray,
                               y_test: np.ndarray) -> dict:
    """
    Entraîne et évalue tous les modèles.
    Retourne un dictionnaire nom → résultats.
    """
    print("\n" + "=" * 60)
    print("ENTRAÎNEMENT ET ÉVALUATION DES MODÈLES")
    print("=" * 60)

    tous_resultats = {}
    for nom, modele in modeles.items():
        modele_entraine = entrainer_modele(nom, modele, X_train, y_train)
        resultats = evaluer_modele(nom, modele_entraine, X_test, y_test)
        tous_resultats[nom] = resultats

    return tous_resultats


def tableau_comparatif(tous_resultats: dict) -> pd.DataFrame:
    """Génère un tableau comparatif des métriques de tous les modèles."""
    lignes = []
    for nom, res in tous_resultats.items():
        rapport = res["classification_report"]
        lignes.append({
            "Modèle": nom,
            "ROC-AUC": res["roc_auc"],
            "PR-AUC": res["pr_auc"],
            "Précision (fraude)": round(rapport.get("1", {}).get("precision", 0), 4),
            "Rappel (fraude)": round(rapport.get("1", {}).get("recall", 0), 4),
            "F1 (fraude)": round(rapport.get("1", {}).get("f1-score", 0), 4),
            "Fraudes détectées": res["vp"],
            "Fraudes manquées": res["fn"],
        })

    df_comp = pd.DataFrame(lignes).set_index("Modèle")
    print("\n" + "=" * 60)
    print("TABLEAU COMPARATIF")
    print("=" * 60)
    print(df_comp.to_string())
    print("=" * 60 + "\n")
    return df_comp
