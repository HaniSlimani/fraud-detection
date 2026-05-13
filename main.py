"""
Point d'entrée principal du projet de détection de fraude bancaire.
Lance le pipeline complet : chargement → exploration → prétraitement
→ entraînement → évaluation → visualisations.
"""

import os
import sys

# Assure que le répertoire racine est dans le PYTHONPATH
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import charger_donnees, explorer_donnees
from src.preprocessing import pipeline_complet
from src.models import construire_modeles, entrainer_et_evaluer_tous, tableau_comparatif
from src.visualisation import generer_toutes_les_figures


def main():
    print("\n" + "=" * 60)
    print("  DÉTECTION DE FRAUDE BANCAIRE — PIPELINE COMPLET")
    print("=" * 60 + "\n")

    # 1. Chargement des données
    df = charger_donnees(dossier_data="data")

    # 2. Exploration
    rapport = explorer_donnees(df)

    # 3. Prétraitement (normalisation + split + SMOTE)
    print("\n" + "=" * 60)
    print("PRÉTRAITEMENT")
    print("=" * 60)
    donnees = pipeline_complet(df, taille_test=0.2, seed=42)

    X_train_smote = donnees["X_train_smote"]
    y_train_smote = donnees["y_train_smote"]
    X_test = donnees["X_test"]
    y_test = donnees["y_test"]

    # 4. Entraînement et évaluation des 4 modèles
    modeles = construire_modeles()
    tous_resultats = entrainer_et_evaluer_tous(
        modeles, X_train_smote, y_train_smote, X_test, y_test
    )

    # 5. Tableau comparatif
    df_comparaison = tableau_comparatif(tous_resultats)

    # 6. Visualisations
    figures_generees = generer_toutes_les_figures(df, tous_resultats)

    # 7. Résumé final
    meilleur_roc = max(tous_resultats.items(), key=lambda x: x[1]["roc_auc"])
    meilleur_pr = max(tous_resultats.items(), key=lambda x: x[1]["pr_auc"])

    print("=" * 60)
    print("RÉSUMÉ FINAL")
    print("=" * 60)
    print(f"  Dataset         : {rapport['n_total']:,} transactions")
    print(f"  Fraudes réelles : {rapport['n_fraudes']} ({rapport['taux_fraude_pct']}%)")
    print(f"  Meilleur ROC-AUC : {meilleur_roc[0]} ({meilleur_roc[1]['roc_auc']:.4f})")
    print(f"  Meilleur PR-AUC  : {meilleur_pr[0]} ({meilleur_pr[1]['pr_auc']:.4f})")
    print(f"  Figures générées : {len(figures_generees)} dans outputs/figures/")
    print("=" * 60 + "\n")

    return tous_resultats


if __name__ == "__main__":
    main()
