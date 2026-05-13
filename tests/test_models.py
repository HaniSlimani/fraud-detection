"""Tests unitaires pour le module models."""

import pytest
import numpy as np
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data_loader import generer_dataset_simule
from src.preprocessing import pipeline_complet
from src.models import construire_modeles, entrainer_modele, evaluer_modele, tableau_comparatif


@pytest.fixture(scope="module")
def donnees_pretrai():
    df = generer_dataset_simule(n_legitimes=1500, n_fraudes=60, seed=42)
    return pipeline_complet(df, taille_test=0.2, seed=42)


class TestConstruireModeles:

    def test_retourne_dict(self):
        modeles = construire_modeles()
        assert isinstance(modeles, dict)

    def test_quatre_modeles(self):
        modeles = construire_modeles()
        assert len(modeles) == 4

    def test_noms_modeles(self):
        modeles = construire_modeles()
        noms = list(modeles.keys())
        assert "Régression Logistique" in noms
        assert "Random Forest" in noms
        assert "XGBoost" in noms
        assert "SVM" in noms

    def test_modeles_ont_fit(self):
        modeles = construire_modeles()
        for nom, modele in modeles.items():
            assert hasattr(modele, "fit"), f"{nom} n'a pas de méthode fit"
            assert hasattr(modele, "predict"), f"{nom} n'a pas de méthode predict"


class TestEntraînerEtEvaluer:

    def test_entrainement_basique(self, donnees_pretrai):
        modeles = construire_modeles()
        nom = "Régression Logistique"
        modele = modeles[nom]
        modele_entraine = entrainer_modele(
            nom, modele,
            donnees_pretrai["X_train_smote"],
            donnees_pretrai["y_train_smote"]
        )
        assert hasattr(modele_entraine, "classes_")

    def test_evaluation_retourne_metriques(self, donnees_pretrai):
        modeles = construire_modeles()
        nom = "Régression Logistique"
        modele = modeles[nom]
        modele.fit(donnees_pretrai["X_train_smote"], donnees_pretrai["y_train_smote"])
        resultats = evaluer_modele(
            nom, modele,
            donnees_pretrai["X_test"],
            donnees_pretrai["y_test"]
        )
        assert "roc_auc" in resultats
        assert "pr_auc" in resultats
        assert "confusion_matrix" in resultats

    def test_roc_auc_entre_0_et_1(self, donnees_pretrai):
        modeles = construire_modeles()
        nom = "Régression Logistique"
        modele = modeles[nom]
        modele.fit(donnees_pretrai["X_train_smote"], donnees_pretrai["y_train_smote"])
        resultats = evaluer_modele(
            nom, modele,
            donnees_pretrai["X_test"],
            donnees_pretrai["y_test"]
        )
        assert 0 <= resultats["roc_auc"] <= 1
        assert 0 <= resultats["pr_auc"] <= 1

    def test_roc_auc_superieur_aleatoire(self, donnees_pretrai):
        # Un modèle entraîné sur données simulées doit faire mieux qu'aléatoire
        modeles = construire_modeles()
        nom = "Random Forest"
        modele = modeles[nom]
        modele.fit(donnees_pretrai["X_train_smote"], donnees_pretrai["y_train_smote"])
        resultats = evaluer_modele(
            nom, modele,
            donnees_pretrai["X_test"],
            donnees_pretrai["y_test"]
        )
        assert resultats["roc_auc"] > 0.5


class TestTableauComparatif:

    def test_retourne_dataframe(self, donnees_pretrai):
        modeles = construire_modeles()
        tous_resultats = {}
        for nom, modele in modeles.items():
            modele.fit(donnees_pretrai["X_train_smote"], donnees_pretrai["y_train_smote"])
            tous_resultats[nom] = evaluer_modele(
                nom, modele,
                donnees_pretrai["X_test"],
                donnees_pretrai["y_test"]
            )
        df_comp = tableau_comparatif(tous_resultats)
        assert isinstance(df_comp, pd.DataFrame)

    def test_lignes_correctes(self, donnees_pretrai):
        modeles = construire_modeles()
        tous_resultats = {}
        for nom, modele in modeles.items():
            modele.fit(donnees_pretrai["X_train_smote"], donnees_pretrai["y_train_smote"])
            tous_resultats[nom] = evaluer_modele(
                nom, modele,
                donnees_pretrai["X_test"],
                donnees_pretrai["y_test"]
            )
        df_comp = tableau_comparatif(tous_resultats)
        assert len(df_comp) == 4
