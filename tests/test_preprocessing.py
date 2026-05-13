"""Tests unitaires pour le module preprocessing."""

import pytest
import numpy as np
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data_loader import generer_dataset_simule
from src.preprocessing import preparer_features, splitter_donnees, appliquer_smote, pipeline_complet


@pytest.fixture(scope="module")
def df_base():
    return generer_dataset_simule(n_legitimes=2000, n_fraudes=80, seed=42)


class TestPreparerFeatures:

    def test_supprime_colonnes_originales(self, df_base):
        X, y = preparer_features(df_base)
        assert "Amount" not in X.columns
        assert "Time" not in X.columns
        assert "Class" not in X.columns

    def test_colonnes_scaled_presentes(self, df_base):
        X, y = preparer_features(df_base)
        assert "Amount_scaled" in X.columns
        assert "Time_scaled" in X.columns

    def test_cible_binaire(self, df_base):
        X, y = preparer_features(df_base)
        assert set(y.unique()).issubset({0, 1})

    def test_pas_de_nan(self, df_base):
        X, y = preparer_features(df_base)
        assert not X.isnull().any().any()

    def test_nombre_colonnes(self, df_base):
        X, y = preparer_features(df_base)
        # 28 features V + Amount_scaled + Time_scaled = 30
        assert X.shape[1] == 30

    def test_normalisation_amount(self, df_base):
        X, _ = preparer_features(df_base)
        # Après StandardScaler, la moyenne doit être proche de 0
        assert abs(X["Amount_scaled"].mean()) < 0.1


class TestSplitterDonnees:

    def test_taille_test(self, df_base):
        X, y = preparer_features(df_base)
        X_train, X_test, y_train, y_test = splitter_donnees(X, y, taille_test=0.2)
        total = len(X_train) + len(X_test)
        assert total == len(df_base)
        assert abs(len(X_test) / total - 0.2) < 0.02

    def test_stratification(self, df_base):
        X, y = preparer_features(df_base)
        _, _, y_train, y_test = splitter_donnees(X, y, taille_test=0.2)
        taux_train = y_train.mean()
        taux_test = y_test.mean()
        assert abs(taux_train - taux_test) < 0.01


class TestAppliquerSmote:

    def test_equilibrage(self, df_base):
        X, y = preparer_features(df_base)
        X_train, _, y_train, _ = splitter_donnees(X, y)
        X_res, y_res = appliquer_smote(X_train, y_train)
        assert int((y_res == 0).sum()) == int((y_res == 1).sum())

    def test_dimensions_coherentes(self, df_base):
        X, y = preparer_features(df_base)
        X_train, _, y_train, _ = splitter_donnees(X, y)
        X_res, y_res = appliquer_smote(X_train, y_train)
        assert X_res.shape[0] == len(y_res)
        assert X_res.shape[1] == X_train.shape[1]


class TestPipelineComplet:

    def test_retourne_dict(self, df_base):
        donnees = pipeline_complet(df_base)
        assert isinstance(donnees, dict)

    def test_cles_presentes(self, df_base):
        donnees = pipeline_complet(df_base)
        cles = ["X_train", "X_test", "y_train", "y_test", "X_train_smote", "y_train_smote"]
        for cle in cles:
            assert cle in donnees

    def test_test_non_surechantillonne(self, df_base):
        donnees = pipeline_complet(df_base)
        # Le test set ne doit pas être rééquilibré
        taux_fraude_test = donnees["y_test"].mean()
        taux_fraude_original = df_base["Class"].mean()
        assert abs(taux_fraude_test - taux_fraude_original) < 0.02
