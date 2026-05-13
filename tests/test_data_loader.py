"""Tests unitaires pour le module data_loader."""

import pytest
import numpy as np
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data_loader import generer_dataset_simule, explorer_donnees


class TestGenererDatasetSimule:

    def test_dimensions(self):
        df = generer_dataset_simule(n_legitimes=500, n_fraudes=10, seed=0)
        assert df.shape == (510, 31), f"Attendu (510, 31), obtenu {df.shape}"

    def test_colonnes_presentes(self):
        df = generer_dataset_simule(n_legitimes=100, n_fraudes=5, seed=0)
        colonnes_attendues = (
            ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]
        )
        assert list(df.columns) == colonnes_attendues

    def test_classes_binaires(self):
        df = generer_dataset_simule(n_legitimes=100, n_fraudes=10, seed=0)
        assert set(df["Class"].unique()).issubset({0, 1})

    def test_nombre_fraudes(self):
        df = generer_dataset_simule(n_legitimes=200, n_fraudes=20, seed=0)
        assert int(df["Class"].sum()) == 20

    def test_amount_positif(self):
        df = generer_dataset_simule(n_legitimes=200, n_fraudes=10, seed=0)
        assert (df["Amount"] >= 0).all()

    def test_pas_de_valeurs_manquantes(self):
        df = generer_dataset_simule(n_legitimes=300, n_fraudes=15, seed=0)
        assert df.isnull().sum().sum() == 0

    def test_reproductibilite(self):
        df1 = generer_dataset_simule(n_legitimes=100, n_fraudes=5, seed=42)
        df2 = generer_dataset_simule(n_legitimes=100, n_fraudes=5, seed=42)
        pd.testing.assert_frame_equal(df1, df2)

    def test_seeds_differents(self):
        df1 = generer_dataset_simule(n_legitimes=100, n_fraudes=5, seed=1)
        df2 = generer_dataset_simule(n_legitimes=100, n_fraudes=5, seed=2)
        assert not df1.equals(df2)


class TestExplorerDonnees:

    @pytest.fixture
    def df_test(self):
        return generer_dataset_simule(n_legitimes=1000, n_fraudes=50, seed=0)

    def test_retourne_dict(self, df_test):
        rapport = explorer_donnees(df_test)
        assert isinstance(rapport, dict)

    def test_cles_presentes(self, df_test):
        rapport = explorer_donnees(df_test)
        cles = ["dimensions", "n_total", "n_legitimes", "n_fraudes", "taux_fraude_pct"]
        for cle in cles:
            assert cle in rapport, f"Clé manquante : {cle}"

    def test_compte_correct(self, df_test):
        rapport = explorer_donnees(df_test)
        assert rapport["n_total"] == 1050
        assert rapport["n_fraudes"] == 50
        assert rapport["n_legitimes"] == 1000

    def test_taux_fraude(self, df_test):
        rapport = explorer_donnees(df_test)
        taux_attendu = round(50 / 1050 * 100, 4)
        assert abs(rapport["taux_fraude_pct"] - taux_attendu) < 0.01
