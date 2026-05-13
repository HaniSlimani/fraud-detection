"""
Module de chargement des données.
Tente de télécharger le dataset Kaggle creditcard.csv,
sinon génère un dataset simulé réaliste avec les mêmes colonnes.
"""

import os
import numpy as np
import pandas as pd


def telecharger_depuis_kaggle(chemin_sortie: str) -> bool:
    """Tente de télécharger le dataset via la CLI Kaggle."""
    try:
        import subprocess
        resultat = subprocess.run(
            ["kaggle", "datasets", "download", "-d",
             "mlg-ulb/creditcardfraud", "-p", chemin_sortie, "--unzip"],
            capture_output=True, text=True, timeout=120
        )
        fichier = os.path.join(chemin_sortie, "creditcard.csv")
        return resultat.returncode == 0 and os.path.exists(fichier)
    except Exception:
        return False


def generer_dataset_simule(n_legitimes: int = 28000, n_fraudes: int = 492,
                            seed: int = 42) -> pd.DataFrame:
    """
    Génère un dataset simulé reproduisant la structure de creditcard.csv.

    Le taux de fraude (~1.7%) et les distributions des features V1-V28
    (composantes PCA centrées réduites) sont reproduits fidèlement.
    """
    rng = np.random.default_rng(seed)
    n_total = n_legitimes + n_fraudes

    # Colonnes V1-V28 : distributions gaussiennes avec différences fraude/légitime
    # Les moyennes sont calibrées d'après les statistiques publiques du vrai dataset
    moyennes_fraude = np.array([
        -4.77, 3.62, -7.03, 4.46, -3.50, -1.34, -5.57,  0.57,
        -2.58, -4.50,  2.74, -0.99, -2.33,  0.46,  0.25,  0.32,
        -1.89, 0.01,  0.44, -0.07, -0.14, -0.29, -0.37,  0.08,
         0.01, -0.07, -0.15,  0.00
    ])

    # Transactions légitimes
    V_legitimes = rng.multivariate_normal(
        mean=np.zeros(28),
        cov=np.eye(28),
        size=n_legitimes
    )
    time_legitimes = np.sort(rng.uniform(0, 172792, n_legitimes))
    amount_legitimes = rng.exponential(scale=88, size=n_legitimes)
    amount_legitimes = np.clip(amount_legitimes, 0, 25691)

    # Transactions frauduleuses
    V_fraudes = rng.multivariate_normal(
        mean=moyennes_fraude,
        cov=np.eye(28) * 1.5,
        size=n_fraudes
    )
    time_fraudes = rng.uniform(0, 172792, n_fraudes)
    amount_fraudes = rng.exponential(scale=122, size=n_fraudes)
    amount_fraudes = np.clip(amount_fraudes, 0, 2126)

    # Assemblage
    V = np.vstack([V_legitimes, V_fraudes])
    time_col = np.concatenate([time_legitimes, time_fraudes])
    amount_col = np.concatenate([amount_legitimes, amount_fraudes])
    labels = np.array([0] * n_legitimes + [1] * n_fraudes)

    colonnes_V = [f"V{i}" for i in range(1, 29)]
    df = pd.DataFrame(V, columns=colonnes_V)
    df.insert(0, "Time", time_col)
    df["Amount"] = amount_col
    df["Class"] = labels

    # Mélange aléatoire
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    return df


def charger_donnees(dossier_data: str = "data") -> pd.DataFrame:
    """
    Point d'entrée principal : charge les données depuis le CSV si disponible,
    sinon génère un dataset simulé et le sauvegarde.
    """
    os.makedirs(dossier_data, exist_ok=True)
    chemin_csv = os.path.join(dossier_data, "creditcard.csv")

    if os.path.exists(chemin_csv):
        print(f"[INFO] Chargement depuis {chemin_csv}")
        df = pd.read_csv(chemin_csv)
        return df

    print("[INFO] Dataset non trouvé. Tentative de téléchargement Kaggle...")
    if telecharger_depuis_kaggle(dossier_data):
        print("[INFO] Téléchargement Kaggle réussi.")
        return pd.read_csv(chemin_csv)

    print("[INFO] Kaggle indisponible. Génération du dataset simulé...")
    df = generer_dataset_simule()
    df.to_csv(chemin_csv, index=False)
    print(f"[INFO] Dataset simulé sauvegardé dans {chemin_csv} ({len(df)} lignes)")
    return df


def explorer_donnees(df: pd.DataFrame) -> dict:
    """
    Exploration initiale : dimensions, types, valeurs manquantes, distribution des classes.
    Retourne un dictionnaire récapitulatif.
    """
    n_fraudes = int(df["Class"].sum())
    n_total = len(df)
    n_legitimes = n_total - n_fraudes

    rapport = {
        "dimensions": df.shape,
        "types": df.dtypes.to_dict(),
        "valeurs_manquantes": df.isnull().sum().to_dict(),
        "n_total": n_total,
        "n_legitimes": n_legitimes,
        "n_fraudes": n_fraudes,
        "taux_fraude_pct": round(n_fraudes / n_total * 100, 4),
        "statistiques_amount": df["Amount"].describe().to_dict(),
        "statistiques_time": df["Time"].describe().to_dict(),
    }

    print("\n" + "=" * 60)
    print("EXPLORATION DES DONNÉES")
    print("=" * 60)
    print(f"  Dimensions       : {rapport['dimensions']}")
    print(f"  Valeurs manquantes: {sum(rapport['valeurs_manquantes'].values())}")
    print(f"  Transactions légitimes : {n_legitimes:,}")
    print(f"  Transactions frauduleuses : {n_fraudes:,}")
    print(f"  Taux de fraude   : {rapport['taux_fraude_pct']}%")
    print("=" * 60 + "\n")

    return rapport
