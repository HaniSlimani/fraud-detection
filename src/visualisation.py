"""
Module de visualisation.
Génère et sauvegarde toutes les figures dans outputs/figures/.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay


DOSSIER_FIGURES = "outputs/figures"
PALETTE = {"légitime": "#2196F3", "fraude": "#F44336"}
plt.rcParams.update({
    "figure.dpi": 120,
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _sauvegarder(fig: plt.Figure, nom: str) -> str:
    """Sauvegarde une figure et ferme proprement."""
    os.makedirs(DOSSIER_FIGURES, exist_ok=True)
    chemin = os.path.join(DOSSIER_FIGURES, nom)
    fig.savefig(chemin, bbox_inches="tight")
    plt.close(fig)
    print(f"  [✓] Figure sauvegardée : {chemin}")
    return chemin


def plot_distribution_classes(df: pd.DataFrame) -> str:
    """Diagramme en barres du déséquilibre légitime vs fraude."""
    counts = df["Class"].value_counts().sort_index()
    labels = ["Légitimes", "Fraudes"]
    couleurs = [PALETTE["légitime"], PALETTE["fraude"]]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Déséquilibre des classes", fontsize=14, fontweight="bold")

    # Barres absolues
    axes[0].bar(labels, counts.values, color=couleurs, edgecolor="white", linewidth=1.5)
    axes[0].set_title("Nombre de transactions")
    axes[0].set_ylabel("Nombre")
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 50, f"{v:,}", ha="center", fontsize=11)

    # Camembert
    axes[1].pie(
        counts.values, labels=labels, colors=couleurs,
        autopct="%1.2f%%", startangle=90,
        wedgeprops={"edgecolor": "white", "linewidth": 2}
    )
    axes[1].set_title("Répartition en pourcentage")

    fig.tight_layout()
    return _sauvegarder(fig, "01_distribution_classes.png")


def plot_distribution_amount(df: pd.DataFrame) -> str:
    """Distribution du montant des transactions par classe."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Distribution du montant des transactions", fontsize=14, fontweight="bold")

    legitimes = df[df["Class"] == 0]["Amount"]
    fraudes = df[df["Class"] == 1]["Amount"]

    # Histogramme superposé
    axes[0].hist(legitimes, bins=80, alpha=0.6, color=PALETTE["légitime"],
                 label="Légitimes", density=True)
    axes[0].hist(fraudes, bins=40, alpha=0.7, color=PALETTE["fraude"],
                 label="Fraudes", density=True)
    axes[0].set_title("Distribution (densité)")
    axes[0].set_xlabel("Montant (€)")
    axes[0].set_ylabel("Densité")
    axes[0].legend()
    axes[0].set_xlim(0, 500)

    # Boxplot côte à côte
    data_box = [legitimes[legitimes < legitimes.quantile(0.99)].values,
                fraudes.values]
    bp = axes[1].boxplot(data_box, patch_artist=True, labels=["Légitimes", "Fraudes"])
    for patch, couleur in zip(bp["boxes"], [PALETTE["légitime"], PALETTE["fraude"]]):
        patch.set_facecolor(couleur)
        patch.set_alpha(0.7)
    axes[1].set_title("Boxplot des montants (99e percentile)")
    axes[1].set_ylabel("Montant (€)")

    fig.tight_layout()
    return _sauvegarder(fig, "02_distribution_amount.png")


def plot_correlation_heatmap(df: pd.DataFrame) -> str:
    """Heatmap de corrélation des features V1-V28 avec la classe."""
    cols_V = [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]
    corr = df[cols_V].corr()

    fig, ax = plt.subplots(figsize=(16, 12))
    sns.heatmap(
        corr, ax=ax, cmap="RdBu_r", center=0,
        vmin=-1, vmax=1, linewidths=0.3,
        xticklabels=True, yticklabels=True,
        cbar_kws={"shrink": 0.8}
    )
    ax.set_title("Matrice de corrélation — Features V1-V28, Amount, Class",
                 fontsize=13, fontweight="bold", pad=15)
    fig.tight_layout()
    return _sauvegarder(fig, "03_correlation_heatmap.png")


def plot_features_importantes(df: pd.DataFrame) -> str:
    """
    Corrélation de chaque feature V1-V28 avec la variable cible Class.
    Utile pour identifier les features les plus discriminantes.
    """
    cols_V = [f"V{i}" for i in range(1, 29)]
    correlations = df[cols_V + ["Class"]].corr()["Class"][cols_V].sort_values()

    couleurs = [PALETTE["fraude"] if v > 0 else PALETTE["légitime"] for v in correlations]

    fig, ax = plt.subplots(figsize=(10, 8))
    bars = ax.barh(correlations.index, correlations.values, color=couleurs, edgecolor="white")
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_title("Corrélation des features V1-V28 avec la classe (fraude)",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Corrélation de Pearson")
    fig.tight_layout()
    return _sauvegarder(fig, "04_correlation_features_class.png")


def plot_matrices_confusion(tous_resultats: dict) -> str:
    """Affiche les matrices de confusion des 4 modèles côte à côte."""
    n = len(tous_resultats)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Matrices de confusion — Comparaison des modèles",
                 fontsize=14, fontweight="bold")
    axes_flat = axes.flatten()

    for idx, (nom, res) in enumerate(tous_resultats.items()):
        disp = ConfusionMatrixDisplay(
            confusion_matrix=res["confusion_matrix"],
            display_labels=["Légitime", "Fraude"]
        )
        disp.plot(ax=axes_flat[idx], colorbar=False, cmap="Blues")
        axes_flat[idx].set_title(
            f"{nom}\nROC-AUC={res['roc_auc']:.3f} | PR-AUC={res['pr_auc']:.3f}",
            fontsize=10
        )

    # Masquer les axes vides si < 4 modèles
    for idx in range(n, 4):
        axes_flat[idx].set_visible(False)

    fig.tight_layout()
    return _sauvegarder(fig, "05_matrices_confusion.png")


def plot_courbes_roc(tous_resultats: dict) -> str:
    """Courbes ROC de tous les modèles sur le même graphe."""
    fig, ax = plt.subplots(figsize=(9, 7))

    couleurs_modeles = plt.cm.Set2(np.linspace(0, 0.8, len(tous_resultats)))
    for (nom, res), couleur in zip(tous_resultats.items(), couleurs_modeles):
        ax.plot(res["fpr"], res["tpr"],
                label=f"{nom} (AUC={res['roc_auc']:.3f})",
                linewidth=2, color=couleur)

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Aléatoire (AUC=0.5)")
    ax.set_xlabel("Taux de faux positifs", fontsize=12)
    ax.set_ylabel("Taux de vrais positifs (Rappel)", fontsize=12)
    ax.set_title("Courbes ROC — Comparaison des modèles", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return _sauvegarder(fig, "06_courbes_roc.png")


def plot_courbes_precision_recall(tous_resultats: dict) -> str:
    """
    Courbes Précision-Rappel de tous les modèles.
    Plus informative que ROC sur dataset fortement déséquilibré.
    """
    fig, ax = plt.subplots(figsize=(9, 7))

    couleurs_modeles = plt.cm.Set2(np.linspace(0, 0.8, len(tous_resultats)))
    for (nom, res), couleur in zip(tous_resultats.items(), couleurs_modeles):
        ax.plot(res["recall_curve"], res["precision_curve"],
                label=f"{nom} (PR-AUC={res['pr_auc']:.3f})",
                linewidth=2, color=couleur)

    ax.set_xlabel("Rappel", fontsize=12)
    ax.set_ylabel("Précision", fontsize=12)
    ax.set_title("Courbes Précision-Rappel — Comparaison des modèles",
                 fontsize=13, fontweight="bold")
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    fig.tight_layout()
    return _sauvegarder(fig, "07_courbes_precision_recall.png")


def plot_comparaison_metriques(tous_resultats: dict) -> str:
    """Graphe radar/barres comparant ROC-AUC, PR-AUC, F1 fraude."""
    noms = list(tous_resultats.keys())
    roc_aucs = [r["roc_auc"] for r in tous_resultats.values()]
    pr_aucs = [r["pr_auc"] for r in tous_resultats.values()]
    f1s = [r["classification_report"].get("1", {}).get("f1-score", 0)
           for r in tous_resultats.values()]
    recalls = [r["classification_report"].get("1", {}).get("recall", 0)
               for r in tous_resultats.values()]

    x = np.arange(len(noms))
    largeur = 0.2

    fig, ax = plt.subplots(figsize=(13, 6))
    ax.bar(x - 1.5 * largeur, roc_aucs, largeur, label="ROC-AUC", color="#4CAF50", alpha=0.85)
    ax.bar(x - 0.5 * largeur, pr_aucs, largeur, label="PR-AUC", color="#2196F3", alpha=0.85)
    ax.bar(x + 0.5 * largeur, f1s, largeur, label="F1 (fraude)", color="#FF9800", alpha=0.85)
    ax.bar(x + 1.5 * largeur, recalls, largeur, label="Rappel (fraude)", color="#F44336", alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(noms, fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Comparaison des métriques par modèle", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)

    fig.tight_layout()
    return _sauvegarder(fig, "08_comparaison_metriques.png")


def generer_toutes_les_figures(df: pd.DataFrame, tous_resultats: dict) -> list[str]:
    """
    Point d'entrée unique : génère et sauvegarde toutes les figures.
    Retourne la liste des chemins générés.
    """
    print("\n" + "=" * 60)
    print("GÉNÉRATION DES VISUALISATIONS")
    print("=" * 60)

    figures = [
        plot_distribution_classes(df),
        plot_distribution_amount(df),
        plot_correlation_heatmap(df),
        plot_features_importantes(df),
        plot_matrices_confusion(tous_resultats),
        plot_courbes_roc(tous_resultats),
        plot_courbes_precision_recall(tous_resultats),
        plot_comparaison_metriques(tous_resultats),
    ]

    print(f"\n[✓] {len(figures)} figures générées dans '{DOSSIER_FIGURES}/'\n")
    return figures
