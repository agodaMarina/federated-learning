"""Visualisation de l'heterogeneite : matrice clients x classes et heatmap."""
import matplotlib

matplotlib.use("Agg")  # rendu sans ecran, indispensable en conteneur

import matplotlib.pyplot as plt
import numpy as np


def matrice_clients_classes(
    indices_par_client: list[np.ndarray],
    etiquettes: np.ndarray,
    nb_classes: int = 10,
) -> np.ndarray:
    """Compte, pour chaque client, combien d'echantillons de chaque classe il detient."""
    matrice = np.zeros((len(indices_par_client), nb_classes), dtype=np.int64)
    for client, indices in enumerate(indices_par_client):
        matrice[client] = np.bincount(etiquettes[indices], minlength=nb_classes)
    return matrice


def figure_heatmap(matrice: np.ndarray, alpha: float):
    """Heatmap clients x classes — c'est ce qui rend alpha visible."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    image = ax.imshow(matrice, aspect="auto", cmap="viridis")

    ax.set_xlabel("Classe")
    ax.set_ylabel("Client")
    ax.set_title(f"Repartition des classes par client — Dirichlet(alpha={alpha})")
    ax.set_xticks(range(matrice.shape[1]))
    ax.set_yticks(range(matrice.shape[0]))
    fig.colorbar(image, ax=ax, label="Nombre d'echantillons")
    fig.tight_layout()
    return fig
