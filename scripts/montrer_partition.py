"""Affiche la partition de MNIST pour plusieurs valeurs d'alpha.

Usage : python scripts/montrer_partition.py
Ecrit les heatmaps dans /app/figures/ et imprime les tailles de clients.
"""
from pathlib import Path

from fl.config import charger_config
from fl.datasets import charger_mnist, etiquettes_de
from fl.partition import partition_dirichlet
from fl.viz import figure_heatmap, matrice_clients_classes

ALPHAS = [0.1, 0.5, 1.0, 10.0]


def main() -> None:
    cfg = charger_config()
    train, _ = charger_mnist(cfg.racine_donnees)
    y = etiquettes_de(train)

    sortie = Path("/app/figures")
    sortie.mkdir(exist_ok=True)

    for alpha in ALPHAS:
        parts = partition_dirichlet(y, cfg.nb_clients, alpha, cfg.seed)
        matrice = matrice_clients_classes(parts, y)
        tailles = matrice.sum(axis=1)
        dominante = (matrice.max(axis=1) / tailles).mean()

        print(f"alpha={alpha:<6} tailles={tailles.tolist()}")
        print(f"{'':13}part moyenne de la classe dominante = {dominante:.1%}")

        chemin = sortie / f"partition_alpha{alpha}.png"
        figure_heatmap(matrice, alpha).savefig(chemin, dpi=110)
        print(f"{'':13}heatmap -> {chemin}\n")


if __name__ == "__main__":
    main()
