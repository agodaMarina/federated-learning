"""Chargement de MNIST et decoupage en sous-ensembles par indices.

Le jeu de test est global : toutes les methodes (centralise, local, FedAvg, FedProx)
sont evaluees exactement sur les memes 10 000 images. C'est ce qui rend la
comparaison honnete.
"""
from functools import lru_cache

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

# Moyenne et ecart-type classiques de MNIST.
_NORMALISATION = transforms.Normalize((0.1307,), (0.3081,))


@lru_cache(maxsize=2)
def charger_mnist(racine: str = "/data") -> tuple[Dataset, Dataset]:
    """Retourne (entrainement, test). Les donnees sont deja dans l'image Docker.

    Mise en cache : a la tache 9, chaque client simule rappellera cette fonction.
    Sans cache, MNIST serait relu depuis le disque des centaines de fois.
    """
    transformation = transforms.Compose([transforms.ToTensor(), _NORMALISATION])
    train = datasets.MNIST(root=racine, train=True, download=False, transform=transformation)
    test = datasets.MNIST(root=racine, train=False, download=False, transform=transformation)
    return train, test


def etiquettes_de(jeu: Dataset) -> np.ndarray:
    """Etiquettes du jeu sous forme de tableau numpy — sert a partitionner."""
    cibles = jeu.targets
    if isinstance(cibles, torch.Tensor):
        return cibles.numpy()
    return np.asarray(cibles)


def chargeur(
    jeu: Dataset,
    indices: np.ndarray | None,
    batch_size: int,
    melanger: bool,
) -> DataLoader:
    """DataLoader sur tout le jeu (indices=None) ou sur un sous-ensemble."""
    sous_jeu = jeu if indices is None else Subset(jeu, indices.tolist())
    return DataLoader(sous_jeu, batch_size=batch_size, shuffle=melanger, num_workers=0)
