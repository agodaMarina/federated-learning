"""Entrainement local d'un client et evaluation sur le jeu de test global.

Version FedAvg : la perte est la seule perte de classification. Le terme proximal
de FedProx sera ajoute ici a la tache 10 — le diff tiendra en quelques lignes.
"""
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

_CRITERE = nn.CrossEntropyLoss()


def fixer_graines(seed: int) -> None:
    """Rend un run reproductible : meme seed => memes poids initiaux, memes lots."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def entrainer_localement(
    modele: nn.Module,
    chargeur_donnees: DataLoader,
    epoques: int,
    lr: float,
    momentum: float,
) -> float:
    """Entraine le modele sur les donnees locales. Retourne la perte moyenne."""
    modele.train()
    optimiseur = torch.optim.SGD(modele.parameters(), lr=lr, momentum=momentum)

    somme_pertes, nb_echantillons = 0.0, 0
    for _ in range(epoques):
        for images, cibles in chargeur_donnees:
            optimiseur.zero_grad()
            perte = _CRITERE(modele(images), cibles)
            perte.backward()
            optimiseur.step()

            somme_pertes += perte.item() * len(cibles)
            nb_echantillons += len(cibles)

    return somme_pertes / nb_echantillons if nb_echantillons else 0.0


def evaluer(modele: nn.Module, chargeur_donnees: DataLoader) -> tuple[float, float]:
    """Retourne (perte moyenne, accuracy) sur le chargeur fourni."""
    modele.eval()
    somme_pertes, corrects, total = 0.0, 0, 0

    with torch.no_grad():
        for images, cibles in chargeur_donnees:
            sorties = modele(images)
            somme_pertes += _CRITERE(sorties, cibles).item() * len(cibles)
            corrects += (sorties.argmax(dim=1) == cibles).sum().item()
            total += len(cibles)

    if total == 0:
        return 0.0, 0.0
    return somme_pertes / total, corrects / total
