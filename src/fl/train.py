"""Entrainement local d'un client et evaluation sur le jeu de test global.

Contient le terme proximal de FedProx : c'est la SEULE difference entre les deux
algorithmes compares dans ce projet.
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
    mu: float = 0.0,
) -> float:
    """Entraine le modele sur les donnees locales. Retourne la perte de classification.

    * Terme proximal de FedProx : si mu > 0, on ajoute (mu/2)*||w - w_t||^2 a la perte,
    ou w_t est le modele global recu au debut du round. Ce terme penalise la derive
    du modele local par rapport au consensus global — c'est toute la difference entre
    FedProx et FedAvg (Li et al., 2020). mu = 0 redonne FedAvg exactement.
    """
    modele.train()
    optimiseur = torch.optim.SGD(modele.parameters(), lr=lr, momentum=momentum)

    # w_t : copie figee du modele global, prise AVANT tout pas de gradient.
    poids_globaux = None
    if mu > 0.0:
        poids_globaux = [p.detach().clone() for p in modele.parameters()]

    somme_pertes, nb_echantillons = 0.0, 0
    for _ in range(epoques):
        for images, cibles in chargeur_donnees:
            optimiseur.zero_grad()

            perte_classification = _CRITERE(modele(images), cibles)
            perte_totale = perte_classification

            if poids_globaux is not None:
                ecart_au_global = sum(
                    ((locale - globale) ** 2).sum()
                    for locale, globale in zip(modele.parameters(), poids_globaux)
                )
                perte_totale = perte_classification + (mu / 2.0) * ecart_au_global

            perte_totale.backward()
            optimiseur.step()

            # On ne comptabilise que la perte de classification : elle reste
            # comparable entre FedAvg et FedProx.
            somme_pertes += perte_classification.item() * len(cibles)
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
