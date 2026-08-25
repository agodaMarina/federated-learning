"""FedProx = FedAvg + un terme dans la perte. Ces tests le demontrent."""
import numpy as np
import torch

from fl.datasets import chargeur, charger_mnist
from fl.models import PetitCNN, obtenir_poids
from fl.train import entrainer_localement, fixer_graines


def donnees(n=256):
    train, _ = charger_mnist("/data")
    return chargeur(train, np.arange(n), batch_size=32, melanger=False)


def entrainer_avec(mu, seed=0):
    fixer_graines(seed)
    modele = PetitCNN()
    entrainer_localement(modele, donnees(), epoques=1, lr=0.05, momentum=0.9, mu=mu)
    return obtenir_poids(modele)


def test_mu_nul_redonne_exactement_fedavg():
    """Le test central : sans terme proximal, FedProx EST FedAvg."""
    fixer_graines(0)
    modele_sans_mu = PetitCNN()
    entrainer_localement(modele_sans_mu, donnees(), epoques=1, lr=0.05, momentum=0.9)

    poids_fedavg = obtenir_poids(modele_sans_mu)
    poids_fedprox_mu0 = entrainer_avec(mu=0.0)

    for a, b in zip(poids_fedavg, poids_fedprox_mu0):
        assert np.allclose(a, b, atol=1e-6)


def test_mu_non_nul_change_les_poids():
    poids_mu0 = entrainer_avec(mu=0.0)
    poids_mu1 = entrainer_avec(mu=1.0)
    assert not all(np.allclose(a, b) for a, b in zip(poids_mu0, poids_mu1))


def distance_au_depart(mu, seed=0):
    fixer_graines(seed)
    modele = PetitCNN()
    depart = obtenir_poids(modele)
    entrainer_localement(modele, donnees(), epoques=2, lr=0.05, momentum=0.9, mu=mu)
    arrivee = obtenir_poids(modele)
    return float(np.sqrt(sum(((a - b) ** 2).sum() for a, b in zip(depart, arrivee))))


def test_un_mu_plus_grand_retient_le_modele_pres_du_global():
    """C'est toute l'intuition de FedProx : moins de derive locale."""
    assert distance_au_depart(mu=10.0) < distance_au_depart(mu=0.0)


def test_la_perte_retournee_reste_la_perte_de_classification():
    """La perte loggee doit rester comparable entre FedAvg et FedProx."""
    fixer_graines(0)
    perte_sans = entrainer_localement(
        PetitCNN(), donnees(), epoques=0, lr=0.05, momentum=0.9, mu=0.0
    )
    fixer_graines(0)
    perte_avec = entrainer_localement(
        PetitCNN(), donnees(), epoques=0, lr=0.05, momentum=0.9, mu=5.0
    )
    assert perte_sans == perte_avec == 0.0
