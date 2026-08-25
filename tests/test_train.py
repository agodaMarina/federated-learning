import numpy as np
import torch

from fl.datasets import chargeur, charger_mnist
from fl.models import PetitCNN
from fl.train import entrainer_localement, evaluer, fixer_graines


def petit_chargeur(n=256, batch_size=32, melanger=True):
    train, _ = charger_mnist("/data")
    return chargeur(train, np.arange(n), batch_size=batch_size, melanger=melanger)


def test_entrainer_retourne_une_perte_finie():
    fixer_graines(0)
    perte = entrainer_localement(PetitCNN(), petit_chargeur(), epoques=1, lr=0.01, momentum=0.9)
    assert np.isfinite(perte)
    assert perte > 0


def test_entrainer_fait_baisser_la_perte():
    fixer_graines(0)
    modele = PetitCNN()
    donnees = petit_chargeur(n=512, melanger=False)

    perte_avant, _ = evaluer(modele, donnees)
    entrainer_localement(modele, donnees, epoques=3, lr=0.05, momentum=0.9)
    perte_apres, _ = evaluer(modele, donnees)

    assert perte_apres < perte_avant


def test_evaluer_retourne_une_accuracy_dans_zero_un():
    fixer_graines(0)
    _, accuracy = evaluer(PetitCNN(), petit_chargeur(melanger=False))
    assert 0.0 <= accuracy <= 1.0


def test_entrainer_ne_modifie_pas_les_poids_quand_il_n_y_a_aucune_epoque():
    from fl.models import obtenir_poids

    fixer_graines(0)
    modele = PetitCNN()
    avant = obtenir_poids(modele)
    entrainer_localement(modele, petit_chargeur(), epoques=0, lr=0.01, momentum=0.9)
    for a, b in zip(avant, obtenir_poids(modele)):
        assert np.allclose(a, b)
