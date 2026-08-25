import numpy as np
import torch

from fl.models import PetitCNN, fixer_poids, obtenir_poids


def test_la_sortie_a_dix_logits_par_image():
    modele = PetitCNN()
    sortie = modele(torch.randn(4, 1, 28, 28))
    assert sortie.shape == (4, 10)


def test_les_poids_font_un_aller_retour_sans_perte():
    modele = PetitCNN()
    poids = obtenir_poids(modele)
    assert all(isinstance(couche, np.ndarray) for couche in poids)

    autre = PetitCNN()
    fixer_poids(autre, poids)
    for a, b in zip(obtenir_poids(autre), poids):
        assert np.allclose(a, b)


def test_deux_modeles_a_la_meme_graine_sont_identiques():
    from fl.train import fixer_graines

    fixer_graines(7)
    a = obtenir_poids(PetitCNN())
    fixer_graines(7)
    b = obtenir_poids(PetitCNN())
    for ca, cb in zip(a, b):
        assert np.allclose(ca, cb)
