import numpy as np
import pytest

from fl.strategies import moyenne_ponderee

def test_cas_calculable_a_la_main():
    # Client A : poids 10.0 sur 300 echantillons ; client B : 20.0 sur 100.
    # Moyenne ponderee attendue : (300*10 + 100*20) / 400 = 12.5
    a = ([np.array([10.0])], 300)
    b = ([np.array([20.0])], 100)
    assert moyenne_ponderee([a, b])[0] == pytest.approx(12.5)

def test_des_clients_de_meme_taille_donnent_la_moyenne_simple():
    a = ([np.array([0.0, 4.0])], 50)
    b = ([np.array([2.0, 8.0])], 50)
    assert np.allclose(moyenne_ponderee([a, b])[0], [1.0, 6.0])

def test_un_seul_client_rend_ses_propres_poids():
    poids = [np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([5.0])]
    resultat = moyenne_ponderee([(poids, 42)])
    for obtenu, attendu in zip(resultat, poids):
        assert np.allclose(obtenu, attendu)

def test_preserve_les_formes_de_chaque_couche():
    poids_a = [np.zeros((3, 2)), np.zeros(5)]
    poids_b = [np.ones((3, 2)), np.ones(5)]
    resultat = moyenne_ponderee([(poids_a, 1), (poids_b, 3)])
    assert [couche.shape for couche in resultat] == [(3, 2), (5,)]
    assert np.allclose(resultat[0], 0.75)

def test_refuse_une_liste_vide():
    with pytest.raises(ValueError, match="aucun client"):
        moyenne_ponderee([])
