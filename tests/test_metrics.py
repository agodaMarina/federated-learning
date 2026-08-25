import pytest

from fl.metrics import (
    accuracy_finale,
    moyenne_glissante,
    rounds_pour_cible,
    stabilite,
)


def test_moyenne_glissante_sur_un_cas_calcule_a_la_main():
    # fenetre 3 sur [1,2,3,4,5] : (1+2+3)/3=2, (2+3+4)/3=3, (3+4+5)/3=4
    assert moyenne_glissante([1, 2, 3, 4, 5], fenetre=3) == pytest.approx([2.0, 3.0, 4.0])


def test_moyenne_glissante_trop_courte_est_vide():
    assert moyenne_glissante([1, 2], fenetre=3) == []


def test_rounds_pour_cible_rend_le_round_de_fin_de_fenetre():
    # fenetres : fin r3 -> 0.2 ; fin r4 -> 0.333 ; fin r5 -> 0.5
    # la cible 0.5 est donc atteinte au round 5
    assert rounds_pour_cible([0.1, 0.2, 0.3, 0.5, 0.7], cible=0.5, fenetre=3) == 5


def test_rounds_pour_cible_rend_none_si_jamais_atteinte():
    assert rounds_pour_cible([0.1] * 10, cible=0.9, fenetre=3) is None


def test_rounds_pour_cible_avec_fenetre_de_un_est_le_premier_depassement():
    assert rounds_pour_cible([0.1, 0.4, 0.95, 0.2], cible=0.9, fenetre=1) == 3


def test_accuracy_finale_moyenne_les_derniers_rounds():
    # les 5 derniers : 0.90 0.92 0.94 0.96 0.98 -> moyenne 0.94
    courbe = [0.1, 0.5, 0.90, 0.92, 0.94, 0.96, 0.98]
    assert accuracy_finale(courbe, derniers=5) == pytest.approx(0.94)


def test_accuracy_finale_tolere_une_courbe_plus_courte_que_la_fenetre():
    assert accuracy_finale([0.8, 1.0], derniers=5) == pytest.approx(0.9)


def test_stabilite_est_nulle_sur_un_plateau_parfait():
    assert stabilite([0.95] * 5, derniers=5) == pytest.approx(0.0)


def test_stabilite_sur_un_cas_calcule_a_la_main():
    # ecart-type de [0.8, 1.0] : moyenne 0.9, ecarts +/-0.1
    assert stabilite([0.8, 1.0], derniers=2) == pytest.approx(0.1)


def test_stabilite_croit_avec_l_amplitude_des_oscillations():
    calme = [0.94, 0.95, 0.94, 0.95, 0.94]
    agite = [0.90, 1.00, 0.90, 1.00, 0.90]
    assert stabilite(agite) > stabilite(calme)
