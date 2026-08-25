import numpy as np
import pytest

from fl.partition import partition_dirichlet


def etiquettes_jouet(nb_par_classe=100, nb_classes=10):
    return np.repeat(np.arange(nb_classes), nb_par_classe)


def test_conserve_tous_les_echantillons_sans_recouvrement():
    y = etiquettes_jouet()
    parts = partition_dirichlet(y, nb_clients=10, alpha=0.5, seed=0)
    tous = np.concatenate(parts)
    assert np.array_equal(np.sort(tous), np.arange(len(y)))


def test_est_deterministe_a_seed_fixe():
    y = etiquettes_jouet()
    a = partition_dirichlet(y, nb_clients=10, alpha=0.5, seed=42)
    b = partition_dirichlet(y, nb_clients=10, alpha=0.5, seed=42)
    for pa, pb in zip(a, b):
        assert np.array_equal(pa, pb)


def test_change_avec_le_seed():
    y = etiquettes_jouet()
    a = partition_dirichlet(y, nb_clients=10, alpha=0.5, seed=1)
    b = partition_dirichlet(y, nb_clients=10, alpha=0.5, seed=2)
    assert not all(np.array_equal(pa, pb) for pa, pb in zip(a, b))


def part_dominante_moyenne(y, parts):
    """Part moyenne de la classe majoritaire chez chaque client : mesure du non-IID."""
    parts_dominantes = []
    for indices in parts:
        comptes = np.bincount(y[indices], minlength=10)
        parts_dominantes.append(comptes.max() / comptes.sum())
    return float(np.mean(parts_dominantes))


def test_alpha_petit_concentre_plus_que_alpha_grand():
    y = etiquettes_jouet(nb_par_classe=500)
    tres_non_iid = partition_dirichlet(y, nb_clients=10, alpha=0.1, seed=0)
    proche_iid = partition_dirichlet(y, nb_clients=10, alpha=100.0, seed=0)
    assert part_dominante_moyenne(y, tres_non_iid) > part_dominante_moyenne(y, proche_iid)


def test_alpha_tres_grand_donne_des_clients_quasi_uniformes():
    y = etiquettes_jouet(nb_par_classe=500)
    parts = partition_dirichlet(y, nb_clients=10, alpha=1000.0, seed=0)
    assert part_dominante_moyenne(y, parts) < 0.2


def test_chaque_client_recoit_au_moins_taille_min():
    y = etiquettes_jouet(nb_par_classe=500)
    parts = partition_dirichlet(y, nb_clients=10, alpha=0.1, seed=0, taille_min=20)
    assert min(len(p) for p in parts) >= 20


def test_refuse_un_alpha_negatif():
    with pytest.raises(ValueError, match="alpha"):
        partition_dirichlet(etiquettes_jouet(), nb_clients=10, alpha=-1.0, seed=0)
