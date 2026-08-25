import numpy as np

from fl.partition import partition_dirichlet
from fl.viz import figure_heatmap, matrice_clients_classes


def test_la_matrice_a_la_bonne_forme_et_le_bon_total():
    y = np.repeat(np.arange(10), 100)
    parts = partition_dirichlet(y, nb_clients=5, alpha=0.5, seed=0)
    m = matrice_clients_classes(parts, y, nb_classes=10)
    assert m.shape == (5, 10)
    assert m.sum() == len(y)


def test_les_lignes_correspondent_aux_tailles_des_clients():
    y = np.repeat(np.arange(10), 100)
    parts = partition_dirichlet(y, nb_clients=5, alpha=0.5, seed=0)
    m = matrice_clients_classes(parts, y, nb_classes=10)
    assert m.sum(axis=1).tolist() == [len(p) for p in parts]


def test_la_figure_est_construite():
    y = np.repeat(np.arange(10), 100)
    parts = partition_dirichlet(y, nb_clients=5, alpha=0.5, seed=0)
    fig = figure_heatmap(matrice_clients_classes(parts, y), alpha=0.5)
    assert fig.axes
