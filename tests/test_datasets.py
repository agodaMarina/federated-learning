import numpy as np

from fl.datasets import chargeur, charger_mnist, etiquettes_de


def test_mnist_a_les_bonnes_tailles():
    train, test = charger_mnist("/data")
    assert len(train) == 60000
    assert len(test) == 10000


def test_les_etiquettes_couvrent_les_dix_classes():
    train, _ = charger_mnist("/data")
    y = etiquettes_de(train)
    assert y.shape == (60000,)
    assert set(np.unique(y).tolist()) == set(range(10))


def test_le_chargeur_restreint_aux_indices_demandes():
    train, _ = charger_mnist("/data")
    ch = chargeur(train, np.arange(100), batch_size=10, melanger=False)
    assert len(ch.dataset) == 100
    images, cibles = next(iter(ch))
    assert images.shape == (10, 1, 28, 28)
    assert cibles.shape == (10,)
