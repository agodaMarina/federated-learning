from fl.config import charger_config


def test_charge_les_valeurs_du_yaml():
    # Ce test epingle deliberement la configuration de reference : toute
    # modification de conf/default.yaml doit etre un acte conscient, pas un
    # glissement silencieux qui rendrait deux runs de la grille incomparables.
    cfg = charger_config()
    assert cfg.nb_clients == 10
    assert cfg.rounds == 30
    assert cfg.mu == 0.0


def test_les_surcharges_priment_sur_le_yaml():
    cfg = charger_config(alpha=0.1, methode="fedprox", mu=0.01)
    assert cfg.alpha == 0.1
    assert cfg.methode == "fedprox"
    assert cfg.mu == 0.01


def test_refuse_une_methode_inconnue():
    import pytest

    with pytest.raises(ValueError, match="methode"):
        charger_config(methode="fedmagique")
