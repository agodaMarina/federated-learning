import pandas as pd

from fl.lecture_mlflow import tableau_croise

def test_le_tableau_croise_agrege_les_seeds():
    runs = pd.DataFrame(
        {
            "methode": ["fedavg", "fedavg", "fedprox", "fedprox"],
            "alpha": [0.1, 0.1, 0.1, 0.1],
            "final_accuracy": [0.80, 0.90, 0.86, 0.94],
            "stabilite": [0.02, 0.04, 0.01, 0.01],
            "rounds_to_target": [40.0, 30.0, 20.0, 10.0],
        }
    )
    table = tableau_croise(runs)
    fedavg = table[(table["methode"] == "fedavg") & (table["alpha"] == 0.1)].iloc[0]

    assert fedavg["accuracy_moyenne"] == 0.85
    assert fedavg["accuracy_ecart_type"] > 0
    assert fedavg["stabilite_moyenne"] == 0.03
    assert fedavg["rounds_medians"] == 35.0
    assert fedavg["nb_seeds"] == 2

def test_le_tableau_est_trie_par_alpha_puis_methode():
    runs = pd.DataFrame(
        {
            "methode": ["fedprox", "fedavg", "fedavg"],
            "alpha": [1.0, 1.0, 0.1],
            "final_accuracy": [0.9, 0.9, 0.9],
            "stabilite": [0.01, 0.01, 0.01],
            "rounds_to_target": [10.0, 10.0, 10.0],
        }
    )
    table = tableau_croise(runs)
    assert table["alpha"].tolist() == [0.1, 1.0, 1.0]
    assert table["methode"].tolist() == ["fedavg", "fedavg", "fedprox"]
