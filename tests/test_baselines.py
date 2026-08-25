from fl.baselines import entrainer_local_seul
from fl.config import charger_config

def test_local_seul_retourne_une_accuracy_par_round(monkeypatch, tmp_path):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/test.db")
    from fl.tracking import run_mlflow

    cfg = charger_config(methode="local", alpha=0.5, rounds=2, nb_clients=3, seed=0)
    with run_mlflow(cfg, phase="baseline"):
        accuracies = entrainer_local_seul(cfg)

    assert len(accuracies) == 2
    assert all(0.0 <= a <= 1.0 for a in accuracies)
