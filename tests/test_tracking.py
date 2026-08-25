import mlflow
import pytest

from fl.config import charger_config
from fl import tracking

@pytest.fixture()
def mlflow_local(tmp_path, monkeypatch):
    # SQLite temporaire : MLflow 3.15 refuse le file store, et un test ne doit
    # dependre d'aucun serveur.
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/test.db")
    yield tmp_path

def test_un_run_enregistre_params_metriques_et_tags(mlflow_local):
    cfg = charger_config(methode="fedprox", alpha=0.1, mu=0.01, seed=2)

    with tracking.run_mlflow(cfg, phase="grid"):
        tracking.logger_round(1, test_accuracy=0.5, test_loss=1.2)
        tracking.logger_round(2, test_accuracy=0.7, test_loss=0.8)
        tracking.logger_final(final_accuracy=0.7, rounds_to_target=2)

    client = mlflow.tracking.MlflowClient()
    experience = client.get_experiment_by_name(tracking.EXPERIENCE)
    runs = client.search_runs([experience.experiment_id])
    assert len(runs) == 1

    run = runs[0]
    assert run.data.params["methode"] == "fedprox"
    assert run.data.params["alpha"] == "0.1"
    assert run.data.tags["phase"] == "grid"
    assert run.info.run_name == "fedprox_alpha0.1_mu0.01_seed2"
    assert run.data.metrics["final_accuracy"] == 0.7

    historique = client.get_metric_history(run.info.run_id, "test_accuracy")
    assert [(m.step, m.value) for m in historique] == [(1, 0.5), (2, 0.7)]

def test_logger_final_ignore_les_valeurs_absentes(mlflow_local):
    cfg = charger_config()
    with tracking.run_mlflow(cfg, phase="baseline"):
        tracking.logger_final(final_accuracy=0.9, rounds_to_target=None)

    client = mlflow.tracking.MlflowClient()
    experience = client.get_experiment_by_name(tracking.EXPERIENCE)
    run = client.search_runs([experience.experiment_id])[0]
    assert "rounds_to_target" not in run.data.metrics
    assert run.data.tags["cible_atteinte"] == "non"
