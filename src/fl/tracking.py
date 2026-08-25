"""MLflow est la source de verite unique des resultats du projet.

Un run = une configuration (methode, alpha, mu, seed). Les metriques par round sont
loggees avec `step=round` : c'est ce qui fabrique les courbes de convergence.
"""
import os
from contextlib import contextmanager
from dataclasses import asdict

import mlflow

EXPERIENCE = "mnist-noniid"
_URI_PAR_DEFAUT = "http://mlflow:5000"


def configurer_mlflow() -> None:
    """Pointe MLflow vers le serveur du compose (ou vers l'URI de l'environnement)."""
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", _URI_PAR_DEFAUT))
    mlflow.set_experiment(EXPERIENCE)


@contextmanager
def run_mlflow(cfg, phase: str):
    """Ouvre un run MLflow nomme d'apres la config, avec params et tags."""
    configurer_mlflow()
    with mlflow.start_run(run_name=cfg.nom_du_run()) as run_actif:
        mlflow.set_tags({"phase": phase, "methode": cfg.methode})
        mlflow.log_params(asdict(cfg))
        yield run_actif


def logger_round(numero: int, **metriques: float) -> None:
    """Une mesure par round : `step` est l'axe des abscisses des courbes."""
    mlflow.log_metrics(metriques, step=numero)


def logger_final(**metriques) -> None:
    """Metriques de fin de run. `rounds_to_target=None` signifie "jamais atteint"."""
    # Le tag n'est pose QUE si la cible a ete evaluee : sans cible demandee,
    # ecrire "oui" serait mentir.
    if "rounds_to_target" in metriques:
        if metriques["rounds_to_target"] is None:
            metriques.pop("rounds_to_target")
            mlflow.set_tag("cible_atteinte", "non")
        else:
            mlflow.set_tag("cible_atteinte", "oui")
    mlflow.log_metrics({cle: float(valeur) for cle, valeur in metriques.items()})


def logger_figure(figure, nom_fichier: str) -> None:
    """Attache une figure matplotlib au run (heatmap de partition, courbes)."""
    mlflow.log_figure(figure, nom_fichier)
