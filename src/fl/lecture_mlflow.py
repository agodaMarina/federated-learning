"""Lecture des resultats depuis MLflow — source de verite unique du projet.

Le dashboard et l'export de tableau passent tous deux par ici : une seule facon de
lire les resultats, donc aucune divergence possible entre l'ecran et le rapport.
"""
import mlflow
import pandas as pd

from fl.tracking import EXPERIENCE, configurer_mlflow

_COLONNES = {
    "run_id": "run_id",
    "tags.mlflow.runName": "run_name",
    "params.methode": "methode",
    "params.alpha": "alpha",
    "params.mu": "mu",
    "params.seed": "seed",
    "params.rounds": "rounds",
    "tags.phase": "phase",
    "tags.cible_atteinte": "cible_atteinte",
    "metrics.final_accuracy": "final_accuracy",
    "metrics.accuracy_dernier_round": "accuracy_dernier_round",
    "metrics.stabilite": "stabilite",
    "metrics.rounds_to_target": "rounds_to_target",
}

_NUMERIQUES = (
    "alpha", "mu", "rounds", "final_accuracy",
    "accuracy_dernier_round", "stabilite", "rounds_to_target",
)


def charger_runs(seulement_termines: bool = True) -> pd.DataFrame:
    """Tous les runs de l'experience, a plat, avec des types utilisables."""
    configurer_mlflow()
    filtre = "attributes.status = 'FINISHED'" if seulement_termines else ""
    brut = mlflow.search_runs(experiment_names=[EXPERIENCE], filter_string=filtre)
    if brut.empty:
        return pd.DataFrame(columns=list(_COLONNES.values()))

    presentes = {source: cible for source, cible in _COLONNES.items() if source in brut}
    runs = brut[list(presentes)].rename(columns=presentes)

    for colonne in _NUMERIQUES:
        if colonne in runs:
            runs[colonne] = pd.to_numeric(runs[colonne], errors="coerce")
    if "seed" in runs:
        runs["seed"] = pd.to_numeric(runs["seed"], errors="coerce").astype("Int64")

    return runs


def historique_accuracy(run_id: str) -> pd.DataFrame:
    """La courbe de convergence d'un run : une ligne par round."""
    configurer_mlflow()
    client = mlflow.tracking.MlflowClient()
    mesures = client.get_metric_history(run_id, "test_accuracy")
    return pd.DataFrame(
        {"round": [m.step for m in mesures], "test_accuracy": [m.value for m in mesures]}
    ).sort_values("round")


def tableau_croise(runs: pd.DataFrame) -> pd.DataFrame:
    """Tableau croise methode x alpha, agrege sur les seeds. Livrable du sujet.

    `accuracy_ecart_type` mesure la dispersion ENTRE SEEDS (le bruit d'echantillonnage
    de l'experience) ; `stabilite_moyenne` mesure la dispersion ENTRE ROUNDS a
    l'interieur d'un run (la derive client). Ce sont deux choses differentes et il ne
    faut pas les confondre dans la discussion.
    """
    groupes = runs.groupby(["methode", "alpha"], dropna=False)
    table = groupes.agg(
        accuracy_moyenne=("final_accuracy", "mean"),
        accuracy_ecart_type=("final_accuracy", "std"),
        stabilite_moyenne=("stabilite", "mean"),
        rounds_medians=("rounds_to_target", "median"),
        nb_seeds=("final_accuracy", "count"),
    ).reset_index()
    return table.sort_values(["alpha", "methode"]).reset_index(drop=True)
