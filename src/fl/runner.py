"""Point d'entree unique d'un run : ouvre le run MLflow, dispatche, logge le bilan.

`run_single.py` et `run_grid.py` passent tous deux par ici — il n'y a donc qu'UN seul
chemin de code, et la grille ne peut pas diverger silencieusement des runs manuels.
"""
import mlflow

from fl.baselines import entrainer_centralise, entrainer_local_seul
from fl.datasets import charger_mnist, etiquettes_de
from fl.metrics import accuracy_finale, rounds_pour_cible, stabilite
from fl.partition import partition_dirichlet
from fl.server_app import lancer_federe
from fl.tracking import EXPERIENCE, configurer_mlflow, logger_figure, logger_final, run_mlflow
from fl.viz import figure_heatmap, matrice_clients_classes


def _logger_la_partition(cfg) -> None:
    """Attache au run la heatmap de SA partition : le run est auto-documente."""
    train, _ = charger_mnist(cfg.racine_donnees)
    etiquettes = etiquettes_de(train)
    indices = partition_dirichlet(etiquettes, cfg.nb_clients, cfg.alpha, cfg.seed)
    matrice = matrice_clients_classes(indices, etiquettes)
    logger_figure(figure_heatmap(matrice, cfg.alpha), "partition.png")


def noms_des_runs_termines(rounds: int) -> set[str]:
    """Noms des runs termines AVEC le bon nombre de rounds.

    Filtrer sur le nom seul serait faux : les runs exploratoires portent les memes
    noms mais ont tourne sur 3, 5 ou 15 rounds. Les reutiliser melangerait des
    courbes de longueurs differentes dans le meme tableau comparatif.
    """
    configurer_mlflow()
    table = mlflow.search_runs(
        experiment_names=[EXPERIENCE],
        filter_string=(
            f"attributes.status = 'FINISHED' and params.rounds = '{rounds}'"
        ),
    )
    if table.empty or "tags.mlflow.runName" not in table:
        return set()
    return set(table["tags.mlflow.runName"].dropna())


def metrique_du_run(
    nom_run: str,
    nom_metrique: str = "final_accuracy",
    rounds: int | None = None,
) -> float | None:
    """Relit une metrique depuis MLflow — la source de verite du projet.

    Sert a `run_grid.py`, qui lance chaque run dans un SOUS-PROCESSUS isole (Ray
    supporte mal d'etre initialise plusieurs fois dans le meme processus) et ne peut
    donc pas recuperer la valeur de retour directement.
    """
    configurer_mlflow()
    filtre = f"attributes.status = 'FINISHED' and tags.mlflow.runName = '{nom_run}'"
    if rounds is not None:
        filtre += f" and params.rounds = '{rounds}'"
    table = mlflow.search_runs(
        experiment_names=[EXPERIENCE],
        filter_string=filtre,
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    colonne = f"metrics.{nom_metrique}"
    if table.empty or colonne not in table:
        return None
    valeur = table.iloc[0][colonne]
    return None if valeur != valeur else float(valeur)   # NaN => None


def executer(cfg, phase: str, cible: float | None = None) -> list[float]:
    """Execute une configuration complete et retourne l'accuracy par round."""
    with run_mlflow(cfg, phase=phase):
        if cfg.methode != "centralise":
            _logger_la_partition(cfg)

        if cfg.methode == "centralise":
            accuracies = entrainer_centralise(cfg)
        elif cfg.methode == "local":
            accuracies = entrainer_local_seul(cfg)
        else:
            accuracies = lancer_federe(cfg)

        bilan = {
            # Moyenne des 5 derniers rounds : le dernier round seul est une loterie
            # quand le plateau oscille (mesure a alpha=0.1).
            "final_accuracy": accuracy_finale(accuracies),
            "accuracy_dernier_round": accuracies[-1],
            "stabilite": stabilite(accuracies),
        }
        if cible is not None:
            bilan["rounds_to_target"] = rounds_pour_cible(accuracies, cible)
        logger_final(**bilan)

    return accuracies
