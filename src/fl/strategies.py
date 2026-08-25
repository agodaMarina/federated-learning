"""* L'agregation cote serveur, ecrite a la main.

    w_{t+1} = somme_k (n_k / n) * w^k_t

Une seule classe de strategie sert FedAvg ET FedProx : la seule difference est la
valeur de `mu` envoyee aux clients dans la config du round. mu = 0 => FedAvg exact.
C'est litteralement ce que dit le cours : "FedProx = FedAvg + un terme proximal".
"""
import numpy as np
from flwr.common import (
    FitIns,
    Parameters,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server.strategy import FedAvg


def moyenne_ponderee(
    poids_et_tailles: list[tuple[list[np.ndarray], int]],
) -> list[np.ndarray]:
    """Moyenne des poids clients, ponderee par le nombre d'echantillons n_k.

    `poids_et_tailles` : liste de (poids du client, nombre d'echantillons du client).
    Un client qui possede plus de donnees pese davantage dans le modele global.
    """
    if not poids_et_tailles:
        raise ValueError("Agregation impossible : aucun client n'a repondu.")

    n_total = sum(taille for _, taille in poids_et_tailles)
    if n_total == 0:
        raise ValueError("Agregation impossible : aucun client n'a d'echantillons.")

    premiers_poids = poids_et_tailles[0][0]
    agrege = [np.zeros_like(couche, dtype=np.float64) for couche in premiers_poids]

    for poids, taille in poids_et_tailles:
        facteur = taille / n_total
        for indice, couche in enumerate(poids):
            agrege[indice] += couche * facteur

    return [couche.astype(np.float32) for couche in agrege]


class StrategieFederee(FedAvg):
    """FedAvg et FedProx dans une seule strategie, distingues par `mu`."""

    def __init__(self, *, mu: float = 0.0, epoques_locales: int = 1, **kwargs):
        super().__init__(**kwargs)
        self.mu = mu
        self.epoques_locales = epoques_locales

    def configure_fit(self, server_round: int, parameters: Parameters, client_manager):
        """Envoie le modele global ET les instructions du round a chaque client tire."""
        clients_selectionnes = super().configure_fit(server_round, parameters, client_manager)

        instructions = {
            "mu": self.mu,
            "epoques_locales": self.epoques_locales,
            "round": server_round,
        }
        return [
            (client, FitIns(fit_ins.parameters, {**fit_ins.config, **instructions}))
            for client, fit_ins in clients_selectionnes
        ]

    def aggregate_fit(self, server_round: int, results, failures):
        """Agregation ponderee ecrite a la main (et non heritee de Flower).

        Un round incomplet est REFUSE : agreger 2 clients sur 5 et presenter le
        resultat comme du FedAvg fausserait toute la comparaison de l'etude.
        Mieux vaut un run qui s'arrete qu'un chiffre trompeur.
        """
        if failures:
            raise RuntimeError(
                f"Round {server_round} : {len(failures)} client(s) en echec sur "
                f"{len(results) + len(failures)} tires. Le run est interrompu car "
                f"agreger un round incomplet invaliderait la comparaison. "
                f"Premier echec : {failures[0]!r}"[:800]
            )
        if not results:
            return None, {}

        poids_et_tailles = [
            (parameters_to_ndarrays(reponse.parameters), reponse.num_examples)
            for _, reponse in results
        ]
        poids_globaux = moyenne_ponderee(poids_et_tailles)

        metriques = {
            "nb_clients_agreges": len(results),
            "nb_echantillons": sum(taille for _, taille in poids_et_tailles),
            "nb_echecs": len(failures),
        }
        return ndarrays_to_parameters(poids_globaux), metriques
