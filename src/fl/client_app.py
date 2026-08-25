"""Le client federe : il recoit w_t, entraine sur SA partition, renvoie w^k.

Aucune donnee brute ne quitte le client — seuls des poids circulent. C'est
l'inversion de flux decrite au debut du cours.
"""
from flwr.client import ClientApp, NumPyClient
from flwr.common import Context

from fl.datasets import chargeur, charger_mnist
from fl.models import PetitCNN, fixer_poids, obtenir_poids
from fl.train import entrainer_localement

class ClientFedere(NumPyClient):
    def __init__(self, cfg, indices):
        self.cfg = cfg
        self.indices = indices
        self.modele = PetitCNN()

        train, _ = charger_mnist(cfg.racine_donnees)
        self.donnees = chargeur(train, indices, cfg.batch_size, melanger=True)

    def fit(self, parameters, config):
        """1) recevoir le modele global, 2) entrainer localement, 3) le renvoyer."""
        fixer_poids(self.modele, parameters)

        perte = entrainer_localement(
            self.modele,
            self.donnees,
            epoques=int(config["epoques_locales"]),
            lr=self.cfg.lr,
            momentum=self.cfg.momentum,
            mu=float(config["mu"]),   # envoye par la strategie (0.0 => FedAvg)
        )
        # Le nombre d'echantillons est ce qui pondere ce client dans l'agregation.
        return obtenir_poids(self.modele), len(self.indices), {"perte_locale": perte}

def construire_client_app(cfg, indices_par_client) -> ClientApp:
    """Fabrique la ClientApp Flower ; chaque noeud simule recoit sa propre partition."""

    def client_fn(context: Context):
        identifiant = int(context.node_config["partition-id"])
        return ClientFedere(cfg, indices_par_client[identifiant]).to_client()

    return ClientApp(client_fn=client_fn)
