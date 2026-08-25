"""Le serveur : il orchestre les rounds et evalue le modele global.

L'evaluation est faite ICI, cote serveur, sur le jeu de test global — jamais chez les
clients. Toutes les methodes du projet sont donc jugees sur les memes 10 000 images.

API relevee a la tache 1 sur flwr 1.34.0 :
  run_simulation(server_app, client_app, num_supernodes, backend_name='ray',
                 backend_config=None, ...)
  flwr.server.ServerApp is flwr.serverapp.ServerApp  ->  True
"""
from flwr.common import ndarrays_to_parameters
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.simulation import run_simulation

from fl.client_app import construire_client_app
from fl.datasets import chargeur, charger_mnist, etiquettes_de
from fl.models import PetitCNN, fixer_poids, obtenir_poids
from fl.partition import partition_dirichlet
from fl.strategies import StrategieFederee
from fl.tracking import logger_round
from fl.train import evaluer, fixer_graines

def _fonction_evaluation(cfg, accuracies_collectees: list[float]):
    """Evalue le modele global apres chaque round et logge dans MLflow."""
    _, test = charger_mnist(cfg.racine_donnees)
    donnees_test = chargeur(test, None, batch_size=256, melanger=False)
    modele = PetitCNN()

    def evaluer_globalement(server_round: int, parameters, config):
        if server_round == 0:
            return None  # modele initial, pas encore un round

        fixer_poids(modele, parameters)
        perte, accuracy = evaluer(modele, donnees_test)

        logger_round(server_round, test_accuracy=accuracy, test_loss=perte)
        accuracies_collectees.append(accuracy)
        print(f"[{cfg.methode}] round {server_round:>3}/{cfg.rounds}  accuracy={accuracy:.4f}",
              flush=True)
        return perte, {"test_accuracy": accuracy}

    return evaluer_globalement

def construire_server_app(cfg, accuracies_collectees: list[float]) -> ServerApp:
    """Fabrique la ServerApp : strategie + nombre de rounds."""
    fixer_graines(cfg.seed)
    poids_initiaux = ndarrays_to_parameters(obtenir_poids(PetitCNN()))

    def server_fn(context) -> ServerAppComponents:
        strategie = StrategieFederee(
            mu=cfg.mu,
            epoques_locales=cfg.epoques_locales,
            fraction_fit=cfg.fraction_fit,
            fraction_evaluate=0.0,           # l'evaluation est centralisee cote serveur
            min_fit_clients=cfg.clients_par_round,
            min_available_clients=cfg.nb_clients,
            initial_parameters=poids_initiaux,
            evaluate_fn=_fonction_evaluation(cfg, accuracies_collectees),
        )
        return ServerAppComponents(
            strategy=strategie, config=ServerConfig(num_rounds=cfg.rounds)
        )

    return ServerApp(server_fn=server_fn)

def lancer_federe(cfg) -> list[float]:
    """Prepare la partition, lance la simulation, retourne l'accuracy par round."""
    fixer_graines(cfg.seed)
    train, _ = charger_mnist(cfg.racine_donnees)
    indices_par_client = partition_dirichlet(
        etiquettes_de(train), cfg.nb_clients, cfg.alpha, cfg.seed
    )

    accuracies: list[float] = []
    run_simulation(
        server_app=construire_server_app(cfg, accuracies),
        client_app=construire_client_app(cfg, indices_par_client),
        num_supernodes=cfg.nb_clients,
        backend_config={
            # 4 cpus par client sur 12 declares => au plus 3 clients simultanes.
            "client_resources": {"num_cpus": 4, "num_gpus": 0.0},
            # init_args est transmis a ray.init() (verifie dans RayBackend.__init__).
            "init_args": {
                "num_cpus": 12,
                # Sans cela Ray se reserve 30 % de la RAM du noeud (9.6 Go observes).
                "object_store_memory": 256 * 1024 * 1024,
                "include_dashboard": False,
            },
        },
    )
    return accuracies
