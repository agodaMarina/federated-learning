"""Les deux bornes de reference du sujet.

- Centralise : toutes les donnees sur une machine. Borne SUPERIEURE.
- Local-seul : chaque client s'entraine seul, sans jamais communiquer. Borne INFERIEURE.

Sans ces deux bornes, un score de 95 % ne veut rien dire (cours, slide "Les quatre
points de reference"). L'ecart centralise - FedAvg mesure le COUT de la federation ;
l'ecart FedAvg - local mesure le GAIN de la collaboration.
"""
import numpy as np

from fl.datasets import chargeur, charger_mnist, etiquettes_de
from fl.models import PetitCNN
from fl.partition import partition_dirichlet
from fl.train import entrainer_localement, evaluer, fixer_graines
from fl.tracking import logger_round


def entrainer_centralise(cfg) -> list[float]:
    """Entraine sur tout MNIST pendant `cfg.rounds` epoques.

    Budget equivalent a `cfg.rounds` rounds federes : une epoque centralisee traite
    autant d'echantillons qu'un round federe (5 clients x 2 epoques x ~6000 images
    = 60 000 = 1 epoque MNIST). L'epoque joue donc le role du round sur les courbes.
    """
    fixer_graines(cfg.seed)
    train, test = charger_mnist(cfg.racine_donnees)

    donnees_train = chargeur(train, None, cfg.batch_size, melanger=True)
    donnees_test = chargeur(test, None, batch_size=512, melanger=False)

    modele = PetitCNN()
    accuracies: list[float] = []

    for epoque in range(1, cfg.rounds + 1):
        perte_train = entrainer_localement(
            modele, donnees_train, epoques=1, lr=cfg.lr, momentum=cfg.momentum
        )
        perte_test, accuracy = evaluer(modele, donnees_test)

        logger_round(epoque, test_accuracy=accuracy, test_loss=perte_test,
                     train_loss=perte_train)
        accuracies.append(accuracy)
        print(f"[centralise] epoque {epoque:>3}/{cfg.rounds}  accuracy={accuracy:.4f}",
              flush=True)

    return accuracies


def entrainer_local_seul(cfg) -> list[float]:
    """Chaque client s'entraine seul, sans aucune communication. Borne inferieure.

    Budget equitable : `epoques_par_round = fraction_fit x epoques_locales`, de sorte
    qu'apres `cfg.rounds` rounds equivalents, un client isole a effectue autant
    d'epoques locales qu'un client participant a la federation.

    Metrique reportee : moyenne NON PONDEREE de l'accuracy des clients sur le jeu de
    test global. L'ecart-type inter-clients est logge — a alpha faible, il explose,
    et c'est une information a part entiere.
    """
    fixer_graines(cfg.seed)
    train, test = charger_mnist(cfg.racine_donnees)
    donnees_test = chargeur(test, None, batch_size=512, melanger=False)

    indices_par_client = partition_dirichlet(
        etiquettes_de(train), cfg.nb_clients, cfg.alpha, cfg.seed
    )

    modeles = [PetitCNN() for _ in range(cfg.nb_clients)]
    chargeurs = [
        chargeur(train, indices, cfg.batch_size, melanger=True)
        for indices in indices_par_client
    ]

    epoques_par_round = max(1, int(cfg.fraction_fit * cfg.epoques_locales))
    accuracies_moyennes: list[float] = []

    for numero_round in range(1, cfg.rounds + 1):
        accuracies_du_round = []
        for modele, donnees_client in zip(modeles, chargeurs):
            entrainer_localement(
                modele, donnees_client, epoques=epoques_par_round,
                lr=cfg.lr, momentum=cfg.momentum,
            )
            _, accuracy = evaluer(modele, donnees_test)
            accuracies_du_round.append(accuracy)

        moyenne = float(np.mean(accuracies_du_round))
        ecart_type = float(np.std(accuracies_du_round))

        logger_round(
            numero_round,
            test_accuracy=moyenne,
            accuracy_ecart_type_clients=ecart_type,
            accuracy_meilleur_client=float(np.max(accuracies_du_round)),
            accuracy_pire_client=float(np.min(accuracies_du_round)),
        )
        accuracies_moyennes.append(moyenne)
        print(f"[local] round {numero_round:>3}/{cfg.rounds}  "
              f"accuracy={moyenne:.4f} (+/-{ecart_type:.4f})", flush=True)

    return accuracies_moyennes
