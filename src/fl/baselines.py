"""Les deux bornes de reference du sujet.

- Centralise : toutes les donnees sur une machine. Borne superieure : aucune methode
  federee ne devrait la depasser.
- Local-seul : chaque client s'entraine dans son coin, sans jamais communiquer.
  Borne inferieure : c'est ce qu'on obtient sans federation. (Tache 11.)

Sans ces deux bornes, un score de 85 % ne veut rien dire (cours, slide "Les quatre
points de reference").
"""
from fl.datasets import chargeur, charger_mnist
from fl.models import PetitCNN
from fl.train import entrainer_localement, evaluer, fixer_graines
from fl.tracking import logger_final, logger_round


def entrainer_centralise(cfg) -> list[float]:
    """Entraine sur tout MNIST pendant `cfg.rounds` epoques.

    Budget equivalent a `cfg.rounds` rounds federes : une epoque centralisee traite
    autant d'echantillons qu'un round federe. L'epoque joue donc le role du round
    sur les courbes de convergence.
    """
    fixer_graines(cfg.seed)
    train, test = charger_mnist(cfg.racine_donnees)

    donnees_train = chargeur(train, None, cfg.batch_size, melanger=True)
    donnees_test = chargeur(test, None, batch_size=256, melanger=False)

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
        print(f"[centralise] epoque {epoque:>3}/{cfg.rounds}  accuracy={accuracy:.4f}")

    logger_final(final_accuracy=accuracies[-1])
    return accuracies
