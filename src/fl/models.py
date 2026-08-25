"""Le modele entraine par tous les clients, et la conversion poids <-> ndarrays.

Flower transporte des listes de tableaux numpy, pas des objets PyTorch : ces deux
fonctions de conversion sont le pont entre les deux mondes.
"""
import numpy as np
import torch
from torch import nn


class PetitCNN(nn.Module):
    """CNN volontairement petit (~300k parametres) : la machine n'a pas de GPU,
    et le sujet porte sur l'algorithme federe, pas sur l'architecture."""

    def __init__(self, nb_classes: int = 10, canaux_entree: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(canaux_entree, 16, kernel_size=3)   # 28 -> 26
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3)              # 26 -> 24
        self.pool = nn.MaxPool2d(2)                                # 24 -> 12
        self.fc1 = nn.Linear(32 * 12 * 12, 64)
        self.fc2 = nn.Linear(64, nb_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = torch.relu(self.fc1(x))
        return self.fc2(x)


def obtenir_poids(modele: nn.Module) -> list[np.ndarray]:
    """Poids du modele sous la forme attendue par Flower.

    Le .copy() est indispensable : .numpy() renvoie une VUE partageant la memoire
    du tenseur. Sans copie, les tableaux retournes continueraient de changer a
    chaque pas de gradient — on ne photographierait pas les poids, on pointerait
    dessus. C'est ce qui rendait la distance au modele global systematiquement nulle.
    """
    return [
        tenseur.detach().cpu().numpy().copy()
        for tenseur in modele.state_dict().values()
    ]


def fixer_poids(modele: nn.Module, poids: list[np.ndarray]) -> None:
    """Ecrase les poids du modele avec ceux recus du serveur."""
    nouvel_etat = {
        nom: torch.tensor(valeur)
        for nom, valeur in zip(modele.state_dict().keys(), poids)
    }
    modele.load_state_dict(nouvel_etat, strict=True)
