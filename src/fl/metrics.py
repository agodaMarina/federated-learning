"""Metriques de convergence ET de stabilite.

Le cours insiste : compter uniquement l'accuracy finale est un piege. Deux methodes
peuvent finir au meme score, l'une en 5 rounds et l'autre en 30 — et un round coute
de la bande passante a tous les clients.

Nos mesures a alpha=0.1 ont impose une seconde lecon : sur un plateau qui oscille
entre 0.9418 et 0.9727, l'accuracy du DERNIER round est une loterie. On reporte donc
la moyenne des derniers rounds, et surtout leur ecart-type — qui mesure directement
la derive client, c'est-a-dire ce que FedProx est cense attenuer.
"""
from math import sqrt

DERNIERS_PAR_DEFAUT = 5


def moyenne_glissante(valeurs: list[float], fenetre: int = 3) -> list[float]:
    """Lisse la courbe pour qu'un pic de bruit ne declenche pas "converge"."""
    if fenetre < 1:
        raise ValueError(f"fenetre doit valoir au moins 1, recu {fenetre}")
    if len(valeurs) < fenetre:
        return []
    return [
        sum(valeurs[debut : debut + fenetre]) / fenetre
        for debut in range(len(valeurs) - fenetre + 1)
    ]


def rounds_pour_cible(
    accuracies: list[float],
    cible: float,
    fenetre: int = 3,
) -> int | None:
    """Premier round ou la moyenne glissante atteint `cible`.

    `accuracies[i]` est l'accuracy mesuree apres le round i+1. Le round retourne est
    celui qui TERMINE la premiere fenetre dont la moyenne atteint la cible.
    Retourne None si la cible n'est jamais atteinte (affiche "> R" dans le tableau).
    """
    for indice, moyenne in enumerate(moyenne_glissante(accuracies, fenetre)):
        if moyenne >= cible:
            return indice + fenetre
    return None


def _derniers(valeurs: list[float], nombre: int) -> list[float]:
    """Les `nombre` dernieres valeurs, ou toute la liste si elle est plus courte."""
    if not valeurs:
        raise ValueError("Courbe vide : aucune accuracy a resumer.")
    return list(valeurs[-nombre:])


def accuracy_finale(
    accuracies: list[float],
    derniers: int = DERNIERS_PAR_DEFAUT,
) -> float:
    """Moyenne des derniers rounds — robuste au bruit du plateau."""
    fenetre = _derniers(accuracies, derniers)
    return sum(fenetre) / len(fenetre)


def stabilite(
    accuracies: list[float],
    derniers: int = DERNIERS_PAR_DEFAUT,
) -> float:
    """Ecart-type (de population) des derniers rounds.

    Petite valeur = plateau calme, le modele global ne depend plus de QUELS clients
    ont ete tires. Grande valeur = derive client : chaque round tire le modele dans
    une direction differente. C'est l'effet que FedProx doit reduire a alpha faible.
    """
    fenetre = _derniers(accuracies, derniers)
    moyenne = sum(fenetre) / len(fenetre)
    variance = sum((valeur - moyenne) ** 2 for valeur in fenetre) / len(fenetre)
    return sqrt(variance)
