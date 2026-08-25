"""* Partition de Dirichlet : le mecanisme qui fabrique l'heterogeneite non-IID.

Pour chaque classe c, on tire des proportions p ~ Dirichlet(alpha * 1_K) sur les K
clients, puis on repartit les images de la classe c selon ces proportions.

    alpha -> 0    : chaque classe part presque entierement chez un seul client
                    (cas tres non-IID : un client ne voit presque qu'une classe)
    alpha -> +inf : chaque classe est repartie a parts egales (cas IID)

C'est exactement le mecanisme decrit dans le cours (seance 7, slide "Visualiser
l'heterogeneite : le parametre alpha").
"""
import numpy as np

_MAX_TENTATIVES = 100


def partition_dirichlet(
    etiquettes: np.ndarray,
    nb_clients: int,
    alpha: float,
    seed: int,
    taille_min: int = 10,
) -> list[np.ndarray]:
    """Repartit les indices de `etiquettes` entre `nb_clients` clients.

    Retourne une liste de `nb_clients` tableaux d'indices tries, dont l'union est
    exactement l'ensemble des indices et dont les intersections sont vides.

    `taille_min` evite les clients vides (un client sans donnees ferait planter
    l'entrainement) : on retire le tirage tant qu'un client est trop petit.
    """
    if alpha <= 0:
        raise ValueError(f"alpha doit etre strictement positif, recu {alpha}")
    if nb_clients < 1:
        raise ValueError(f"nb_clients doit valoir au moins 1, recu {nb_clients}")

    generateur = np.random.default_rng(seed)
    classes = np.unique(etiquettes)

    for _ in range(_MAX_TENTATIVES):
        indices_par_client: list[list[int]] = [[] for _ in range(nb_clients)]

        for classe in classes:
            indices_classe = np.where(etiquettes == classe)[0]
            generateur.shuffle(indices_classe)

            # Le coeur du mecanisme : une repartition aleatoire, une par classe.
            proportions = generateur.dirichlet(np.repeat(alpha, nb_clients))

            # On convertit les proportions en points de coupure dans le tableau trie.
            coupures = (np.cumsum(proportions) * len(indices_classe)).astype(int)[:-1]
            for client, morceau in enumerate(np.split(indices_classe, coupures)):
                indices_par_client[client].extend(morceau.tolist())

        if min(len(part) for part in indices_par_client) >= taille_min:
            break
    else:
        raise ValueError(
            f"Impossible d'obtenir {taille_min} echantillons par client apres "
            f"{_MAX_TENTATIVES} tirages avec alpha={alpha} et nb_clients={nb_clients}. "
            "Augmentez alpha, reduisez nb_clients, ou baissez taille_min."
        )

    return [np.array(sorted(part), dtype=np.int64) for part in indices_par_client]
