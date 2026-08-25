"""Grille d'ablation complete.

Chaque run est lance dans un SOUS-PROCESSUS isole : Ray supporte mal d'etre
initialise plusieurs fois dans un meme processus, et un run qui echoue ne doit pas
emporter les 40 suivants. Les resultats sont relus depuis MLflow.

Trois phases, dans cet ordre :
  1. bornes   : centralise (3 seeds) -> fixe la cible de convergence
  2. mu_sweep : FedProx a alpha=0.05 pour chaque mu candidat
  3. grid     : local / fedavg / fedprox pour chaque alpha

Usage :
    python scripts/run_grid.py                                  # tout
    python scripts/run_grid.py --phases bornes
    python scripts/run_grid.py --phases grid --cible 0.94 --mu 0.01
    python scripts/run_grid.py --refaire                        # ignore le cache
"""
import argparse
import subprocess
import sys
import time

from fl.config import charger_config
from fl.runner import metrique_du_run, noms_des_runs_termines

ALPHAS = [0.05, 0.1, 0.5, 1.0, 10.0]
MUS = [0.001, 0.01, 0.1, 1.0]
SEEDS = [0, 1, 2]
SEEDS_LOCAL = [0]          # borne inferieure : l'ecart-type INTER-CLIENTS informe plus
ALPHA_BALAYAGE_MU = 0.05   # on regle mu la ou l'heterogeneite est la plus severe
PROPORTION_CIBLE = 0.95

# Un run est reutilisable seulement s il a tourne sur le meme nombre de
# rounds : le nom ne suffit pas a identifier une configuration.
ROUNDS_ATTENDUS = charger_config().rounds

_deja_faits: set[str] = set()
_refaire = False


def lancer(methode, *, alpha=None, mu=None, seed=0, phase, cible=None) -> str:
    """Lance un run dans un sous-processus. Retourne le nom du run MLflow."""
    surcharges = {"methode": methode, "seed": seed}
    if alpha is not None:
        surcharges["alpha"] = alpha
    if mu is not None:
        surcharges["mu"] = mu
    nom = charger_config(**surcharges).nom_du_run()

    if not _refaire and nom in _deja_faits:
        print(f"--- {nom} : deja termine, ignore")
        return nom

    commande = [sys.executable, "scripts/run_single.py",
                "--methode", methode, "--seed", str(seed), "--phase", phase]
    if alpha is not None:
        commande += ["--alpha", str(alpha)]
    if mu is not None:
        commande += ["--mu", str(mu)]
    if cible is not None:
        commande += ["--cible", str(cible)]

    print(f"\n=== {nom} ===", flush=True)
    debut = time.time()
    resultat = subprocess.run(commande)
    duree = time.time() - debut

    if resultat.returncode != 0:
        print(f"!!! {nom} a ECHOUE (code {resultat.returncode}) apres {duree:.0f}s")
    else:
        print(f"--- {nom} termine en {duree:.0f}s")
    return nom


def phase_bornes() -> float:
    """Entraine le centralise et en deduit la cible de convergence."""
    finales = []
    for seed in SEEDS:
        nom = lancer("centralise", seed=seed, phase="baseline")
        valeur = metrique_du_run(nom, rounds=ROUNDS_ATTENDUS)
        if valeur is not None:
            finales.append(valeur)

    if not finales:
        raise SystemExit("Aucun run centralise n'a abouti : impossible de fixer la cible.")

    moyenne = sum(finales) / len(finales)
    cible = PROPORTION_CIBLE * moyenne
    print(f"\n>>> Accuracy centralisee moyenne = {moyenne:.4f}")
    print(f">>> Cible de convergence (95 %)  = {cible:.4f}\n")
    return cible


def phase_balayage_mu(cible: float) -> float:
    """Cherche le meilleur mu la ou l'heterogeneite est la plus severe."""
    resultats = {}
    for mu in MUS:
        nom = lancer("fedprox", alpha=ALPHA_BALAYAGE_MU, mu=mu, seed=SEEDS[0],
                     phase="mu_sweep", cible=cible)
        valeur = metrique_du_run(nom, rounds=ROUNDS_ATTENDUS)
        if valeur is not None:
            resultats[mu] = valeur
            print(f">>> mu={mu:<8} accuracy finale = {valeur:.4f}")

    if not resultats:
        raise SystemExit("Aucun run du balayage mu n'a abouti.")

    meilleur = max(resultats, key=resultats.get)
    print(f"\n>>> mu retenu pour la grille : {meilleur}\n")
    return meilleur


def phase_grille(cible: float, mu_retenu: float) -> None:
    """Le produit cartesien du sujet : alpha x methode x seed."""
    for alpha in ALPHAS:
        for seed in SEEDS_LOCAL:
            lancer("local", alpha=alpha, seed=seed, phase="grid", cible=cible)
        for seed in SEEDS:
            lancer("fedavg", alpha=alpha, mu=0.0, seed=seed, phase="grid", cible=cible)
            lancer("fedprox", alpha=alpha, mu=mu_retenu, seed=seed,
                   phase="grid", cible=cible)


def main() -> None:
    global _deja_faits, _refaire

    p = argparse.ArgumentParser(description="Grille d'ablation complete.")
    p.add_argument("--phases", nargs="+", default=["bornes", "mu_sweep", "grid"],
                   choices=["bornes", "mu_sweep", "grid"])
    p.add_argument("--cible", type=float, default=None,
                   help="reutiliser une cible connue au lieu de relancer le centralise")
    p.add_argument("--mu", type=float, default=None,
                   help="reutiliser un mu retenu au lieu de relancer le balayage")
    p.add_argument("--refaire", action="store_true",
                   help="relancer meme les runs deja termines")
    args = p.parse_args()

    _refaire = args.refaire
    _deja_faits = set() if _refaire else noms_des_runs_termines(ROUNDS_ATTENDUS)
    print(f"{len(_deja_faits)} run(s) deja termine(s) sur {ROUNDS_ATTENDUS} rounds.\n")

    depart = time.time()

    cible = args.cible
    if "bornes" in args.phases:
        cible = phase_bornes()
    if cible is None:
        raise SystemExit("Aucune cible : lancez la phase 'bornes' ou passez --cible.")

    mu_retenu = args.mu
    if "mu_sweep" in args.phases:
        mu_retenu = phase_balayage_mu(cible)

    if "grid" in args.phases:
        if mu_retenu is None:
            raise SystemExit("Aucun mu : lancez la phase 'mu_sweep' ou passez --mu.")
        phase_grille(cible, mu_retenu)

    print(f"\n>>> Grille terminee en {(time.time() - depart) / 60:.0f} minutes.")
    print(f">>> cible={cible:.4f}  mu={mu_retenu}")


if __name__ == "__main__":
    main()
