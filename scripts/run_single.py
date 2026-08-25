"""Lance UN run : une methode, un alpha, un mu, un seed.

Exemples :
    python scripts/run_single.py --methode centralise --seed 0
    python scripts/run_single.py --methode local --alpha 0.05 --seed 0
    python scripts/run_single.py --methode fedprox --alpha 0.1 --mu 0.01 --seed 0
"""
import argparse

from fl.config import charger_config
from fl.runner import executer


def analyser_arguments() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Un run de la grille d'ablation.")
    p.add_argument("--methode", required=True,
                   choices=["centralise", "local", "fedavg", "fedprox"])
    p.add_argument("--alpha", type=float, default=None)
    p.add_argument("--mu", type=float, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--rounds", type=int, default=None)
    p.add_argument("--phase", default="baseline",
                   help="tag MLflow : baseline | grid | mu_sweep")
    p.add_argument("--cible", type=float, default=None,
                   help="seuil d'accuracy pour rounds_to_target")
    return p.parse_args()


def main() -> None:
    args = analyser_arguments()
    surcharges = {
        cle: valeur
        for cle, valeur in vars(args).items()
        if valeur is not None and cle not in ("phase", "cible")
    }
    executer(charger_config(**surcharges), phase=args.phase, cible=args.cible)


if __name__ == "__main__":
    main()
