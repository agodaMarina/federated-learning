"""Lance UN run : une methode, un alpha, un mu, un seed.

Exemples :
    python scripts/run_single.py --methode centralise --seed 0
    python scripts/run_single.py --methode fedavg --alpha 0.1 --seed 0
"""
import argparse

from fl.baselines import entrainer_centralise
from fl.config import charger_config
from fl.server_app import lancer_federe
from fl.tracking import logger_final, run_mlflow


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
    return p.parse_args()


def main() -> None:
    args = analyser_arguments()
    surcharges = {
        cle: valeur
        for cle, valeur in vars(args).items()
        if valeur is not None and cle != "phase"
    }
    cfg = charger_config(**surcharges)

    with run_mlflow(cfg, phase=args.phase):
        if cfg.methode == "centralise":
            entrainer_centralise(cfg)
        elif cfg.methode in ("fedavg", "fedprox"):
            accuracies = lancer_federe(cfg)
            logger_final(final_accuracy=accuracies[-1])
        else:
            raise NotImplementedError(
                f"La methode {cfg.methode!r} arrive a une tache ulterieure du plan."
            )


if __name__ == "__main__":
    main()
