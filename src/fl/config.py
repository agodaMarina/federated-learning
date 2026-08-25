"""Configuration du projet : une dataclass alimentee par conf/default.yaml.

Un seul endroit contient les hyperparametres ; tout le reste du code les recoit.
"""
from dataclasses import dataclass, fields
from pathlib import Path

import yaml

METHODES_VALIDES = {"fedavg", "fedprox", "centralise", "local"}


@dataclass(frozen=True)
class Config:
    dataset: str
    racine_donnees: str
    nb_clients: int
    fraction_fit: float
    rounds: int
    epoques_locales: int
    batch_size: int
    lr: float
    momentum: float
    alpha: float
    mu: float
    seed: int
    methode: str

    @property
    def clients_par_round(self) -> int:
        """Nombre de clients tires a chaque round (au moins 1)."""
        return max(1, int(round(self.nb_clients * self.fraction_fit)))

    def nom_du_run(self) -> str:
        """Nom lisible et unique, tel qu'il apparaitra dans MLflow."""
        if self.methode == "fedprox":
            return f"fedprox_alpha{self.alpha}_mu{self.mu}_seed{self.seed}"
        if self.methode == "centralise":
            return f"centralise_seed{self.seed}"
        return f"{self.methode}_alpha{self.alpha}_seed{self.seed}"


def charger_config(chemin: str = "conf/default.yaml", **surcharges) -> Config:
    """Lit le YAML, applique les surcharges, valide."""
    brut = yaml.safe_load(Path(chemin).read_text(encoding="utf-8"))
    brut.update(surcharges)

    attendus = {f.name for f in fields(Config)}
    inconnus = set(brut) - attendus
    if inconnus:
        raise ValueError(f"Cles de configuration inconnues : {sorted(inconnus)}")

    cfg = Config(**brut)
    if cfg.methode not in METHODES_VALIDES:
        raise ValueError(
            f"methode inconnue : {cfg.methode!r} (attendu parmi {sorted(METHODES_VALIDES)})"
        )
    if not 0.0 < cfg.fraction_fit <= 1.0:
        raise ValueError(f"fraction_fit doit etre dans ]0, 1], recu {cfg.fraction_fit}")
    if cfg.mu < 0.0:
        raise ValueError(f"mu doit etre positif ou nul, recu {cfg.mu}")
    return cfg
