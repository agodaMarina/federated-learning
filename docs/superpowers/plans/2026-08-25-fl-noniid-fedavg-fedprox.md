# FedAvg vs FedProx sur données non-IID — Plan d'implémentation

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Construire, dans Docker, une simulation Flower comparant FedAvg et FedProx sur MNIST partitionné non-IID par Dirichlet(α), encadrée par les bornes centralisé/local-seul, suivie dans MLflow et présentée dans un dashboard Streamlit.

**Architecture:** Une image Docker unique sert trois services (`mlflow`, `dashboard`, `trainer`). Le code Python est découpé en modules courts à responsabilité unique sous `src/fl/`. Les trois mécanismes du cours — partition de Dirichlet, agrégation pondérée, terme proximal — sont écrits à la main et testés unitairement ; Flower n'assure que l'orchestration. MLflow est la source de vérité unique des résultats.

**Tech Stack:** Python 3.12, PyTorch CPU-only, Flower (simulation, moteur Ray), MLflow (file store), Streamlit, matplotlib, pandas, pytest, Docker Compose.

**Spec:** `docs/superpowers/specs/2026-08-25-fl-noniid-fedavg-fedprox-design.md`

## Global Constraints

- **Contrainte pédagogique de premier ordre :** chaque étape doit être comprise avant la suivante. Modules courts, commentaires en français, noms de fonctions en français. Rien de central n'est délégué au framework.
- **Tout s'exécute dans Docker.** Aucune commande n'est lancée sur l'hôte hormis `docker compose ...` et `git`. L'hôte n'a ni `torch` ni `flwr`.
- **PyTorch CPU-only** : installé via `--index-url https://download.pytorch.org/whl/cpu`. Jamais de wheel CUDA.
- **MLflow en file store**, chemin **`/mlruns`** identique dans tous les conteneurs (les URI d'artefacts MLflow sont absolus ; un chemin divergent casse la portabilité chez le prof).
- **Aucune version devinée.** Les versions de `flwr`, `torch`, `mlflow` sont résolues réellement dans le conteneur à la Tâche 1, puis figées dans `requirements.txt`.
- **Source de vérité unique :** MLflow. Pas de `results/*.json` en parallèle.
- **Équité du budget de calcul :** FedAvg et FedProx partagent `R=50`, `fraction_fit=0.5`, `E=2`, lr, et le même seed (donc les mêmes clients tirés aux mêmes rounds). Seul `mu` diffère. 1 round fédéré ≡ 1 époque centralisée en volume d'échantillons.
- **Hyperparamètres de référence :** 10 clients, `fraction_fit` 0.5, 50 rounds, 2 époques locales, batch 32, SGD lr 0.01 momentum 0.9, α ∈ {0.1, 0.5, 1.0, 10.0}, μ ∈ {0.001, 0.01, 0.1, 1.0} (balayage à α=0.1), seeds {0, 1, 2}.
- **`rounds_to_target`** = premier round où la moyenne glissante sur 3 rounds de `test_accuracy` atteint 95 % de l'accuracy finale du centralisé. Non atteint → `None` (affiché `> R`).
- **RAM contrainte (~4 Go libres)** : `client_resources` Ray plafonné, `shm_size` fixé dans compose.
- **Commits fréquents**, un par tâche minimum, messages en français.

## Structure des fichiers

| Fichier | Responsabilité |
|---|---|
| `Dockerfile` | image unique : Python 3.12 + torch CPU + deps + MNIST baké |
| `docker-compose.yml` | services `mlflow`, `dashboard`, `trainer` (profil `train`) |
| `requirements.txt` | dépendances figées après résolution réelle |
| `conf/default.yaml` | tous les hyperparamètres, un seul endroit |
| `src/fl/config.py` | chargement + validation de la config (dataclass) |
| `src/fl/datasets.py` | MNIST : chargement, étiquettes, sous-ensembles |
| `src/fl/partition.py` | ★ partition de Dirichlet(α) par classe |
| `src/fl/viz.py` | matrice clients × classes + heatmap PNG |
| `src/fl/models.py` | petit CNN + conversion poids ↔ ndarrays |
| `src/fl/train.py` | ★ entraînement local (+ terme proximal) et évaluation |
| `src/fl/tracking.py` | wrapper MLflow (run, params, métriques par round, artefacts) |
| `src/fl/strategies.py` | ★ moyenne pondérée + stratégie Flower FedAvg/FedProx |
| `src/fl/client_app.py` | `ClientApp` Flower |
| `src/fl/server_app.py` | `ServerApp` Flower + évaluation globale |
| `src/fl/baselines.py` | centralisé (borne sup) et local-seul (borne inf) |
| `src/fl/metrics.py` | `rounds_to_target`, moyenne glissante |
| `scripts/run_single.py` | un run = une config |
| `scripts/run_grid.py` | grille d'ablation complète |
| `scripts/export_table.py` | MLflow → tableau croisé CSV/Markdown |
| `dashboard/app.py` | Streamlit, 4 vues |
| `tests/` | pytest sur partition, agrégation, terme proximal, métriques |
| `README.md` | démarrage en une commande pour le prof |

---

### Task 1: Socle Docker et serveur MLflow

**Files:**
- Create: `Dockerfile`, `docker-compose.yml`, `.dockerignore`, `requirements.txt`, `src/fl/__init__.py`, `dashboard/app.py`, `tests/test_environnement.py`

**Interfaces:**
- Consumes: rien.
- Produces: une image nommée par compose, trois services, `MLFLOW_TRACKING_URI=http://mlflow:5000` disponible dans `trainer` et `dashboard`, `PYTHONPATH=/app/src`, MNIST présent dans `/data`.

- [ ] **Step 1: Écrire `requirements.txt` sans versions figées**

```
flwr[simulation]
mlflow
streamlit
matplotlib
pandas
numpy
pyyaml
pytest
```

(Versions résolues réellement au Step 9, puis figées : `flwr==1.34.0`, `mlflow==3.15.1`,
`streamlit==1.62.0`, `matplotlib==3.11.1`, `pandas==2.3.3`, `numpy==2.5.2`,
`PyYAML==6.0.3`, `pytest==9.1.1`, `torch==2.13.0+cpu`, `torchvision==0.28.0+cpu`.)

- [ ] **Step 2: Écrire le `Dockerfile`**

```dockerfile
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/src

WORKDIR /app

RUN apt-get update \
 && apt-get install -y --no-install-recommends curl \
 && rm -rf /var/lib/apt/lists/*

# PyTorch CPU-only : l'index dédié évite ~2,5 Go de wheels CUDA inutiles.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch torchvision

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# MNIST est téléchargé au build : `docker compose up` fonctionne ensuite sans réseau.
RUN python -c "from torchvision import datasets; \
datasets.MNIST(root='/data', train=True, download=True); \
datasets.MNIST(root='/data', train=False, download=True)"

COPY . .
```

- [ ] **Step 3: Écrire `.dockerignore`**

```
.git
mlruns
__pycache__
*.pyc
.pytest_cache
docs
```

- [ ] **Step 4: Écrire `docker-compose.yml`**

Créer d'abord `.env` (lu automatiquement par Compose) pour que les conteneurs
n'écrivent pas en `root` dans les dossiers montés :

```bash
printf 'HOST_UID=%s\nHOST_GID=%s\n' "$(id -u)" "$(id -g)" > .env
echo ".env" >> .gitignore
mkdir -p mlruns/artifacts
```

```yaml
services:
  mlflow:
    build: .
    image: fl-noniid:latest
    # ":-0" = repli sur root si .env est absent (cas du prof qui clone le depot).
    user: "${HOST_UID:-0}:${HOST_GID:-0}"
    environment:
      HOME: /tmp
    # MLflow 3.15 refuse le file store ("maintenance mode") : backend SQLite.
    # Quatre slashes = chemin absolu /mlruns/mlflow.db.
    command: >
      mlflow server --host 0.0.0.0 --port 5000
      --backend-store-uri sqlite:////mlruns/mlflow.db
      --default-artifact-root file:///mlruns/artifacts
      --allowed-hosts mlflow:5000,mlflow,localhost,localhost:5000,127.0.0.1,127.0.0.1:5000
    ports:
      - "5000:5000"
    volumes:
      - ./mlruns:/mlruns

  dashboard:
    build: .
    image: fl-noniid:latest
    user: "${HOST_UID:-0}:${HOST_GID:-0}"
    command: streamlit run dashboard/app.py --server.port 8501 --server.address 0.0.0.0
    ports:
      # 8501 est occupe par un autre projet sur la machine de developpement.
      - "8502:8501"
    environment:
      MLFLOW_TRACKING_URI: http://mlflow:5000
      HOME: /tmp
      MPLCONFIGDIR: /tmp/matplotlib
      GIT_PYTHON_REFRESH: quiet
      USER: marina
    depends_on:
      - mlflow
    volumes:
      - ./:/app
      - ./mlruns:/mlruns

  trainer:
    build: .
    image: fl-noniid:latest
    profiles: ["train"]
    user: "${HOST_UID:-0}:${HOST_GID:-0}"
    environment:
      MLFLOW_TRACKING_URI: http://mlflow:5000
      HOME: /tmp
      MPLCONFIGDIR: /tmp/matplotlib
      GIT_PYTHON_REFRESH: quiet
      USER: marina
    depends_on:
      - mlflow
    volumes:
      - ./:/app
      - ./mlruns:/mlruns
    shm_size: "2gb"
    command: python scripts/run_grid.py
```

- [ ] **Step 5: Écrire un `dashboard/app.py` provisoire**

```python
"""Dashboard Streamlit — version provisoire, remplie à la Tâche 13."""
import streamlit as st

st.title("FedAvg vs FedProx sur données non-IID")
st.info("Dashboard en construction — voir MLflow sur http://localhost:5000")
```

- [ ] **Step 6: Écrire le test d'environnement**

```python
# tests/test_environnement.py
"""Vérifie que l'image contient bien tout ce dont le projet a besoin."""


def test_torch_est_disponible_en_cpu():
    import torch

    assert torch.tensor([1.0]).sum().item() == 1.0


def test_flower_expose_l_api_de_simulation():
    from flwr.client import ClientApp
    from flwr.server import ServerApp
    from flwr.simulation import run_simulation

    assert ClientApp is not None
    assert ServerApp is not None
    assert run_simulation is not None


def test_mnist_est_present_dans_l_image():
    from torchvision import datasets

    jeu = datasets.MNIST(root="/data", train=True, download=False)
    assert len(jeu) == 60000
```

- [ ] **Step 7: Construire l'image**

Run: `docker compose build`
Expected: build réussi. En cas d'échec sur l'index PyTorch, relire le message : c'est un problème de réseau ou de nom de wheel, pas de logique.

- [ ] **Step 8: Lancer le test d'environnement**

Run: `docker compose --profile train run --rm trainer pytest tests/test_environnement.py -v`
Expected: 3 tests PASS.

- [ ] **Step 9: Résoudre et figer les versions réelles**

Run: `docker compose --profile train run --rm trainer pip freeze | grep -Ei '^(flwr|torch|torchvision|mlflow|streamlit|matplotlib|pandas|numpy|pyyaml|pytest|ray)=='`

Recopier les versions obtenues dans `requirements.txt` sous la forme `paquet==version`
(garder `flwr[simulation]==<version>`). Ne rien inventer : seules les versions affichées
par la commande ci-dessus sont valides. Ajouter `torch` et `torchvision` en commentaire
dans `requirements.txt` en notant qu'ils sont installés depuis l'index CPU du Dockerfile,
et y figer aussi leurs versions.

- [ ] **Step 10: Relever l'API Flower réellement installée**

Run: `docker compose --profile train run --rm trainer python -c "import flwr, inspect; print(flwr.__version__); from flwr.simulation import run_simulation; print(inspect.signature(run_simulation))"`

Noter la signature obtenue en commentaire en tête de `src/fl/server_app.py` à la Tâche 9.
Le code des Tâches 9 et 10 est écrit contre l'API `ClientApp`/`ServerApp`/`run_simulation` ;
si la signature diffère, on l'adapte à partir de cette sortie, jamais de mémoire.

- [ ] **Step 11: Reconstruire avec les versions figées et démarrer**

Run: `docker compose build && docker compose up -d`
Then: `curl -s -o /dev/null -w "%{http_code}\n" http://localhost:5000`
Expected: `200`. Ouvrir http://localhost:5000 → UI MLflow vide. Ouvrir http://localhost:8502 → page Streamlit provisoire.

- [ ] **Step 12: Commit**

```bash
git add Dockerfile docker-compose.yml .dockerignore requirements.txt src dashboard tests
git commit -m "Tâche 1 : socle Docker, MLflow et dashboard démarrent, versions figées"
```

---

### Task 2: Configuration et chargement de MNIST

**Files:**
- Create: `conf/default.yaml`, `src/fl/config.py`, `src/fl/datasets.py`, `tests/test_config.py`, `tests/test_datasets.py`

**Interfaces:**
- Consumes: image de la Tâche 1.
- Produces:
  - `Config` (dataclass) avec les champs : `dataset: str`, `nb_clients: int`, `fraction_fit: float`, `rounds: int`, `epoques_locales: int`, `batch_size: int`, `lr: float`, `momentum: float`, `alpha: float`, `mu: float`, `seed: int`, `methode: str`, `racine_donnees: str`
  - `charger_config(chemin: str = "conf/default.yaml", **surcharges) -> Config`
  - `charger_mnist(racine: str) -> tuple[Dataset, Dataset]` (train, test)
  - `etiquettes_de(jeu) -> np.ndarray`
  - `chargeur(jeu, indices: np.ndarray | None, batch_size: int, melanger: bool) -> DataLoader`

- [ ] **Step 1: Écrire `conf/default.yaml`**

```yaml
# Hyperparamètres de référence — un seul endroit pour tout le projet.
dataset: mnist
racine_donnees: /data

# Fédération
nb_clients: 10
fraction_fit: 0.5      # 5 clients tirés par round
rounds: 50

# Entraînement local
epoques_locales: 2
batch_size: 32
lr: 0.01
momentum: 0.9

# Hétérogénéité et FedProx
alpha: 0.5
mu: 0.0                # 0.0 => FedAvg exactement

# Reproductibilité
seed: 0
methode: fedavg        # fedavg | fedprox | centralise | local
```

- [ ] **Step 2: Écrire le test de config**

```python
# tests/test_config.py
from fl.config import charger_config


def test_charge_les_valeurs_du_yaml():
    cfg = charger_config()
    assert cfg.nb_clients == 10
    assert cfg.rounds == 50
    assert cfg.mu == 0.0


def test_les_surcharges_priment_sur_le_yaml():
    cfg = charger_config(alpha=0.1, methode="fedprox", mu=0.01)
    assert cfg.alpha == 0.1
    assert cfg.methode == "fedprox"
    assert cfg.mu == 0.01


def test_refuse_une_methode_inconnue():
    import pytest

    with pytest.raises(ValueError, match="methode"):
        charger_config(methode="fedmagique")
```

- [ ] **Step 3: Lancer le test — doit échouer**

Run: `docker compose --profile train run --rm trainer pytest tests/test_config.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'fl.config'`

- [ ] **Step 4: Écrire `src/fl/config.py`**

```python
"""Configuration du projet : une dataclass alimentée par conf/default.yaml.

Un seul endroit contient les hyperparamètres ; tout le reste du code les reçoit.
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
        """Nombre de clients tirés à chaque round (au moins 1)."""
        return max(1, int(round(self.nb_clients * self.fraction_fit)))

    def nom_du_run(self) -> str:
        """Nom lisible et unique, tel qu'il apparaîtra dans MLflow."""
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
        raise ValueError(f"Clés de configuration inconnues : {sorted(inconnus)}")

    cfg = Config(**brut)
    if cfg.methode not in METHODES_VALIDES:
        raise ValueError(
            f"methode inconnue : {cfg.methode!r} (attendu parmi {sorted(METHODES_VALIDES)})"
        )
    if not 0.0 < cfg.fraction_fit <= 1.0:
        raise ValueError(f"fraction_fit doit être dans ]0, 1], reçu {cfg.fraction_fit}")
    if cfg.mu < 0.0:
        raise ValueError(f"mu doit être positif ou nul, reçu {cfg.mu}")
    return cfg
```

- [ ] **Step 5: Relancer le test — doit passer**

Run: `docker compose --profile train run --rm trainer pytest tests/test_config.py -v`
Expected: 3 PASS.

- [ ] **Step 6: Écrire le test de datasets**

```python
# tests/test_datasets.py
import numpy as np

from fl.datasets import chargeur, charger_mnist, etiquettes_de


def test_mnist_a_les_bonnes_tailles():
    train, test = charger_mnist("/data")
    assert len(train) == 60000
    assert len(test) == 10000


def test_les_etiquettes_couvrent_les_dix_classes():
    train, _ = charger_mnist("/data")
    y = etiquettes_de(train)
    assert y.shape == (60000,)
    assert set(np.unique(y).tolist()) == set(range(10))


def test_le_chargeur_restreint_aux_indices_demandes():
    train, _ = charger_mnist("/data")
    ch = chargeur(train, np.arange(100), batch_size=10, melanger=False)
    assert len(ch.dataset) == 100
    images, cibles = next(iter(ch))
    assert images.shape == (10, 1, 28, 28)
    assert cibles.shape == (10,)
```

- [ ] **Step 7: Lancer le test — doit échouer**

Run: `docker compose --profile train run --rm trainer pytest tests/test_datasets.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'fl.datasets'`

- [ ] **Step 8: Écrire `src/fl/datasets.py`**

```python
"""Chargement de MNIST et découpage en sous-ensembles par indices.

Le jeu de test est global : toutes les méthodes (centralisé, local, FedAvg, FedProx)
sont évaluées exactement sur les mêmes 10 000 images. C'est ce qui rend la
comparaison honnête.
"""
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

# Moyenne et écart-type classiques de MNIST.
_NORMALISATION = transforms.Normalize((0.1307,), (0.3081,))


def charger_mnist(racine: str = "/data") -> tuple[Dataset, Dataset]:
    """Retourne (entraînement, test). Les données sont déjà dans l'image Docker."""
    transformation = transforms.Compose([transforms.ToTensor(), _NORMALISATION])
    train = datasets.MNIST(root=racine, train=True, download=False, transform=transformation)
    test = datasets.MNIST(root=racine, train=False, download=False, transform=transformation)
    return train, test


def etiquettes_de(jeu: Dataset) -> np.ndarray:
    """Étiquettes du jeu sous forme de tableau numpy — sert à partitionner."""
    cibles = jeu.targets
    if isinstance(cibles, torch.Tensor):
        return cibles.numpy()
    return np.asarray(cibles)


def chargeur(
    jeu: Dataset,
    indices: np.ndarray | None,
    batch_size: int,
    melanger: bool,
) -> DataLoader:
    """DataLoader sur tout le jeu (indices=None) ou sur un sous-ensemble."""
    sous_jeu = jeu if indices is None else Subset(jeu, indices.tolist())
    return DataLoader(sous_jeu, batch_size=batch_size, shuffle=melanger, num_workers=0)
```

- [ ] **Step 9: Relancer le test — doit passer**

Run: `docker compose --profile train run --rm trainer pytest tests/test_datasets.py -v`
Expected: 3 PASS.

- [ ] **Step 10: Commit**

```bash
git add conf src/fl/config.py src/fl/datasets.py tests/test_config.py tests/test_datasets.py
git commit -m "Tâche 2 : configuration centralisée et chargement de MNIST"
```

---

### Task 3: ★ Partition de Dirichlet

C'est la première des trois briques que Marina doit pouvoir défendre à l'oral.
Principe : **pour chaque classe**, on tire un vecteur de proportions `p ~ Dir(α·1_K)`
sur les K clients, et on découpe les images de cette classe selon ces proportions.
α petit → une classe part quasi entièrement chez un seul client (très non-IID) ;
α grand → chaque classe est répartie à parts quasi égales (proche IID).

**Files:**
- Create: `src/fl/partition.py`, `tests/test_partition.py`

**Interfaces:**
- Consumes: `etiquettes_de` (Tâche 2).
- Produces: `partition_dirichlet(etiquettes: np.ndarray, nb_clients: int, alpha: float, seed: int, taille_min: int = 10) -> list[np.ndarray]` — une liste de K tableaux d'indices, triés.

- [ ] **Step 1: Écrire les tests**

```python
# tests/test_partition.py
import numpy as np
import pytest

from fl.partition import partition_dirichlet


def etiquettes_jouet(nb_par_classe=100, nb_classes=10):
    return np.repeat(np.arange(nb_classes), nb_par_classe)


def test_conserve_tous_les_echantillons_sans_recouvrement():
    y = etiquettes_jouet()
    parts = partition_dirichlet(y, nb_clients=10, alpha=0.5, seed=0)
    tous = np.concatenate(parts)
    assert np.array_equal(np.sort(tous), np.arange(len(y)))


def test_est_deterministe_a_seed_fixe():
    y = etiquettes_jouet()
    a = partition_dirichlet(y, nb_clients=10, alpha=0.5, seed=42)
    b = partition_dirichlet(y, nb_clients=10, alpha=0.5, seed=42)
    for pa, pb in zip(a, b):
        assert np.array_equal(pa, pb)


def test_change_avec_le_seed():
    y = etiquettes_jouet()
    a = partition_dirichlet(y, nb_clients=10, alpha=0.5, seed=1)
    b = partition_dirichlet(y, nb_clients=10, alpha=0.5, seed=2)
    assert not all(np.array_equal(pa, pb) for pa, pb in zip(a, b))


def part_dominante_moyenne(y, parts):
    """Part moyenne de la classe majoritaire chez chaque client : mesure du non-IID."""
    parts_dominantes = []
    for indices in parts:
        comptes = np.bincount(y[indices], minlength=10)
        parts_dominantes.append(comptes.max() / comptes.sum())
    return float(np.mean(parts_dominantes))


def test_alpha_petit_concentre_plus_que_alpha_grand():
    y = etiquettes_jouet(nb_par_classe=500)
    tres_non_iid = partition_dirichlet(y, nb_clients=10, alpha=0.1, seed=0)
    proche_iid = partition_dirichlet(y, nb_clients=10, alpha=100.0, seed=0)
    assert part_dominante_moyenne(y, tres_non_iid) > part_dominante_moyenne(y, proche_iid)


def test_alpha_tres_grand_donne_des_clients_quasi_uniformes():
    y = etiquettes_jouet(nb_par_classe=500)
    parts = partition_dirichlet(y, nb_clients=10, alpha=1000.0, seed=0)
    # Proche IID : la classe dominante pèse à peine plus que 1/10.
    assert part_dominante_moyenne(y, parts) < 0.2


def test_chaque_client_recoit_au_moins_taille_min():
    y = etiquettes_jouet(nb_par_classe=500)
    parts = partition_dirichlet(y, nb_clients=10, alpha=0.1, seed=0, taille_min=20)
    assert min(len(p) for p in parts) >= 20


def test_refuse_un_alpha_negatif():
    with pytest.raises(ValueError, match="alpha"):
        partition_dirichlet(etiquettes_jouet(), nb_clients=10, alpha=-1.0, seed=0)
```

- [ ] **Step 2: Lancer les tests — doivent échouer**

Run: `docker compose --profile train run --rm trainer pytest tests/test_partition.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'fl.partition'`

- [ ] **Step 3: Écrire `src/fl/partition.py`**

```python
"""★ Partition de Dirichlet : le mécanisme qui fabrique l'hétérogénéité non-IID.

Pour chaque classe c, on tire des proportions p ~ Dirichlet(alpha · 1_K) sur les K
clients, puis on répartit les images de la classe c selon ces proportions.

    alpha -> 0    : chaque classe part presque entièrement chez un seul client
                    (cas très non-IID : un client ne voit presque qu'une classe)
    alpha -> +inf : chaque classe est répartie à parts égales (cas IID)

C'est exactement le mécanisme décrit dans le cours (séance 7, slide « Visualiser
l'hétérogénéité : le paramètre alpha »).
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
    """Répartit les indices de `etiquettes` entre `nb_clients` clients.

    Retourne une liste de `nb_clients` tableaux d'indices triés, dont l'union est
    exactement l'ensemble des indices et dont les intersections sont vides.

    `taille_min` évite les clients vides (un client sans données ferait planter
    l'entraînement) : on retire le tirage tant qu'un client est trop petit.
    """
    if alpha <= 0:
        raise ValueError(f"alpha doit être strictement positif, reçu {alpha}")
    if nb_clients < 1:
        raise ValueError(f"nb_clients doit valoir au moins 1, reçu {nb_clients}")

    generateur = np.random.default_rng(seed)
    classes = np.unique(etiquettes)

    for _ in range(_MAX_TENTATIVES):
        indices_par_client: list[list[int]] = [[] for _ in range(nb_clients)]

        for classe in classes:
            indices_classe = np.where(etiquettes == classe)[0]
            generateur.shuffle(indices_classe)

            # Le cœur du mécanisme : une répartition aléatoire, une par classe.
            proportions = generateur.dirichlet(np.repeat(alpha, nb_clients))

            # On convertit les proportions en points de coupure dans le tableau trié.
            coupures = (np.cumsum(proportions) * len(indices_classe)).astype(int)[:-1]
            for client, morceau in enumerate(np.split(indices_classe, coupures)):
                indices_par_client[client].extend(morceau.tolist())

        if min(len(part) for part in indices_par_client) >= taille_min:
            break
    else:
        raise ValueError(
            f"Impossible d'obtenir {taille_min} échantillons par client après "
            f"{_MAX_TENTATIVES} tirages avec alpha={alpha} et nb_clients={nb_clients}. "
            "Augmentez alpha, réduisez nb_clients, ou baissez taille_min."
        )

    return [np.array(sorted(part), dtype=np.int64) for part in indices_par_client]
```

- [ ] **Step 4: Relancer les tests — doivent passer**

Run: `docker compose --profile train run --rm trainer pytest tests/test_partition.py -v`
Expected: 7 PASS.

- [ ] **Step 5: Commit**

```bash
git add src/fl/partition.py tests/test_partition.py
git commit -m "Tâche 3 : partition de Dirichlet par classe, avec tests de concentration"
```

---

### Task 4: Visualiser l'hétérogénéité

Le moment où α cesse d'être un nombre abstrait : on voit la matrice clients × classes.

**Files:**
- Create: `src/fl/viz.py`, `scripts/montrer_partition.py`, `tests/test_viz.py`

**Interfaces:**
- Consumes: `partition_dirichlet` (Tâche 3), `charger_mnist`, `etiquettes_de` (Tâche 2).
- Produces:
  - `matrice_clients_classes(indices_par_client: list[np.ndarray], etiquettes: np.ndarray, nb_classes: int = 10) -> np.ndarray` de forme `(nb_clients, nb_classes)`
  - `figure_heatmap(matrice: np.ndarray, alpha: float) -> matplotlib.figure.Figure`

- [ ] **Step 1: Écrire le test**

```python
# tests/test_viz.py
import numpy as np

from fl.partition import partition_dirichlet
from fl.viz import figure_heatmap, matrice_clients_classes


def test_la_matrice_a_la_bonne_forme_et_le_bon_total():
    y = np.repeat(np.arange(10), 100)
    parts = partition_dirichlet(y, nb_clients=5, alpha=0.5, seed=0)
    m = matrice_clients_classes(parts, y, nb_classes=10)
    assert m.shape == (5, 10)
    assert m.sum() == len(y)


def test_les_lignes_correspondent_aux_tailles_des_clients():
    y = np.repeat(np.arange(10), 100)
    parts = partition_dirichlet(y, nb_clients=5, alpha=0.5, seed=0)
    m = matrice_clients_classes(parts, y, nb_classes=10)
    assert m.sum(axis=1).tolist() == [len(p) for p in parts]


def test_la_figure_est_construite():
    y = np.repeat(np.arange(10), 100)
    parts = partition_dirichlet(y, nb_clients=5, alpha=0.5, seed=0)
    fig = figure_heatmap(matrice_clients_classes(parts, y), alpha=0.5)
    assert fig.axes  # au moins un axe dessiné
```

- [ ] **Step 2: Lancer le test — doit échouer**

Run: `docker compose --profile train run --rm trainer pytest tests/test_viz.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'fl.viz'`

- [ ] **Step 3: Écrire `src/fl/viz.py`**

```python
"""Visualisation de l'hétérogénéité : matrice clients × classes et heatmap."""
import matplotlib

matplotlib.use("Agg")  # rendu sans écran, indispensable en conteneur

import matplotlib.pyplot as plt
import numpy as np


def matrice_clients_classes(
    indices_par_client: list[np.ndarray],
    etiquettes: np.ndarray,
    nb_classes: int = 10,
) -> np.ndarray:
    """Compte, pour chaque client, combien d'échantillons de chaque classe il détient."""
    matrice = np.zeros((len(indices_par_client), nb_classes), dtype=np.int64)
    for client, indices in enumerate(indices_par_client):
        matrice[client] = np.bincount(etiquettes[indices], minlength=nb_classes)
    return matrice


def figure_heatmap(matrice: np.ndarray, alpha: float):
    """Heatmap clients × classes — c'est ce qui rend alpha visible."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    image = ax.imshow(matrice, aspect="auto", cmap="viridis")

    ax.set_xlabel("Classe")
    ax.set_ylabel("Client")
    ax.set_title(f"Répartition des classes par client — Dirichlet(alpha={alpha})")
    ax.set_xticks(range(matrice.shape[1]))
    ax.set_yticks(range(matrice.shape[0]))
    fig.colorbar(image, ax=ax, label="Nombre d'échantillons")
    fig.tight_layout()
    return fig
```

- [ ] **Step 4: Relancer le test — doit passer**

Run: `docker compose --profile train run --rm trainer pytest tests/test_viz.py -v`
Expected: 3 PASS.

- [ ] **Step 5: Écrire le script d'inspection**

```python
# scripts/montrer_partition.py
"""Affiche la partition de MNIST pour plusieurs valeurs d'alpha.

Usage : python scripts/montrer_partition.py
Écrit les heatmaps dans /app/figures/ et imprime les tailles de clients.
"""
from pathlib import Path

from fl.config import charger_config
from fl.datasets import charger_mnist, etiquettes_de
from fl.partition import partition_dirichlet
from fl.viz import figure_heatmap, matrice_clients_classes

ALPHAS = [0.1, 0.5, 1.0, 10.0]


def main() -> None:
    cfg = charger_config()
    train, _ = charger_mnist(cfg.racine_donnees)
    y = etiquettes_de(train)

    sortie = Path("/app/figures")
    sortie.mkdir(exist_ok=True)

    for alpha in ALPHAS:
        parts = partition_dirichlet(y, cfg.nb_clients, alpha, cfg.seed)
        matrice = matrice_clients_classes(parts, y)
        tailles = matrice.sum(axis=1)
        dominante = (matrice.max(axis=1) / tailles).mean()

        print(f"alpha={alpha:<6} tailles={tailles.tolist()}")
        print(f"{'':13}part moyenne de la classe dominante = {dominante:.1%}")

        chemin = sortie / f"partition_alpha{alpha}.png"
        figure_heatmap(matrice, alpha).savefig(chemin, dpi=110)
        print(f"{'':13}heatmap -> {chemin}\n")


if __name__ == "__main__":
    main()
```

- [ ] **Step 6: Lancer le script et regarder les images**

Run: `docker compose --profile train run --rm trainer python scripts/montrer_partition.py`
Expected: quatre lignes `alpha=...`, avec une part de classe dominante **décroissante** quand α augmente (typiquement ~60-90 % à α=0.1, ~12-15 % à α=10). Quatre PNG dans `figures/`.

**Point de compréhension :** ouvrir `figures/partition_alpha0.1.png` et `figures/partition_alpha10.0.png` côte à côte. La première a des cases très contrastées (chaque client possède une ou deux classes) ; la seconde est presque uniforme. C'est *toute* la difficulté que FedProx cherche à atténuer.

- [ ] **Step 7: Commit**

```bash
echo "figures/" >> .gitignore
git add src/fl/viz.py scripts/montrer_partition.py tests/test_viz.py .gitignore
git commit -m "Tâche 4 : visualisation de l'hétérogénéité (heatmap clients x classes)"
```

---

### Task 5: Modèle CNN et entraînement local

Volontairement **sans** terme proximal : FedProx sera introduit à la Tâche 10 comme un
diff de quelques lignes sur ce fichier. C'est le meilleur moyen de voir que
« FedProx = FedAvg + un terme dans la perte ».

**Files:**
- Create: `src/fl/models.py`, `src/fl/train.py`, `tests/test_models.py`, `tests/test_train.py`

**Interfaces:**
- Consumes: `chargeur` (Tâche 2).
- Produces:
  - `PetitCNN(nb_classes: int = 10, canaux_entree: int = 1)` — module PyTorch
  - `obtenir_poids(modele) -> list[np.ndarray]`
  - `fixer_poids(modele, poids: list[np.ndarray]) -> None`
  - `entrainer_localement(modele, chargeur_donnees, epoques: int, lr: float, momentum: float) -> float` (perte moyenne)
  - `evaluer(modele, chargeur_donnees) -> tuple[float, float]` (perte, accuracy)
  - `fixer_graines(seed: int) -> None`

- [ ] **Step 1: Écrire les tests du modèle**

```python
# tests/test_models.py
import numpy as np
import torch

from fl.models import PetitCNN, fixer_poids, obtenir_poids


def test_la_sortie_a_dix_logits_par_image():
    modele = PetitCNN()
    sortie = modele(torch.randn(4, 1, 28, 28))
    assert sortie.shape == (4, 10)


def test_les_poids_font_un_aller_retour_sans_perte():
    modele = PetitCNN()
    poids = obtenir_poids(modele)
    assert all(isinstance(couche, np.ndarray) for couche in poids)

    autre = PetitCNN()
    fixer_poids(autre, poids)
    for a, b in zip(obtenir_poids(autre), poids):
        assert np.allclose(a, b)


def test_deux_modeles_a_la_meme_graine_sont_identiques():
    from fl.train import fixer_graines

    fixer_graines(7)
    a = obtenir_poids(PetitCNN())
    fixer_graines(7)
    b = obtenir_poids(PetitCNN())
    for ca, cb in zip(a, b):
        assert np.allclose(ca, cb)
```

- [ ] **Step 2: Lancer — doit échouer**

Run: `docker compose --profile train run --rm trainer pytest tests/test_models.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'fl.models'`

- [ ] **Step 3: Écrire `src/fl/models.py`**

```python
"""Le modèle entraîné par tous les clients, et la conversion poids <-> ndarrays.

Flower transporte des listes de tableaux numpy, pas des objets PyTorch : ces deux
fonctions de conversion sont le pont entre les deux mondes.
"""
import numpy as np
import torch
from torch import nn


class PetitCNN(nn.Module):
    """CNN volontairement petit (~300k paramètres) : la machine n'a pas de GPU,
    et le sujet porte sur l'algorithme fédéré, pas sur l'architecture."""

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
    """Poids du modèle sous la forme attendue par Flower."""
    return [tenseur.detach().cpu().numpy() for tenseur in modele.state_dict().values()]


def fixer_poids(modele: nn.Module, poids: list[np.ndarray]) -> None:
    """Écrase les poids du modèle avec ceux reçus du serveur."""
    nouvel_etat = {
        nom: torch.tensor(valeur)
        for nom, valeur in zip(modele.state_dict().keys(), poids)
    }
    modele.load_state_dict(nouvel_etat, strict=True)
```

- [ ] **Step 4: Écrire les tests d'entraînement**

```python
# tests/test_train.py
import numpy as np
import torch

from fl.datasets import chargeur, charger_mnist
from fl.models import PetitCNN
from fl.train import entrainer_localement, evaluer, fixer_graines


def petit_chargeur(n=256, batch_size=32, melanger=True):
    train, _ = charger_mnist("/data")
    return chargeur(train, np.arange(n), batch_size=batch_size, melanger=melanger)


def test_entrainer_retourne_une_perte_finie():
    fixer_graines(0)
    perte = entrainer_localement(PetitCNN(), petit_chargeur(), epoques=1, lr=0.01, momentum=0.9)
    assert np.isfinite(perte)
    assert perte > 0


def test_entrainer_fait_baisser_la_perte():
    fixer_graines(0)
    modele = PetitCNN()
    donnees = petit_chargeur(n=512, melanger=False)

    perte_avant, _ = evaluer(modele, donnees)
    entrainer_localement(modele, donnees, epoques=3, lr=0.05, momentum=0.9)
    perte_apres, _ = evaluer(modele, donnees)

    assert perte_apres < perte_avant


def test_evaluer_retourne_une_accuracy_dans_zero_un():
    fixer_graines(0)
    _, accuracy = evaluer(PetitCNN(), petit_chargeur(melanger=False))
    assert 0.0 <= accuracy <= 1.0


def test_entrainer_ne_modifie_pas_les_poids_quand_il_n_y_a_aucune_epoque():
    from fl.models import obtenir_poids

    fixer_graines(0)
    modele = PetitCNN()
    avant = obtenir_poids(modele)
    entrainer_localement(modele, petit_chargeur(), epoques=0, lr=0.01, momentum=0.9)
    for a, b in zip(avant, obtenir_poids(modele)):
        assert np.allclose(a, b)
```

- [ ] **Step 5: Lancer — doit échouer**

Run: `docker compose --profile train run --rm trainer pytest tests/test_train.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'fl.train'`

- [ ] **Step 6: Écrire `src/fl/train.py`**

```python
"""Entraînement local d'un client et évaluation sur le jeu de test global.

Version FedAvg : la perte est la seule perte de classification. Le terme proximal
de FedProx sera ajouté ici à la Tâche 10 — le diff tiendra en quelques lignes.
"""
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

_CRITERE = nn.CrossEntropyLoss()


def fixer_graines(seed: int) -> None:
    """Rend un run reproductible : même seed => mêmes poids initiaux, mêmes lots."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def entrainer_localement(
    modele: nn.Module,
    chargeur_donnees: DataLoader,
    epoques: int,
    lr: float,
    momentum: float,
) -> float:
    """Entraîne le modèle sur les données locales. Retourne la perte moyenne."""
    modele.train()
    optimiseur = torch.optim.SGD(modele.parameters(), lr=lr, momentum=momentum)

    somme_pertes, nb_echantillons = 0.0, 0
    for _ in range(epoques):
        for images, cibles in chargeur_donnees:
            optimiseur.zero_grad()
            perte = _CRITERE(modele(images), cibles)
            perte.backward()
            optimiseur.step()

            somme_pertes += perte.item() * len(cibles)
            nb_echantillons += len(cibles)

    return somme_pertes / nb_echantillons if nb_echantillons else 0.0


def evaluer(modele: nn.Module, chargeur_donnees: DataLoader) -> tuple[float, float]:
    """Retourne (perte moyenne, accuracy) sur le chargeur fourni."""
    modele.eval()
    somme_pertes, corrects, total = 0.0, 0, 0

    with torch.no_grad():
        for images, cibles in chargeur_donnees:
            sorties = modele(images)
            somme_pertes += _CRITERE(sorties, cibles).item() * len(cibles)
            corrects += (sorties.argmax(dim=1) == cibles).sum().item()
            total += len(cibles)

    if total == 0:
        return 0.0, 0.0
    return somme_pertes / total, corrects / total
```

- [ ] **Step 7: Lancer les deux fichiers de tests — doivent passer**

Run: `docker compose --profile train run --rm trainer pytest tests/test_models.py tests/test_train.py -v`
Expected: 7 PASS.

- [ ] **Step 8: Commit**

```bash
git add src/fl/models.py src/fl/train.py tests/test_models.py tests/test_train.py
git commit -m "Tâche 5 : petit CNN, entraînement local et évaluation"
```

---

### Task 6: Suivi MLflow

**Files:**
- Create: `src/fl/tracking.py`, `tests/test_tracking.py`

**Interfaces:**
- Consumes: `Config` (Tâche 2).
- Produces:
  - `configurer_mlflow() -> None`
  - `run_mlflow(cfg: Config, phase: str)` — gestionnaire de contexte
  - `logger_round(numero: int, **metriques: float) -> None`
  - `logger_final(**metriques) -> None` (accepte `None`, qui est ignoré)
  - `logger_figure(figure, nom_fichier: str) -> None`
  - Constante `EXPERIENCE = "mnist-noniid"`

- [ ] **Step 1: Écrire le test**

Le test n'a pas besoin du serveur : il pointe MLflow vers une base SQLite temporaire.
(MLflow 3.15 refuse le file store, y compris côté client — cf. §16 de la spec.)

```python
# tests/test_tracking.py
import mlflow
import pytest

from fl.config import charger_config
from fl import tracking


@pytest.fixture()
def mlflow_local(tmp_path, monkeypatch):
    # SQLite temporaire : MLflow 3.15 refuse le file store, et un test ne doit
    # dependre d'aucun serveur.
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/test.db")
    yield tmp_path


def test_un_run_enregistre_params_metriques_et_tags(mlflow_local):
    cfg = charger_config(methode="fedprox", alpha=0.1, mu=0.01, seed=2)

    with tracking.run_mlflow(cfg, phase="grid"):
        tracking.logger_round(1, test_accuracy=0.5, test_loss=1.2)
        tracking.logger_round(2, test_accuracy=0.7, test_loss=0.8)
        tracking.logger_final(final_accuracy=0.7, rounds_to_target=2)

    client = mlflow.tracking.MlflowClient()
    experience = client.get_experiment_by_name(tracking.EXPERIENCE)
    runs = client.search_runs([experience.experiment_id])
    assert len(runs) == 1

    run = runs[0]
    assert run.data.params["methode"] == "fedprox"
    assert run.data.params["alpha"] == "0.1"
    assert run.data.tags["phase"] == "grid"
    assert run.info.run_name == "fedprox_alpha0.1_mu0.01_seed2"
    assert run.data.metrics["final_accuracy"] == 0.7

    historique = client.get_metric_history(run.info.run_id, "test_accuracy")
    assert [(m.step, m.value) for m in historique] == [(1, 0.5), (2, 0.7)]


def test_logger_final_ignore_les_valeurs_absentes(mlflow_local):
    cfg = charger_config()
    with tracking.run_mlflow(cfg, phase="baseline"):
        tracking.logger_final(final_accuracy=0.9, rounds_to_target=None)

    client = mlflow.tracking.MlflowClient()
    experience = client.get_experiment_by_name(tracking.EXPERIENCE)
    run = client.search_runs([experience.experiment_id])[0]
    assert "rounds_to_target" not in run.data.metrics
    assert run.data.tags["cible_atteinte"] == "non"
```

- [ ] **Step 2: Lancer — doit échouer**

Run: `docker compose --profile train run --rm trainer pytest tests/test_tracking.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'fl.tracking'`

- [ ] **Step 3: Écrire `src/fl/tracking.py`**

```python
"""MLflow est la source de vérité unique des résultats du projet.

Un run = une configuration (méthode, alpha, mu, seed). Les métriques par round sont
loggées avec `step=round` : c'est ce qui fabrique les courbes de convergence.
"""
import os
from contextlib import contextmanager
from dataclasses import asdict

import mlflow

EXPERIENCE = "mnist-noniid"
_URI_PAR_DEFAUT = "http://mlflow:5000"


def configurer_mlflow() -> None:
    """Pointe MLflow vers le serveur du compose (ou vers l'URI de l'environnement)."""
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", _URI_PAR_DEFAUT))
    mlflow.set_experiment(EXPERIENCE)


@contextmanager
def run_mlflow(cfg, phase: str):
    """Ouvre un run MLflow nommé d'après la config, avec params et tags."""
    configurer_mlflow()
    with mlflow.start_run(run_name=cfg.nom_du_run()) as run_actif:
        mlflow.set_tags({"phase": phase, "methode": cfg.methode})
        mlflow.log_params(asdict(cfg))
        yield run_actif


def logger_round(numero: int, **metriques: float) -> None:
    """Une mesure par round : `step` est l'axe des abscisses des courbes."""
    mlflow.log_metrics(metriques, step=numero)


def logger_final(**metriques) -> None:
    """Métriques de fin de run. `rounds_to_target=None` signifie « jamais atteint »."""
    if "rounds_to_target" in metriques and metriques["rounds_to_target"] is None:
        metriques.pop("rounds_to_target")
        mlflow.set_tag("cible_atteinte", "non")
    else:
        mlflow.set_tag("cible_atteinte", "oui")
    mlflow.log_metrics({cle: float(valeur) for cle, valeur in metriques.items()})


def logger_figure(figure, nom_fichier: str) -> None:
    """Attache une figure matplotlib au run (heatmap de partition, courbes)."""
    mlflow.log_figure(figure, nom_fichier)
```

- [ ] **Step 4: Relancer — doit passer**

Run: `docker compose --profile train run --rm trainer pytest tests/test_tracking.py -v`
Expected: 2 PASS.

- [ ] **Step 5: Commit**

```bash
git add src/fl/tracking.py tests/test_tracking.py
git commit -m "Tâche 6 : wrapper MLflow (params, métriques par round, artefacts)"
```

---

### Task 7: Baseline centralisée — la borne supérieure

Premier vrai run visible dans MLflow. Budget : **50 époques sur le jeu complet**, soit
exactement le volume d'échantillons traité par 50 rounds fédérés (5 clients × 2 époques ×
6 000 échantillons ≈ 60 000 = 1 époque MNIST par round).

**Files:**
- Create: `src/fl/baselines.py`, `scripts/run_single.py`
- Modify: `src/fl/datasets.py` (mise en cache du chargement)

**Interfaces:**
- Consumes: `PetitCNN`, `entrainer_localement`, `evaluer`, `fixer_graines`, `run_mlflow`, `logger_round`, `logger_final`, `charger_mnist`, `chargeur`.
- Produces:
  - `entrainer_centralise(cfg: Config) -> list[float]` — accuracy de test après chaque époque
  - `scripts/run_single.py` avec les options `--methode --alpha --mu --seed --rounds`

- [ ] **Step 1: Mettre `charger_mnist` en cache**

Motif : à la Tâche 9, chaque client Ray appellera `charger_mnist`. Sans cache, MNIST est
relu depuis le disque des centaines de fois.

Dans `src/fl/datasets.py`, remplacer l'en-tête de `charger_mnist` par :

```python
from functools import lru_cache


@lru_cache(maxsize=2)
def charger_mnist(racine: str = "/data") -> tuple[Dataset, Dataset]:
    """Retourne (entraînement, test). Mis en cache : chaque client Ray le rappelle."""
```

Le corps de la fonction est inchangé.

- [ ] **Step 2: Vérifier que les tests existants passent toujours**

Run: `docker compose --profile train run --rm trainer pytest tests/test_datasets.py -v`
Expected: 3 PASS.

- [ ] **Step 3: Écrire `src/fl/baselines.py`**

```python
"""Les deux bornes de référence du sujet.

- Centralisé : toutes les données sur une machine. Borne supérieure : aucune méthode
  fédérée ne devrait la dépasser.
- Local-seul : chaque client s'entraîne dans son coin, sans jamais communiquer.
  Borne inférieure : c'est ce qu'on obtient sans fédération.

Sans ces deux bornes, un score de 85 % ne veut rien dire (cours, slide « Les quatre
points de référence »). Le local-seul est ajouté à la Tâche 11.
"""
from fl.datasets import chargeur, charger_mnist
from fl.models import PetitCNN
from fl.train import entrainer_localement, evaluer, fixer_graines
from fl.tracking import logger_final, logger_round


def entrainer_centralise(cfg) -> list[float]:
    """Entraîne sur tout MNIST pendant `cfg.rounds` époques.

    Budget équivalent à `cfg.rounds` rounds fédérés : une époque centralisée traite
    autant d'échantillons qu'un round fédéré. L'époque joue donc le rôle du round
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
        print(f"[centralise] époque {epoque:>3}/{cfg.rounds}  accuracy={accuracy:.4f}")

    logger_final(final_accuracy=accuracies[-1])
    return accuracies
```

- [ ] **Step 4: Écrire `scripts/run_single.py`**

```python
"""Lance UN run : une méthode, un alpha, un mu, un seed.

Exemples :
    python scripts/run_single.py --methode centralise --seed 0
    python scripts/run_single.py --methode fedavg --alpha 0.1 --seed 0
"""
import argparse

from fl.baselines import entrainer_centralise
from fl.config import charger_config
from fl.tracking import run_mlflow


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
        else:
            raise NotImplementedError(
                f"La méthode {cfg.methode!r} arrive à une tâche ultérieure du plan."
            )


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Lancer une version courte pour vérifier la plomberie**

Run: `docker compose --profile train run --rm trainer python scripts/run_single.py --methode centralise --seed 0 --rounds 3`
Expected: trois lignes `[centralise] époque N/3 accuracy=0.9...`. L'accuracy doit dépasser 0.95 dès l'époque 2 (MNIST est facile ; c'est bien une borne supérieure).

- [ ] **Step 6: Vérifier dans MLflow**

Ouvrir http://localhost:5000 → expérience `mnist-noniid` → run `centralise_seed0`.
Vérifier : les params sont présents, et l'onglet **Metrics → test_accuracy** trace une
courbe à 3 points. **C'est la première courbe de convergence du projet.**

- [ ] **Step 7: Lancer le run complet (50 époques)**

Run: `docker compose --profile train run --rm trainer python scripts/run_single.py --methode centralise --seed 0`
Expected: 50 époques, accuracy finale ≈ 0.99. Noter cette valeur : elle définit la cible
`0.95 × final_accuracy` de toutes les autres méthodes.

- [ ] **Step 8: Commit**

```bash
git add src/fl/baselines.py src/fl/datasets.py scripts/run_single.py
git commit -m "Tâche 7 : baseline centralisée (borne supérieure) suivie dans MLflow"
```

---

### Task 8: ★ Agrégation pondérée

Deuxième brique à défendre à l'oral. La formule du cours :

    w_{t+1} = Σ_k (n_k / n) · w^k_t

Elle est isolée dans une fonction pure, donc testable sur un cas calculable à la main.

**Files:**
- Create: `src/fl/strategies.py`, `tests/test_strategies.py`

**Interfaces:**
- Consumes: rien (fonction pure sur des ndarrays).
- Produces:
  - `moyenne_ponderee(poids_et_tailles: list[tuple[list[np.ndarray], int]]) -> list[np.ndarray]`
  - `StrategieFederee(FedAvg)` avec `__init__(self, *, mu: float = 0.0, epoques_locales: int, **kwargs)`, `configure_fit`, `aggregate_fit`

- [ ] **Step 1: Écrire les tests**

```python
# tests/test_strategies.py
import numpy as np
import pytest

from fl.strategies import moyenne_ponderee


def test_cas_calculable_a_la_main():
    # Client A : poids 10.0 sur 300 échantillons ; client B : 20.0 sur 100.
    # Moyenne pondérée attendue : (300*10 + 100*20) / 400 = 12.5
    a = ([np.array([10.0])], 300)
    b = ([np.array([20.0])], 100)
    assert moyenne_ponderee([a, b])[0] == pytest.approx(12.5)


def test_des_clients_de_meme_taille_donnent_la_moyenne_simple():
    a = ([np.array([0.0, 4.0])], 50)
    b = ([np.array([2.0, 8.0])], 50)
    assert np.allclose(moyenne_ponderee([a, b])[0], [1.0, 6.0])


def test_un_seul_client_rend_ses_propres_poids():
    poids = [np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([5.0])]
    resultat = moyenne_ponderee([(poids, 42)])
    for obtenu, attendu in zip(resultat, poids):
        assert np.allclose(obtenu, attendu)


def test_preserve_les_formes_de_chaque_couche():
    poids_a = [np.zeros((3, 2)), np.zeros(5)]
    poids_b = [np.ones((3, 2)), np.ones(5)]
    resultat = moyenne_ponderee([(poids_a, 1), (poids_b, 3)])
    assert [couche.shape for couche in resultat] == [(3, 2), (5,)]
    assert np.allclose(resultat[0], 0.75)


def test_refuse_une_liste_vide():
    with pytest.raises(ValueError, match="aucun client"):
        moyenne_ponderee([])
```

- [ ] **Step 2: Lancer — doit échouer**

Run: `docker compose --profile train run --rm trainer pytest tests/test_strategies.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'fl.strategies'`

- [ ] **Step 3: Écrire `src/fl/strategies.py`**

```python
"""★ L'agrégation côté serveur, écrite à la main.

    w_{t+1} = Σ_k (n_k / n) · w^k_t

Une seule classe de stratégie sert FedAvg ET FedProx : la seule différence est la
valeur de `mu` envoyée aux clients dans la config du round. mu = 0 => FedAvg exact.
C'est littéralement ce que dit le cours : « FedProx = FedAvg + un terme proximal ».
"""
import numpy as np
from flwr.common import (
    FitIns,
    Parameters,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server.strategy import FedAvg


def moyenne_ponderee(
    poids_et_tailles: list[tuple[list[np.ndarray], int]],
) -> list[np.ndarray]:
    """Moyenne des poids clients, pondérée par le nombre d'échantillons n_k.

    `poids_et_tailles` : liste de (poids du client, nombre d'échantillons du client).
    Un client qui possède plus de données pèse davantage dans le modèle global.
    """
    if not poids_et_tailles:
        raise ValueError("Agrégation impossible : aucun client n'a répondu.")

    n_total = sum(taille for _, taille in poids_et_tailles)
    if n_total == 0:
        raise ValueError("Agrégation impossible : aucun client n'a d'échantillons.")

    premiers_poids = poids_et_tailles[0][0]
    agrege = [np.zeros_like(couche, dtype=np.float64) for couche in premiers_poids]

    for poids, taille in poids_et_tailles:
        facteur = taille / n_total
        for indice, couche in enumerate(poids):
            agrege[indice] += couche * facteur

    return [couche.astype(np.float32) for couche in agrege]


class StrategieFederee(FedAvg):
    """FedAvg et FedProx dans une seule stratégie, distingués par `mu`."""

    def __init__(self, *, mu: float = 0.0, epoques_locales: int = 1, **kwargs):
        super().__init__(**kwargs)
        self.mu = mu
        self.epoques_locales = epoques_locales

    def configure_fit(self, server_round: int, parameters: Parameters, client_manager):
        """Envoie le modèle global ET les instructions du round à chaque client tiré."""
        clients_selectionnes = super().configure_fit(server_round, parameters, client_manager)

        instructions = {
            "mu": self.mu,
            "epoques_locales": self.epoques_locales,
            "round": server_round,
        }
        return [
            (client, FitIns(fit_ins.parameters, {**fit_ins.config, **instructions}))
            for client, fit_ins in clients_selectionnes
        ]

    def aggregate_fit(self, server_round: int, results, failures):
        """Agrégation pondérée écrite à la main (et non héritée de Flower)."""
        if not results:
            return None, {}

        poids_et_tailles = [
            (parameters_to_ndarrays(reponse.parameters), reponse.num_examples)
            for _, reponse in results
        ]
        poids_globaux = moyenne_ponderee(poids_et_tailles)

        metriques = {
            "nb_clients_agreges": len(results),
            "nb_echantillons": sum(taille for _, taille in poids_et_tailles),
            "nb_echecs": len(failures),
        }
        return ndarrays_to_parameters(poids_globaux), metriques
```

- [ ] **Step 4: Relancer — doit passer**

Run: `docker compose --profile train run --rm trainer pytest tests/test_strategies.py -v`
Expected: 5 PASS.

- [ ] **Step 5: Commit**

```bash
git add src/fl/strategies.py tests/test_strategies.py
git commit -m "Tâche 8 : agrégation pondérée écrite à la main + stratégie Flower"
```

---

### Task 9: FedAvg avec Flower

**Files:**
- Create: `src/fl/client_app.py`, `src/fl/server_app.py`
- Modify: `scripts/run_single.py` (brancher `fedavg`)

**Interfaces:**
- Consumes: `StrategieFederee` (Tâche 8), `PetitCNN`/`obtenir_poids`/`fixer_poids` (Tâche 5), `partition_dirichlet` (Tâche 3), `logger_round` (Tâche 6).
- Produces:
  - `construire_client_app(cfg, indices_par_client) -> ClientApp`
  - `construire_server_app(cfg, accuracies_collectees: list[float]) -> ServerApp`
  - `lancer_federe(cfg) -> list[float]` (accuracy par round)

**Avant d'écrire :** relire la sortie de la Tâche 1 Step 10 (version de `flwr` et
signature de `run_simulation`). Si l'API installée diffère du code ci-dessous, l'adapter
à partir de cette sortie — jamais de mémoire.

- [ ] **Step 1: Écrire `src/fl/client_app.py`**

```python
"""Le client fédéré : il reçoit w_t, entraîne sur SA partition, renvoie w^k.

Aucune donnée brute ne quitte le client — seuls des poids circulent. C'est
l'inversion de flux décrite au début du cours.
"""
from flwr.client import ClientApp, NumPyClient
from flwr.common import Context

from fl.datasets import chargeur, charger_mnist
from fl.models import PetitCNN, fixer_poids, obtenir_poids
from fl.train import entrainer_localement


class ClientFedere(NumPyClient):
    def __init__(self, cfg, indices):
        self.cfg = cfg
        self.indices = indices
        self.modele = PetitCNN()

        train, _ = charger_mnist(cfg.racine_donnees)
        self.donnees = chargeur(train, indices, cfg.batch_size, melanger=True)

    def fit(self, parameters, config):
        """1) recevoir le modèle global, 2) entraîner localement, 3) le renvoyer."""
        fixer_poids(self.modele, parameters)

        perte = entrainer_localement(
            self.modele,
            self.donnees,
            epoques=int(config["epoques_locales"]),
            lr=self.cfg.lr,
            momentum=self.cfg.momentum,
        )
        # Le nombre d'échantillons est ce qui pondère ce client dans l'agrégation.
        return obtenir_poids(self.modele), len(self.indices), {"perte_locale": perte}


def construire_client_app(cfg, indices_par_client) -> ClientApp:
    """Fabrique la ClientApp Flower ; chaque nœud simulé reçoit sa propre partition."""

    def client_fn(context: Context):
        identifiant = int(context.node_config["partition-id"])
        return ClientFedere(cfg, indices_par_client[identifiant]).to_client()

    return ClientApp(client_fn=client_fn)
```

- [ ] **Step 2: Écrire `src/fl/server_app.py`**

```python
"""Le serveur : il orchestre les rounds et évalue le modèle global.

L'évaluation est faite ICI, côté serveur, sur le jeu de test global — jamais chez les
clients. Toutes les méthodes du projet sont donc jugées sur les mêmes 10 000 images.

Version de flwr et signature de run_simulation relevées à la Tâche 1, Step 10.
"""
from flwr.common import ndarrays_to_parameters
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.simulation import run_simulation

from fl.datasets import chargeur, charger_mnist
from fl.models import PetitCNN, fixer_poids, obtenir_poids
from fl.partition import partition_dirichlet
from fl.datasets import etiquettes_de
from fl.client_app import construire_client_app
from fl.strategies import StrategieFederee
from fl.tracking import logger_round
from fl.train import evaluer, fixer_graines


def _fonction_evaluation(cfg, accuracies_collectees: list[float]):
    """Évalue le modèle global après chaque round et logge dans MLflow."""
    _, test = charger_mnist(cfg.racine_donnees)
    donnees_test = chargeur(test, None, batch_size=256, melanger=False)
    modele = PetitCNN()

    def evaluer_globalement(server_round: int, parameters, config):
        if server_round == 0:
            return None  # modèle initial, pas encore un round

        fixer_poids(modele, parameters)
        perte, accuracy = evaluer(modele, donnees_test)

        logger_round(server_round, test_accuracy=accuracy, test_loss=perte)
        accuracies_collectees.append(accuracy)
        print(f"[{cfg.methode}] round {server_round:>3}/{cfg.rounds}  accuracy={accuracy:.4f}")
        return perte, {"test_accuracy": accuracy}

    return evaluer_globalement


def construire_server_app(cfg, accuracies_collectees: list[float]) -> ServerApp:
    """Fabrique la ServerApp : stratégie + nombre de rounds."""
    fixer_graines(cfg.seed)
    poids_initiaux = ndarrays_to_parameters(obtenir_poids(PetitCNN()))

    def server_fn(context) -> ServerAppComponents:
        strategie = StrategieFederee(
            mu=cfg.mu,
            epoques_locales=cfg.epoques_locales,
            fraction_fit=cfg.fraction_fit,
            fraction_evaluate=0.0,           # l'évaluation est centralisée côté serveur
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
    """Prépare la partition, lance la simulation, retourne l'accuracy par round."""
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
        # RAM contrainte : on limite le nombre de clients simultanés.
        backend_config={"client_resources": {"num_cpus": 2, "num_gpus": 0.0}},
    )
    return accuracies
```

- [ ] **Step 3: Brancher `fedavg` dans `scripts/run_single.py`**

Remplacer le bloc `if cfg.methode == "centralise": ... else: raise NotImplementedError` par :

```python
        if cfg.methode == "centralise":
            entrainer_centralise(cfg)
        elif cfg.methode in ("fedavg", "fedprox"):
            accuracies = lancer_federe(cfg)
            logger_final(final_accuracy=accuracies[-1])
        else:
            raise NotImplementedError(
                f"La méthode {cfg.methode!r} arrive à une tâche ultérieure du plan."
            )
```

et ajouter en tête du fichier :

```python
from fl.server_app import lancer_federe
from fl.tracking import logger_final, run_mlflow
```

(la ligne `from fl.tracking import run_mlflow` existante est remplacée par celle-ci).

- [ ] **Step 4: Premier run fédéré, très court**

Run: `docker compose --profile train run --rm trainer python scripts/run_single.py --methode fedavg --alpha 0.5 --seed 0 --rounds 3`
Expected: Ray démarre (quelques lignes de logs), puis trois lignes
`[fedavg] round N/3 accuracy=0.xx` avec une accuracy **croissante**.

**Si le conteneur est tué (OOM) :** c'est le risque RAM anticipé. Remèdes dans l'ordre —
(1) passer `num_cpus` de 2 à 4 dans `backend_config` (moins de clients en parallèle),
(2) augmenter `shm_size` dans `docker-compose.yml`, (3) réduire `nb_clients` à 5.

- [ ] **Step 5: Vérifier la courbe dans MLflow**

Ouvrir http://localhost:5000 → run `fedavg_alpha0.5_seed0` → Metrics → `test_accuracy`.
**Première courbe de convergence fédérée du projet.**

- [ ] **Step 6: Run complet à alpha=0.5**

Run: `docker compose --profile train run --rm trainer python scripts/run_single.py --methode fedavg --alpha 0.5 --seed 0 --phase grid`
Expected: 50 rounds. L'accuracy finale doit être inférieure au centralisé — c'est le
« coût de la fédération ».

- [ ] **Step 7: Commit**

```bash
git add src/fl/client_app.py src/fl/server_app.py scripts/run_single.py
git commit -m "Tâche 9 : simulation FedAvg avec Flower, évaluation globale par round"
```

---

### Task 10: ★ Le terme proximal — FedProx

Troisième et dernière brique à défendre à l'oral. La perte locale devient :

    L_k(w) = L_k^local(w) + (mu/2) · ‖w − w_t‖²

où `w_t` est le modèle global reçu **au début du round**. Le terme empêche le client de
trop s'éloigner du consensus global. `mu = 0` doit redonner FedAvg **à l'identique** —
c'est le test central de cette tâche.

**Files:**
- Modify: `src/fl/train.py` (signature et boucle d'`entrainer_localement`)
- Modify: `src/fl/client_app.py` (transmettre `mu`)
- Create: `tests/test_proximal.py`

**Interfaces:**
- Produces: `entrainer_localement(modele, chargeur_donnees, epoques, lr, momentum, mu: float = 0.0) -> float` — la perte retournée reste la **perte de classification seule** (le terme proximal n'est pas une erreur de prédiction).

- [ ] **Step 1: Écrire les tests du terme proximal**

```python
# tests/test_proximal.py
"""FedProx = FedAvg + un terme dans la perte. Ces tests le démontrent."""
import numpy as np
import torch

from fl.datasets import chargeur, charger_mnist
from fl.models import PetitCNN, obtenir_poids
from fl.train import entrainer_localement, fixer_graines


def donnees(n=256):
    train, _ = charger_mnist("/data")
    return chargeur(train, np.arange(n), batch_size=32, melanger=False)


def entrainer_avec(mu, seed=0):
    fixer_graines(seed)
    modele = PetitCNN()
    entrainer_localement(modele, donnees(), epoques=1, lr=0.05, momentum=0.9, mu=mu)
    return obtenir_poids(modele)


def test_mu_nul_redonne_exactement_fedavg():
    """Le test central : sans terme proximal, FedProx EST FedAvg."""
    fixer_graines(0)
    modele_sans_mu = PetitCNN()
    entrainer_localement(modele_sans_mu, donnees(), epoques=1, lr=0.05, momentum=0.9)

    poids_fedavg = obtenir_poids(modele_sans_mu)
    poids_fedprox_mu0 = entrainer_avec(mu=0.0)

    for a, b in zip(poids_fedavg, poids_fedprox_mu0):
        assert np.allclose(a, b, atol=1e-6)


def test_mu_non_nul_change_les_poids():
    poids_mu0 = entrainer_avec(mu=0.0)
    poids_mu1 = entrainer_avec(mu=1.0)
    assert not all(np.allclose(a, b) for a, b in zip(poids_mu0, poids_mu1))


def distance_au_depart(mu, seed=0):
    fixer_graines(seed)
    modele = PetitCNN()
    depart = obtenir_poids(modele)
    entrainer_localement(modele, donnees(), epoques=2, lr=0.05, momentum=0.9, mu=mu)
    arrivee = obtenir_poids(modele)
    return float(
        np.sqrt(sum(((a - b) ** 2).sum() for a, b in zip(depart, arrivee)))
    )


def test_un_mu_plus_grand_retient_le_modele_pres_du_global():
    """C'est toute l'intuition de FedProx : moins de dérive locale."""
    assert distance_au_depart(mu=10.0) < distance_au_depart(mu=0.0)


def test_la_perte_retournee_reste_la_perte_de_classification():
    """La perte loggée doit rester comparable entre FedAvg et FedProx."""
    fixer_graines(0)
    perte_sans = entrainer_localement(
        PetitCNN(), donnees(), epoques=0, lr=0.05, momentum=0.9, mu=0.0
    )
    fixer_graines(0)
    perte_avec = entrainer_localement(
        PetitCNN(), donnees(), epoques=0, lr=0.05, momentum=0.9, mu=5.0
    )
    assert perte_sans == perte_avec == 0.0
```

- [ ] **Step 2: Lancer — les tests doivent échouer**

Run: `docker compose --profile train run --rm trainer pytest tests/test_proximal.py -v`
Expected: FAIL — `TypeError: entrainer_localement() got an unexpected keyword argument 'mu'`

- [ ] **Step 3: Modifier `entrainer_localement` dans `src/fl/train.py`**

Remplacer entièrement la fonction par :

```python
def entrainer_localement(
    modele: nn.Module,
    chargeur_donnees: DataLoader,
    epoques: int,
    lr: float,
    momentum: float,
    mu: float = 0.0,
) -> float:
    """Entraîne le modèle sur les données locales. Retourne la perte de classification.

    ★ Terme proximal de FedProx : si mu > 0, on ajoute (mu/2)·‖w − w_t‖² à la perte,
    où w_t est le modèle global reçu au début du round. Ce terme pénalise la dérive
    du modèle local par rapport au consensus global — c'est toute la différence entre
    FedProx et FedAvg (Li et al., 2020). mu = 0 redonne FedAvg exactement.
    """
    modele.train()
    optimiseur = torch.optim.SGD(modele.parameters(), lr=lr, momentum=momentum)

    # w_t : copie figée du modèle global, prise AVANT tout pas de gradient.
    poids_globaux = None
    if mu > 0.0:
        poids_globaux = [p.detach().clone() for p in modele.parameters()]

    somme_pertes, nb_echantillons = 0.0, 0
    for _ in range(epoques):
        for images, cibles in chargeur_donnees:
            optimiseur.zero_grad()

            perte_classification = _CRITERE(modele(images), cibles)
            perte_totale = perte_classification

            if poids_globaux is not None:
                ecart_au_global = sum(
                    ((locale - globale) ** 2).sum()
                    for locale, globale in zip(modele.parameters(), poids_globaux)
                )
                perte_totale = perte_classification + (mu / 2.0) * ecart_au_global

            perte_totale.backward()
            optimiseur.step()

            # On ne comptabilise que la perte de classification : elle reste
            # comparable entre FedAvg et FedProx.
            somme_pertes += perte_classification.item() * len(cibles)
            nb_echantillons += len(cibles)

    return somme_pertes / nb_echantillons if nb_echantillons else 0.0
```

- [ ] **Step 4: Relancer les tests du terme proximal — doivent passer**

Run: `docker compose --profile train run --rm trainer pytest tests/test_proximal.py -v`
Expected: 4 PASS.

- [ ] **Step 5: Vérifier qu'aucun test antérieur n'est cassé**

Run: `docker compose --profile train run --rm trainer pytest -v`
Expected: tous les tests PASS (environ 30).

- [ ] **Step 6: Transmettre `mu` au client dans `src/fl/client_app.py`**

Dans `ClientFedere.fit`, remplacer l'appel à `entrainer_localement` par :

```python
        perte = entrainer_localement(
            self.modele,
            self.donnees,
            epoques=int(config["epoques_locales"]),
            lr=self.cfg.lr,
            momentum=self.cfg.momentum,
            mu=float(config["mu"]),   # envoyé par la stratégie (0.0 => FedAvg)
        )
```

- [ ] **Step 7: Vérifier que mu=0 via Flower donne bien FedAvg**

Run: `docker compose --profile train run --rm trainer python scripts/run_single.py --methode fedprox --alpha 0.5 --mu 0.0 --seed 0 --rounds 3`
Expected: les 3 accuracies doivent être **identiques** à celles du run `fedavg` de la
Tâche 9 Step 4 (même seed, mêmes clients tirés). Comparer les deux runs dans MLflow.
Si elles diffèrent, c'est que `mu` n'est pas transmis ou que le seed n'est pas respecté.

- [ ] **Step 8: Premier vrai run FedProx**

Run: `docker compose --profile train run --rm trainer python scripts/run_single.py --methode fedprox --alpha 0.1 --mu 0.01 --seed 0 --rounds 10`
Expected: 10 rounds, accuracy croissante.

- [ ] **Step 9: Commit**

```bash
git add src/fl/train.py src/fl/client_app.py tests/test_proximal.py
git commit -m "Tâche 10 : terme proximal de FedProx (mu=0 redonne FedAvg à l'identique)"
```

---

### Task 11: Baseline local-seul — la borne inférieure

Chaque client s'entraîne dans son coin, sans jamais communiquer. À alpha faible, un client
ne voit presque qu'une ou deux classes : son accuracy sur le jeu de test global s'effondre.
C'est ce qui mesure le **gain de la collaboration**.

Budget équitable : chaque client accumule `rounds × fraction_fit × epoques_locales = 50`
époques sur sa propre partition, soit autant qu'un client participant à la fédération.

**Files:**
- Modify: `src/fl/baselines.py` (ajout d'`entrainer_local_seul`)
- Create: `tests/test_baselines.py`

**Interfaces:**
- Produces: `entrainer_local_seul(cfg) -> list[float]` — accuracy moyenne inter-clients après chaque round équivalent.

- [ ] **Step 1: Écrire le test**

```python
# tests/test_baselines.py
from fl.baselines import entrainer_local_seul
from fl.config import charger_config


def test_local_seul_retourne_une_accuracy_par_round(monkeypatch, tmp_path):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/test.db")
    from fl.tracking import run_mlflow

    cfg = charger_config(methode="local", alpha=0.5, rounds=2, nb_clients=3, seed=0)
    with run_mlflow(cfg, phase="baseline"):
        accuracies = entrainer_local_seul(cfg)

    assert len(accuracies) == 2
    assert all(0.0 <= a <= 1.0 for a in accuracies)
```

- [ ] **Step 2: Lancer — doit échouer**

Run: `docker compose --profile train run --rm trainer pytest tests/test_baselines.py -v`
Expected: FAIL — `ImportError: cannot import name 'entrainer_local_seul'`

- [ ] **Step 3: Ajouter `entrainer_local_seul` à `src/fl/baselines.py`**

Ajouter en haut du fichier :

```python
import numpy as np

from fl.datasets import etiquettes_de
from fl.partition import partition_dirichlet
```

Puis à la fin du fichier :

```python
def entrainer_local_seul(cfg) -> list[float]:
    """Chaque client s'entraîne seul, sans aucune communication. Borne inférieure.

    Budget équitable : `epoques_par_round = fraction_fit × epoques_locales`, de sorte
    qu'après `cfg.rounds` rounds équivalents, un client isolé a effectué autant
    d'époques locales qu'un client participant à la fédération.

    Métrique reportée : moyenne non pondérée de l'accuracy des clients sur le jeu de
    test global. L'écart-type inter-clients est loggé — à alpha faible, il explose.
    """
    fixer_graines(cfg.seed)
    train, test = charger_mnist(cfg.racine_donnees)
    donnees_test = chargeur(test, None, batch_size=256, melanger=False)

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

        logger_round(numero_round, test_accuracy=moyenne,
                     accuracy_ecart_type_clients=ecart_type,
                     accuracy_meilleur_client=float(np.max(accuracies_du_round)),
                     accuracy_pire_client=float(np.min(accuracies_du_round)))
        accuracies_moyennes.append(moyenne)
        print(f"[local] round {numero_round:>3}/{cfg.rounds}  "
              f"accuracy={moyenne:.4f} (±{ecart_type:.4f})")

    logger_final(final_accuracy=accuracies_moyennes[-1])
    return accuracies_moyennes
```

- [ ] **Step 4: Relancer — doit passer**

Run: `docker compose --profile train run --rm trainer pytest tests/test_baselines.py -v`
Expected: 1 PASS.

- [ ] **Step 5: Brancher `local` dans `scripts/run_single.py`**

Remplacer le bloc de dispatch par :

```python
        if cfg.methode == "centralise":
            entrainer_centralise(cfg)
        elif cfg.methode == "local":
            entrainer_local_seul(cfg)
        else:
            accuracies = lancer_federe(cfg)
            logger_final(final_accuracy=accuracies[-1])
```

et compléter l'import : `from fl.baselines import entrainer_centralise, entrainer_local_seul`

- [ ] **Step 6: Lancer un local-seul court à alpha=0.1**

Run: `docker compose --profile train run --rm trainer python scripts/run_single.py --methode local --alpha 0.1 --seed 0 --rounds 5`
Expected: accuracy moyenne nettement plus basse que FedAvg (souvent 0.2-0.5), avec un
**écart-type inter-clients élevé**. C'est la borne inférieure, et elle est éloquente.

- [ ] **Step 7: Commit**

```bash
git add src/fl/baselines.py scripts/run_single.py tests/test_baselines.py
git commit -m "Tâche 11 : baseline local-seul (borne inférieure) avec écart-type inter-clients"
```

---

### Task 12: Métriques de convergence et grille d'ablation

**Files:**
- Create: `src/fl/metrics.py`, `src/fl/runner.py`, `scripts/run_grid.py`, `tests/test_metrics.py`
- Modify: `scripts/run_single.py` (devient une fine CLI sur `runner.executer`)

**Interfaces:**
- Produces:
  - `moyenne_glissante(valeurs: list[float], fenetre: int = 3) -> list[float]`
  - `rounds_pour_cible(accuracies: list[float], cible: float, fenetre: int = 3) -> int | None`
  - `executer(cfg: Config, phase: str, cible: float | None = None) -> list[float]`
  - `scripts/run_grid.py` avec `--cible-centralise`

- [ ] **Step 1: Écrire les tests de métriques**

```python
# tests/test_metrics.py
import pytest

from fl.metrics import moyenne_glissante, rounds_pour_cible


def test_moyenne_glissante_sur_un_cas_calcule_a_la_main():
    # fenêtre 3 sur [1,2,3,4,5] : (1+2+3)/3=2, (2+3+4)/3=3, (3+4+5)/3=4
    assert moyenne_glissante([1, 2, 3, 4, 5], fenetre=3) == pytest.approx([2.0, 3.0, 4.0])


def test_moyenne_glissante_trop_courte_est_vide():
    assert moyenne_glissante([1, 2], fenetre=3) == []


def test_rounds_pour_cible_rend_le_round_de_fin_de_fenetre():
    # accuracies par round : rounds 1..5
    # fenêtres : (r3)=0.2, (r4)=0.4, (r5)=0.6 -> la cible 0.5 est atteinte au round 5
    accuracies = [0.1, 0.2, 0.3, 0.5, 0.7]
    assert rounds_pour_cible(accuracies, cible=0.5, fenetre=3) == 5


def test_rounds_pour_cible_rend_none_si_jamais_atteinte():
    assert rounds_pour_cible([0.1] * 10, cible=0.9, fenetre=3) is None


def test_rounds_pour_cible_avec_fenetre_de_un_est_le_premier_depassement():
    assert rounds_pour_cible([0.1, 0.4, 0.95, 0.2], cible=0.9, fenetre=1) == 3
```

- [ ] **Step 2: Lancer — doit échouer**

Run: `docker compose --profile train run --rm trainer pytest tests/test_metrics.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'fl.metrics'`

- [ ] **Step 3: Écrire `src/fl/metrics.py`**

```python
"""Vitesse de convergence : en federated learning, c'est une métrique à part entière.

Le cours insiste : compter uniquement l'accuracy finale est un piège. Deux méthodes
peuvent finir au même score, l'une en 10 rounds et l'autre en 50 — et un round coûte
de la bande passante à tous les clients.
"""


def moyenne_glissante(valeurs: list[float], fenetre: int = 3) -> list[float]:
    """Lisse la courbe pour qu'un pic de bruit ne déclenche pas « convergé »."""
    if fenetre < 1:
        raise ValueError(f"fenetre doit valoir au moins 1, reçu {fenetre}")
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
    """Premier round où la moyenne glissante atteint `cible`.

    `accuracies[i]` est l'accuracy mesurée après le round i+1. Le round retourné est
    celui qui **termine** la première fenêtre dont la moyenne atteint la cible.
    Retourne None si la cible n'est jamais atteinte (affiché « > R » dans le tableau).
    """
    for indice, moyenne in enumerate(moyenne_glissante(accuracies, fenetre)):
        if moyenne >= cible:
            return indice + fenetre
    return None
```

- [ ] **Step 4: Relancer — doit passer**

Run: `docker compose --profile train run --rm trainer pytest tests/test_metrics.py -v`
Expected: 5 PASS.

- [ ] **Step 5: Écrire `src/fl/runner.py`**

```python
"""Point d'entrée unique d'un run : ouvre le run MLflow, dispatche, logge le bilan.

`scripts/run_single.py` et `scripts/run_grid.py` passent tous les deux par ici — il n'y
a donc qu'un seul chemin de code, et la grille ne peut pas diverger des runs manuels.
"""
from fl.baselines import entrainer_centralise, entrainer_local_seul
from fl.datasets import charger_mnist, etiquettes_de
from fl.metrics import rounds_pour_cible
from fl.partition import partition_dirichlet
from fl.server_app import lancer_federe
from fl.tracking import logger_figure, logger_final, run_mlflow
from fl.viz import figure_heatmap, matrice_clients_classes


def _logger_la_partition(cfg) -> None:
    """Attache au run la heatmap de SA partition : le run est auto-documenté."""
    train, _ = charger_mnist(cfg.racine_donnees)
    etiquettes = etiquettes_de(train)
    indices = partition_dirichlet(etiquettes, cfg.nb_clients, cfg.alpha, cfg.seed)
    matrice = matrice_clients_classes(indices, etiquettes)
    logger_figure(figure_heatmap(matrice, cfg.alpha), "partition.png")


def executer(cfg, phase: str, cible: float | None = None) -> list[float]:
    """Exécute une configuration complète et retourne l'accuracy par round."""
    with run_mlflow(cfg, phase=phase):
        if cfg.methode != "centralise":
            _logger_la_partition(cfg)

        if cfg.methode == "centralise":
            accuracies = entrainer_centralise(cfg)
        elif cfg.methode == "local":
            accuracies = entrainer_local_seul(cfg)
        else:
            accuracies = lancer_federe(cfg)

        bilan = {"final_accuracy": accuracies[-1]}
        if cible is not None:
            bilan["rounds_to_target"] = rounds_pour_cible(accuracies, cible)
        logger_final(**bilan)

    return accuracies
```

Note : `entrainer_centralise` et `entrainer_local_seul` appellent déjà `logger_final`
pour `final_accuracy` ; le second appel écrase la même valeur, c'est sans effet.

- [ ] **Step 6: Réécrire `scripts/run_single.py` en fine CLI**

```python
"""Lance UN run : une méthode, un alpha, un mu, un seed.

Exemples :
    python scripts/run_single.py --methode centralise --seed 0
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
    p.add_argument("--phase", default="baseline")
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
```

- [ ] **Step 7: Vérifier que rien n'est cassé**

Run: `docker compose --profile train run --rm trainer python scripts/run_single.py --methode fedavg --alpha 0.5 --seed 0 --rounds 2 --cible 0.5`
Expected: 2 rounds, puis dans MLflow le run porte `final_accuracy` et le tag
`cible_atteinte`.

- [ ] **Step 8: Écrire `scripts/run_grid.py`**

```python
"""Grille d'ablation complète.

Trois phases, dans cet ordre :
  1. bornes    : centralisé (3 seeds) — fixe la cible de convergence
  2. mu_sweep  : FedProx à alpha=0.1 pour mu dans {0.001, 0.01, 0.1, 1.0}
  3. grid      : local / fedavg / fedprox(mu retenu) pour chaque alpha, 3 seeds

Usage :
    python scripts/run_grid.py                 # tout
    python scripts/run_grid.py --phases bornes # une phase seulement
"""
import argparse

import numpy as np

from fl.config import charger_config
from fl.runner import executer

ALPHAS = [0.1, 0.5, 1.0, 10.0]
MUS = [0.001, 0.01, 0.1, 1.0]
SEEDS = [0, 1, 2]
ALPHA_POUR_LE_BALAYAGE_MU = 0.1
PROPORTION_CIBLE = 0.95


def phase_bornes() -> float:
    """Entraîne le centralisé et retourne la cible de convergence des autres méthodes."""
    finales = []
    for seed in SEEDS:
        cfg = charger_config(methode="centralise", seed=seed)
        finales.append(executer(cfg, phase="baseline")[-1])

    cible = PROPORTION_CIBLE * float(np.mean(finales))
    print(f"\n>>> Accuracy centralisée moyenne = {np.mean(finales):.4f}")
    print(f">>> Cible de convergence (95 %)  = {cible:.4f}\n")
    return cible


def phase_balayage_mu(cible: float) -> float:
    """Cherche le meilleur mu au niveau d'hétérogénéité le plus sévère."""
    resultats = {}
    for mu in MUS:
        cfg = charger_config(
            methode="fedprox", alpha=ALPHA_POUR_LE_BALAYAGE_MU, mu=mu, seed=SEEDS[0]
        )
        resultats[mu] = executer(cfg, phase="mu_sweep", cible=cible)[-1]
        print(f">>> mu={mu:<8} accuracy finale = {resultats[mu]:.4f}")

    meilleur = max(resultats, key=resultats.get)
    print(f"\n>>> mu retenu pour la grille : {meilleur}\n")
    return meilleur


def phase_grille(cible: float, mu_retenu: float) -> None:
    """Le produit cartésien du sujet : alpha x méthode x seed."""
    for alpha in ALPHAS:
        for seed in SEEDS:
            for methode in ("local", "fedavg", "fedprox"):
                mu = mu_retenu if methode == "fedprox" else 0.0
                cfg = charger_config(methode=methode, alpha=alpha, mu=mu, seed=seed)
                print(f"\n=== {cfg.nom_du_run()} ===")
                executer(cfg, phase="grid", cible=cible)


def main() -> None:
    p = argparse.ArgumentParser(description="Grille d'ablation complète.")
    p.add_argument("--phases", nargs="+", default=["bornes", "mu_sweep", "grid"],
                   choices=["bornes", "mu_sweep", "grid"])
    p.add_argument("--cible", type=float, default=None,
                   help="réutiliser une cible déjà connue au lieu de relancer le centralisé")
    p.add_argument("--mu", type=float, default=None,
                   help="réutiliser un mu déjà retenu au lieu de relancer le balayage")
    args = p.parse_args()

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


if __name__ == "__main__":
    main()
```

- [ ] **Step 9: Lancer la phase des bornes**

Run: `docker compose --profile train run --rm trainer python scripts/run_grid.py --phases bornes`
Expected: 3 runs centralisés, puis la cible affichée (typiquement ≈ 0.94). **Noter cette
valeur**, elle sert d'argument `--cible` aux relances partielles.

- [ ] **Step 10: Lancer le balayage de mu**

Run: `docker compose --profile train run --rm trainer python scripts/run_grid.py --phases mu_sweep --cible <valeur notée>`
Expected: 4 runs FedProx à alpha=0.1, puis le mu retenu. **Noter ce mu.**

- [ ] **Step 11: Lancer la grille complète (long)**

Run: `docker compose --profile train run --rm trainer python scripts/run_grid.py --phases grid --cible <valeur> --mu <mu retenu>`
Expected: 36 runs (4 alphas × 3 seeds × 3 méthodes). Compter plusieurs heures sur CPU.
Lancer de préférence en arrière-plan avec `-d` ou dans un terminal dédié.

- [ ] **Step 12: Commit**

```bash
git add src/fl/metrics.py src/fl/runner.py scripts/run_single.py scripts/run_grid.py tests/test_metrics.py
git commit -m "Tâche 12 : métriques de convergence et grille d'ablation complète"
```

---

### Task 13: Dashboard Streamlit

**Files:**
- Modify: `dashboard/app.py` (remplace la version provisoire de la Tâche 1)
- Create: `src/fl/lecture_mlflow.py`, `tests/test_lecture_mlflow.py`

**Interfaces:**
- Produces:
  - `charger_runs() -> pd.DataFrame` (colonnes `run_id, run_name, methode, alpha, mu, seed, phase, final_accuracy, rounds_to_target, cible_atteinte`)
  - `historique_accuracy(run_id: str) -> pd.DataFrame` (colonnes `round, test_accuracy`)
  - `tableau_croise(runs: pd.DataFrame) -> pd.DataFrame`

- [ ] **Step 1: Écrire le test de lecture**

```python
# tests/test_lecture_mlflow.py
import pandas as pd

from fl.lecture_mlflow import tableau_croise


def test_le_tableau_croise_moyenne_les_seeds():
    runs = pd.DataFrame(
        {
            "methode": ["fedavg", "fedavg", "fedprox", "fedprox"],
            "alpha": [0.1, 0.1, 0.1, 0.1],
            "final_accuracy": [0.80, 0.90, 0.86, 0.94],
            "rounds_to_target": [40.0, 30.0, 20.0, 10.0],
        }
    )
    table = tableau_croise(runs)
    ligne_fedavg = table[(table["methode"] == "fedavg") & (table["alpha"] == 0.1)].iloc[0]

    assert ligne_fedavg["accuracy_moyenne"] == 0.85
    assert ligne_fedavg["accuracy_ecart_type"] > 0
    assert ligne_fedavg["rounds_medians"] == 35.0
    assert ligne_fedavg["nb_seeds"] == 2
```

- [ ] **Step 2: Lancer — doit échouer**

Run: `docker compose --profile train run --rm trainer pytest tests/test_lecture_mlflow.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'fl.lecture_mlflow'`

- [ ] **Step 3: Écrire `src/fl/lecture_mlflow.py`**

```python
"""Lecture des résultats depuis MLflow — source de vérité unique du projet.

Le dashboard et l'export de tableau passent tous deux par ici.
"""
import mlflow
import pandas as pd

from fl.tracking import EXPERIENCE, configurer_mlflow

_COLONNES = {
    "run_id": "run_id",
    "tags.mlflow.runName": "run_name",
    "params.methode": "methode",
    "params.alpha": "alpha",
    "params.mu": "mu",
    "params.seed": "seed",
    "tags.phase": "phase",
    "tags.cible_atteinte": "cible_atteinte",
    "metrics.final_accuracy": "final_accuracy",
    "metrics.rounds_to_target": "rounds_to_target",
}


def charger_runs() -> pd.DataFrame:
    """Tous les runs de l'expérience, à plat, avec des types utilisables."""
    configurer_mlflow()
    brut = mlflow.search_runs(experiment_names=[EXPERIENCE])
    if brut.empty:
        return pd.DataFrame(columns=list(_COLONNES.values()))

    presentes = {source: cible for source, cible in _COLONNES.items() if source in brut}
    runs = brut[list(presentes)].rename(columns=presentes)

    for colonne in ("alpha", "mu", "final_accuracy", "rounds_to_target"):
        if colonne in runs:
            runs[colonne] = pd.to_numeric(runs[colonne], errors="coerce")
    if "seed" in runs:
        runs["seed"] = pd.to_numeric(runs["seed"], errors="coerce").astype("Int64")

    return runs


def historique_accuracy(run_id: str) -> pd.DataFrame:
    """La courbe de convergence d'un run : une ligne par round."""
    configurer_mlflow()
    client = mlflow.tracking.MlflowClient()
    mesures = client.get_metric_history(run_id, "test_accuracy")
    return pd.DataFrame(
        {"round": [m.step for m in mesures], "test_accuracy": [m.value for m in mesures]}
    ).sort_values("round")


def tableau_croise(runs: pd.DataFrame) -> pd.DataFrame:
    """Tableau croisé méthode × alpha, agrégé sur les seeds. Livrable du sujet."""
    groupes = runs.groupby(["methode", "alpha"], dropna=False)
    table = groupes.agg(
        accuracy_moyenne=("final_accuracy", "mean"),
        accuracy_ecart_type=("final_accuracy", "std"),
        rounds_medians=("rounds_to_target", "median"),
        nb_seeds=("final_accuracy", "count"),
    ).reset_index()
    return table.sort_values(["alpha", "methode"])
```

- [ ] **Step 4: Relancer — doit passer**

Run: `docker compose --profile train run --rm trainer pytest tests/test_lecture_mlflow.py -v`
Expected: 1 PASS.

- [ ] **Step 5: Écrire `dashboard/app.py`**

```python
"""Dashboard de suivi — livrable « application de démonstration » du sujet.

Quatre vues : hétérogénéité, convergence, tableau croisé, écart FedProx − FedAvg.
Les données proviennent exclusivement de MLflow.
"""
import numpy as np
import pandas as pd
import streamlit as st

from fl.datasets import charger_mnist, etiquettes_de
from fl.lecture_mlflow import charger_runs, historique_accuracy, tableau_croise
from fl.partition import partition_dirichlet
from fl.viz import figure_heatmap, matrice_clients_classes

st.set_page_config(page_title="FedAvg vs FedProx (non-IID)", layout="wide")
st.title("FedAvg vs FedProx sur données non-IID")
st.caption(
    "Partition de Dirichlet(alpha) sur MNIST — comparaison encadrée par les bornes "
    "centralisé (supérieure) et local-seul (inférieure)."
)

runs = charger_runs()
if runs.empty:
    st.warning(
        "Aucun run dans MLflow. Lancer : "
        "`docker compose --profile train run --rm trainer python scripts/run_grid.py`"
    )
    st.stop()

onglets = st.tabs(
    ["Hétérogénéité", "Convergence", "Tableau croisé", "FedProx − FedAvg"]
)

# --- 1. Hétérogénéité : à quoi ressemble alpha ---------------------------------
with onglets[0]:
    st.subheader("Ce que signifie alpha")
    alpha = st.select_slider("alpha", options=[0.1, 0.5, 1.0, 10.0], value=0.1)
    nb_clients = st.slider("Nombre de clients", 3, 20, 10)

    train, _ = charger_mnist("/data")
    etiquettes = etiquettes_de(train)
    indices = partition_dirichlet(etiquettes, nb_clients, alpha, seed=0)
    matrice = matrice_clients_classes(indices, etiquettes)

    st.pyplot(figure_heatmap(matrice, alpha))
    dominante = (matrice.max(axis=1) / matrice.sum(axis=1)).mean()
    st.metric("Part moyenne de la classe dominante par client", f"{dominante:.1%}")
    st.caption(
        "Plus cette part est élevée, plus les clients sont spécialisés — et plus "
        "leurs mises à jour divergent lors de l'agrégation."
    )

# --- 2. Convergence : les courbes du sujet -------------------------------------
with onglets[1]:
    st.subheader("Courbes de convergence")
    alphas = sorted(runs["alpha"].dropna().unique())
    alpha_choisi = st.selectbox("alpha", alphas, index=0)

    selection = runs[
        (runs["alpha"] == alpha_choisi) | (runs["methode"] == "centralise")
    ]
    courbes = []
    for _, run in selection.iterrows():
        historique = historique_accuracy(run["run_id"])
        historique["methode"] = run["methode"]
        courbes.append(historique)

    if courbes:
        toutes = pd.concat(courbes)
        moyenne_par_round = (
            toutes.groupby(["round", "methode"])["test_accuracy"].mean().unstack()
        )
        st.line_chart(moyenne_par_round)
        st.caption(
            "Moyenne sur les seeds. Le centralisé est identique sur tous les alpha "
            "(il ne voit pas la partition) : c'est la borne supérieure."
        )

# --- 3. Tableau croisé : livrable exigé ---------------------------------------
with onglets[2]:
    st.subheader("Algorithme × degré d'hétérogénéité")
    table = tableau_croise(runs[runs["phase"] != "mu_sweep"])
    st.dataframe(
        table.style.format(
            {
                "accuracy_moyenne": "{:.4f}",
                "accuracy_ecart_type": "{:.4f}",
                "rounds_medians": "{:.0f}",
            }
        ),
        use_container_width=True,
    )
    st.caption(
        "`rounds_medians` vide = la cible de convergence n'a jamais été atteinte."
    )

# --- 4. La réponse à la question du sujet --------------------------------------
with onglets[3]:
    st.subheader("À partir de quel alpha FedProx dépasse-t-il FedAvg ?")
    table = tableau_croise(runs[runs["phase"] == "grid"])
    pivot = table.pivot(index="alpha", columns="methode", values="accuracy_moyenne")

    if {"fedavg", "fedprox"}.issubset(pivot.columns):
        pivot["ecart"] = pivot["fedprox"] - pivot["fedavg"]
        st.bar_chart(pivot["ecart"])
        st.dataframe(pivot.style.format("{:.4f}"), use_container_width=True)
        st.caption(
            "Écart positif = FedProx est meilleur. L'écart doit croître quand alpha "
            "diminue : c'est précisément ce que FedProx est censé apporter."
        )
    else:
        st.info("Lancer la phase `grid` pour remplir cette vue.")
```

- [ ] **Step 6: Redémarrer le dashboard et le regarder**

Run: `docker compose restart dashboard`
Then: ouvrir http://localhost:8502
Expected: les quatre onglets se remplissent. L'onglet « Hétérogénéité » fonctionne même
sans aucun run terminé.

- [ ] **Step 7: Commit**

```bash
git add dashboard/app.py src/fl/lecture_mlflow.py tests/test_lecture_mlflow.py
git commit -m "Tâche 13 : dashboard Streamlit branché sur MLflow (4 vues)"
```

---

### Task 14: Livrables — tableau, discussion, démarrage pour le prof

**Files:**
- Create: `scripts/export_table.py`, `README.md`, `docs/resultats.md`
- Modify: `.gitignore` (ne pas ignorer `mlruns/`)

**Interfaces:**
- Consumes: `charger_runs`, `tableau_croise` (Tâche 13).
- Produces: `docs/tableau_croise.csv`, `docs/tableau_croise.md`.

- [ ] **Step 1: Écrire `scripts/export_table.py`**

```python
"""Exporte le tableau croisé du sujet depuis MLflow vers CSV et Markdown."""
from pathlib import Path

from fl.lecture_mlflow import charger_runs, tableau_croise

SORTIE = Path("/app/docs")


def main() -> None:
    runs = charger_runs()
    if runs.empty:
        raise SystemExit("Aucun run dans MLflow — lancer scripts/run_grid.py d'abord.")

    table = tableau_croise(runs[runs["phase"] != "mu_sweep"])
    table["rounds_medians"] = table["rounds_medians"].fillna(-1).astype(int)
    table["rounds_convergence"] = table["rounds_medians"].apply(
        lambda valeur: "> 50" if valeur < 0 else str(valeur)
    )
    table = table.drop(columns=["rounds_medians"])

    SORTIE.mkdir(exist_ok=True)
    table.to_csv(SORTIE / "tableau_croise.csv", index=False)
    (SORTIE / "tableau_croise.md").write_text(
        table.to_markdown(index=False, floatfmt=".4f"), encoding="utf-8"
    )
    print(table.to_string(index=False))
    print(f"\nÉcrit : {SORTIE / 'tableau_croise.csv'} et .md")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Générer le tableau**

Run: `docker compose --profile train run --rm trainer python scripts/export_table.py`
Expected: le tableau s'affiche, deux fichiers écrits dans `docs/`.

- [ ] **Step 3: Écrire `docs/resultats.md`**

Rédiger la discussion en s'appuyant sur les chiffres réellement obtenus. Structure :

```markdown
# Résultats et discussion

## Tableau croisé algorithme × hétérogénéité

<coller ici le contenu de docs/tableau_croise.md>

## Lecture

- Écart centralisé − FedAvg : le **coût de la fédération**.
- Écart FedAvg − local-seul : le **gain de la collaboration**.

## À partir de quel alpha FedProx surpasse-t-il significativement FedAvg ?

Pour chaque alpha, comparer `accuracy_moyenne` de FedProx et FedAvg au regard de leurs
écarts-types sur les 3 seeds. On qualifie l'écart de significatif quand il dépasse la
somme des deux écarts-types. Reporter le plus grand alpha pour lequel c'est le cas, et
constater si l'écart croît quand alpha diminue.

## Vitesse de convergence

Comparer `rounds_convergence` : à alpha faible, FedProx atteint-il la cible en moins de
rounds ? Un round économisé = une passe de communication épargnée à tous les clients.

## Choix de mu

Reporter le balayage (phase `mu_sweep`, visible dans MLflow) et justifier le mu retenu.
Rappeler le piège du cours : mu trop grand fige le modèle, mu trop petit ramène à FedAvg.

## Limites

Un seul dataset (MNIST), un seul modèle, 3 seeds, participation complète des clients
(pas de client défaillant), 10 clients seulement.
```

- [ ] **Step 4: Écrire `README.md`**

```markdown
# FedAvg vs FedProx sur données non-IID

Projet final — séance 7 « Federated Learning ».
Comparaison de FedAvg et FedProx sur MNIST partitionné en non-IID par une partition de
Dirichlet(alpha), encadrée par une borne supérieure (entraînement centralisé) et une
borne inférieure (entraînement purement local).

## Démarrage — une seule commande

```bash
docker compose up
```

- Dashboard : http://localhost:8502
- Suivi d'expériences MLflow : http://localhost:5000

Les résultats sont **déjà présents** dans `mlruns/` : rien à entraîner pour les consulter.

## Rejouer les expériences

```bash
# La grille complète (plusieurs heures sur CPU)
docker compose --profile train run --rm trainer python scripts/run_grid.py

# Un run isolé
docker compose --profile train run --rm trainer \
  python scripts/run_single.py --methode fedprox --alpha 0.1 --mu 0.01 --seed 0

# Les tests
docker compose --profile train run --rm trainer pytest -v
```

## Ce que contient le projet

| Chemin | Contenu |
|---|---|
| `src/fl/partition.py` | partition de Dirichlet par classe |
| `src/fl/strategies.py` | agrégation pondérée `w = Σ (n_k/n)·w_k` |
| `src/fl/train.py` | entraînement local et terme proximal `(mu/2)‖w − w_t‖²` |
| `src/fl/client_app.py`, `src/fl/server_app.py` | simulation Flower |
| `src/fl/baselines.py` | bornes centralisé et local-seul |
| `dashboard/app.py` | dashboard Streamlit |
| `docs/resultats.md` | tableau croisé et discussion |
| `docs/superpowers/specs/` | document de conception |

## Résultats

Voir `docs/resultats.md`.
```

- [ ] **Step 5: Versionner les résultats pré-calculés**

Vérifier que `.gitignore` ne contient **pas** `mlruns/` (le prof doit récupérer les
résultats avec le dépôt).

Run: `grep -n mlruns .gitignore || echo "mlruns n'est pas ignoré : correct"`

- [ ] **Step 6: Vérification finale complète**

Run: `docker compose --profile train run --rm trainer pytest -v`
Expected: tous les tests PASS.

Run: `docker compose down && docker compose up -d && sleep 20 && curl -s -o /dev/null -w "mlflow:%{http_code}\n" http://localhost:5000 && curl -s -o /dev/null -w "dashboard:%{http_code}\n" http://localhost:8502`
Expected: `mlflow:200` et `dashboard:200`.

Ouvrir les deux URL et vérifier que les quatre onglets sont peuplés — c'est exactement
ce que verra le prof.

- [ ] **Step 7: Commit final**

```bash
git add README.md docs scripts/export_table.py mlruns
git commit -m "Tâche 14 : livrables (tableau croisé, discussion, README de démonstration)"
```

---

## Vérification de couverture du plan

| Exigence du sujet | Tâche |
|---|---|
| Partition non-IID Dirichlet, 5-10 clients | 3 |
| FedAvg (agrégation simple des poids) | 8, 9 |
| FedProx (terme proximal) | 10 |
| Ablation : faire varier alpha | 12 |
| Comparaison au centralisé (borne sup) | 7 |
| Comparaison au local-seul (borne inf) | 11 |
| Nombre de rounds pour converger | 12 |
| Dashboard de suivi | 13 |
| Tableau croisé algorithme × alpha | 13, 14 |
| Discussion : à partir de quel alpha ? | 14 |
| Flower | 9 |
| Docker Compose pour le prof | 1, 14 |
| MLflow | 6, 12, 13 |
