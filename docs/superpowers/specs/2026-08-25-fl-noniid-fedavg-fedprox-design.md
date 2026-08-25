# FedAvg vs FedProx sur données non-IID — Design

*Projet final, séance 7 « Federated Learning ». Date : 2026-08-25.*

## 1. Objectif

Simuler un entraînement fédéré entre clients dont les données MNIST sont réparties de
façon non-IID par partition de Dirichlet(α), comparer **FedAvg** et **FedProx**, et les
encadrer par deux bornes de référence : **centralisé** (borne supérieure) et
**local-seul** (borne inférieure).

Question à laquelle le projet doit répondre :
**à partir de quel niveau d'hétérogénéité FedProx surpasse-t-il significativement FedAvg ?**

## 2. Contrainte de premier ordre

Marina doit pouvoir défendre chaque ligne à l'oral. Conséquences architecturales :

- Les trois mécanismes centraux sont **écrits à la main**, jamais délégués au framework :
  1. la partition de Dirichlet par classe,
  2. l'agrégation pondérée `w_{t+1} = Σ_k (n_k/n) · w^k_t`,
  3. le terme proximal `(μ/2)·‖w − w_t‖²`.
- Flower orchestre (sélection des clients, transport des poids, boucle de rounds) ;
  il ne cache aucune des trois formules ci-dessus.
- Modules courts, une responsabilité chacun, commentés en français.
- Construction en 10 étapes, chacune vérifiable et expliquée avant la suivante.

## 3. Environnement

Machine sans GPU, 16 cœurs, RAM libre faible (~4 Go). Rien n'est installé localement
(`torch` et `flwr` absents). **Tout le développement se fait dans Docker dès l'étape 1.**

## 4. Architecture

```
new-fl-noniid/
├── docker-compose.yml
├── Dockerfile                 # une image, trois usages
├── requirements.txt
├── conf/default.yaml          # tous les hyperparamètres, un seul endroit
├── src/fl/
│   ├── config.py              # chargement + validation de la config
│   ├── datasets.py            # MNIST : chargement, tenseurs, test set global
│   ├── partition.py           # ★ partition de Dirichlet(α) par classe
│   ├── models.py              # petit CNN
│   ├── train.py               # ★ boucle locale + terme proximal, évaluation
│   ├── strategies.py          # ★ agrégation pondérée explicite (FedAvg / FedProx)
│   ├── client_app.py          # ClientApp Flower
│   ├── server_app.py          # ServerApp Flower
│   ├── baselines.py           # centralisé + local-seul
│   ├── tracking.py            # wrapper MLflow (params, métriques par round, artefacts)
│   └── metrics.py             # accuracy finale, rounds_to_target
├── scripts/
│   ├── run_single.py          # un run = une config
│   ├── run_grid.py            # grille d'ablation complète
│   └── export_table.py        # MLflow → tableau croisé CSV/Markdown
├── dashboard/app.py           # Streamlit
├── mlruns/                    # mlflow.db (SQLite) + artifacts/, versionnés
├── tests/
└── README.md                  # mode d'emploi pour le prof
```

### Services Docker

| Service | Démarre avec `up` | Rôle | Port |
|---|---|---|---|
| `mlflow` | oui | serveur de tracking, backend SQLite `/mlruns/mlflow.db` | 5000 |
| `dashboard` | oui | Streamlit, lit MLflow | 8502 |
| `trainer` | **non** (profil `train`) | lance les expériences à la demande | — |

`docker compose up` → le prof voit en ~30 s l'UI MLflow (`:5000`) et le dashboard (`:8502`) **déjà peuplés**
par les résultats pré-calculés versionnés dans `mlruns/`.
`docker compose --profile train run --rm trainer python scripts/run_grid.py` → tout rejouer.

Décisions techniques assumées :

- **Une seule image** pour les trois services (une chose à comprendre au lieu de trois ;
  contrepartie : le service `mlflow` embarque PyTorch qu'il n'utilise pas).
- **PyTorch CPU-only** via `--index-url https://download.pytorch.org/whl/cpu`
  (sinon ~2,5 Go de CUDA inutile).
- **MNIST téléchargé au build** dans l'image → `up` fonctionne sans réseau.
- **MLflow en backend SQLite** (`mlruns/mlflow.db`), artefacts dans `mlruns/artifacts/`.
  Le *file store* était le choix initial, mais MLflow 3.15 le refuse au démarrage
  (« maintenance mode »). SQLite tient dans un seul fichier : la portabilité visée est
  préservée. *Piège à gérer* : MLflow écrit des chemins d'artefacts absolus — le chemin
  doit être identique au build et chez le prof (`/mlruns`).
- **Conteneurs sous l'UID de l'utilisateur** (`user: "${HOST_UID:-0}:${HOST_GID:-0}"`,
  alimenté par `.env`) : sans cela, `mlruns/` appartient à `root` sur l'hôte et n'est plus
  versionnable sans `sudo`. Repli sur `root` si `.env` est absent (cas du prof qui clone).
- **Dashboard publié sur 8502** (et non 8501) : un autre projet occupe 8501 sur la machine
  de développement. Le conteneur écoute toujours sur 8501 en interne.
- **Plafonds Ray** dès le départ (RAM libre faible) : `client_resources` limité,
  `shm_size` fixé dans compose.

## 5. Flux d'un round fédéré

1. Le serveur tire un sous-ensemble de clients (`fraction_fit`).
2. Il envoie `w_t` **et** `mu` dans la config du round.
3. Chaque client entraîne `E` époques sur sa partition Dirichlet ; si `mu > 0`, la perte
   devient `L_local(w) + (μ/2)·‖w − w_t‖²`.
4. Chaque client renvoie `(w^k, n_k)`.
5. La stratégie agrège par moyenne pondérée par `n_k`.
6. Le serveur évalue `w_{t+1}` sur le **test set global** (identique pour toutes les
   méthodes — c'est ce qui rend la comparaison valide).
7. Une ligne de métriques est loggée dans MLflow avec `step=round`.

**FedProx = FedAvg + un terme dans la perte.** `μ = 0` doit redonner FedAvg à l'identique
(c'est un test unitaire, cf. §9).

## 6. Hyperparamètres de référence (`conf/default.yaml`)

| Paramètre | Valeur |
|---|---|
| dataset | MNIST (60 000 train / 10 000 test) |
| modèle | CNN : conv(1→16,3×3) → ReLU → conv(16→32,3×3) → ReLU → maxpool(2) → fc(4608→64) → ReLU → fc(64→10) |
| clients | 10 |
| `fraction_fit` | 0.5 (5 clients tirés par round) |
| rounds `R` | 50 |
| époques locales `E` | 2 |
| batch size | 32 |
| optimiseur | SGD, lr 0.01, momentum 0.9 |
| α (Dirichlet) | 0.1, 0.5, 1.0, 10.0 |
| μ (FedProx) | balayage 0.001 / 0.01 / 0.1 / 1.0 à α = 0.1, puis μ retenu figé pour la grille |
| seeds | 0, 1, 2 (moyenne ± écart-type) |

Les 3 seeds sont ce qui permet de répondre au mot **« significativement »** de la question
finale au lieu de comparer deux courbes bruitées.

## 7. Équité du budget de calcul

Piège n°1 signalé par le cours. Règles :

- **FedAvg et FedProx** partagent strictement le même `R`, `fraction_fit`, `E`, lr et seed
  — donc les **mêmes clients tirés aux mêmes rounds**. Seul `μ` diffère.
- **Unité de budget** : par round, 5 clients × 2 époques × ~6 000 échantillons ≈ 60 000
  échantillons traités = **1 époque MNIST**. Donc *1 round fédéré ≡ 1 époque centralisée*
  en volume de données traitées.
- **Centralisé** : 50 époques sur le jeu complet, une mesure par époque, l'époque jouant
  le rôle du round sur les courbes. Budget égal à 50 rounds fédérés.
- **Local-seul** : chaque client accumule en moyenne `R × fraction_fit × E = 50` époques
  sur sa propre partition, avec une mesure toutes les 1 époque → 50 points comparables.
  Métrique reportée : moyenne non pondérée de l'accuracy des 10 clients sur le test set
  global (l'écart-type inter-clients est loggé, il est très parlant à α faible).

## 8. Métriques et définitions

- `final_accuracy` : accuracy de test au dernier round, moyennée sur les 3 seeds.
- `rounds_to_target` : **premier round où la moyenne glissante sur 3 rounds de l'accuracy
  de test atteint 95 % de l'accuracy finale du centralisé**. Le centralisé ne dépendant
  pas de α, la cible est un nombre unique pour tout le tableau. Si jamais atteinte : `> R`.
- `accuracy_gap = accuracy(FedProx) − accuracy(FedAvg)` par α : c'est la courbe qui
  répond directement à la question du sujet.

## 9. Tests (`pytest`)

Trois tests qui valent aussi comme preuve de compréhension :

1. **Partition** : conserve tous les échantillons, sans recouvrement, déterministe à seed
   fixé, et la concentration par client augmente quand α diminue.
2. **Agrégation** : sur un cas calculable à la main (2 clients, poids scalaires, tailles
   inégales), la moyenne pondérée donne exactement la valeur attendue.
3. **`μ = 0` ⇒ FedProx ≡ FedAvg** : mêmes poids en sortie, à la tolérance numérique près.

## 10. MLflow — source de vérité unique

Pas de `results/*.json` en parallèle : deux sources de vérité = deux occasions de diverger.

| Quoi | Comment |
|---|---|
| Expérience | `mnist-noniid` |
| Run | une config, nommée `fedprox_alpha0.1_mu0.01_seed2` |
| Params | `method, alpha, mu, seed, num_clients, rounds, local_epochs, lr, batch_size, fraction_fit, model` |
| Métriques par round | `test_accuracy`, `test_loss` avec `step=round` → fabrique les courbes |
| Métriques finales | `final_accuracy`, `rounds_to_target` |
| Artefacts | heatmap de la partition Dirichlet, config YAML figée, courbe PNG |
| Tags | `phase = grid \| mu_sweep \| baseline` |

## 11. Dashboard Streamlit

Quatre vues, alimentées par `mlflow.search_runs()` :

1. **Partition** : heatmap clients × classes, curseur sur α — pour *voir* ce que α signifie.
2. **Convergence** : accuracy vs round, courbes superposables par méthode, bande
   d'écart-type sur les seeds.
3. **Tableau croisé** α × méthode : accuracy finale et `rounds_to_target`.
4. **Écart FedProx − FedAvg** en fonction de α : la réponse graphique à la question du sujet.

Deux angles de démo complémentaires : MLflow pour le suivi d'expériences (angle MLOps),
Streamlit pour la lecture scientifique.

## 12. Livrables

- Tableau croisé algorithme × α (accuracy finale + rounds de convergence).
- Courbes de convergence par méthode et par niveau d'hétérogénéité.
- Discussion écrite : seuil de α à partir duquel FedProx bat significativement FedAvg.
- `README.md` : démarrage en une commande pour le prof.

## 13. Ordre de construction

1. Squelette Docker : image de base, `compose up` → UI MLflow vide qui répond sur `:5000`.
2. Partition de Dirichlet + heatmap loggée comme artefact → **on voit α**.
3. Modèle CNN + boucle d'entraînement locale.
4. Baseline centralisée → **première courbe dans MLflow**.
5. Flower : `ClientApp`/`ServerApp` + FedAvg, à un seul α.
6. Terme proximal → FedProx (+ test `μ = 0 ⇒ FedAvg`).
7. Baseline local-seul.
8. `run_grid.py` : grille complète, balayage μ, 3 seeds.
9. Dashboard Streamlit branché sur MLflow.
10. Tableau croisé, discussion, `README` de démo.

Chaque étape : explication → exécution dans le conteneur → sortie visible → validation.

## 14. Risques identifiés

| Risque | Mitigation |
|---|---|
| Ray + Docker avec ~4 Go libres → OOM à l'étape 5 | plafonner `client_resources`, fixer `shm_size`, réduire les clients concurrents |
| Chemins d'artefacts MLflow absolus non portables | chemin `/mlruns` identique partout, vérifié à l'étape 1 |
| Image trop lourde | wheels CPU-only, `python:3.12-slim`, `--no-cache-dir` |
| Versions `flwr`/`torch` | figées à l'étape 1 **après résolution réelle** dans le conteneur, jamais devinées |
| Grille longue sur CPU | ordre de construction donnant un projet démontrable dès l'étape 5 |

## 15. Extension optionnelle

CIFAR-10 sur une grille réduite, si le temps le permet. Le code est paramétré par dataset
dès le départ ; aucune refonte nécessaire.

## 16. Écarts constatés à l'exécution (journal)

| Date | Constat | Décision |
|---|---|---|
| 2026-08-25 | MLflow 3.15.1 refuse le file store (« maintenance mode ») | bascule sur SQLite `mlruns/mlflow.db`, artefacts dans `mlruns/artifacts/` |
| 2026-08-25 | Port 8501 occupé par un autre projet de la machine | dashboard publié sur 8502 (interne inchangé) |
| 2026-08-25 | Conteneurs root → `mlruns/` non versionnable sans sudo | `user: "${HOST_UID:-0}:${HOST_GID:-0}"` via `.env` |
| 2026-08-25 | flwr 1.34.0 : `flwr.client.ClientApp is flwr.clientapp.ClientApp` → True | l'API `server_fn`/`ServerAppComponents` du plan reste valide |
| 2026-08-25 | `flwr.serverapp.strategy` fournit un `FedProx` natif | non utilisé : le terme proximal doit rester visible dans notre code |
| 2026-08-25 | MLflow 3.15 rejette l'en-tête `Host: mlflow:5000` (anti-DNS-rebinding) | `--allowed-hosts mlflow:5000,mlflow,localhost,...` plutôt que `--disable-security-middleware` |
| 2026-08-25 | Bruit MLflow : `getpwuid` (UID sans entrée passwd) et GitPython absent | `USER` et `GIT_PYTHON_REFRESH=quiet` dans l'environnement des conteneurs |
| 2026-08-25 | Centralisé à 98.9 % dès 3 époques : MNIST est facile | cible de convergence ≈ 0.94 ; risque que l'écart FedProx−FedAvg soit dans le bruit — arbitrage à la tâche 9 sur la base de FedAvg à α=0.1 (leviers : E, α=0.05, CIFAR-10) |
