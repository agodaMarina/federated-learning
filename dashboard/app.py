"""Dashboard de suivi — livrable "application de demonstration" du sujet.

Quatre vues : heterogeneite, convergence, tableau croise, FedProx vs FedAvg.
Les donnees proviennent EXCLUSIVEMENT de MLflow.
"""
import pandas as pd
import streamlit as st

from fl.datasets import charger_mnist, etiquettes_de
from fl.lecture_mlflow import charger_runs, historique_accuracy, tableau_croise
from fl.partition import partition_dirichlet
from fl.viz import figure_heatmap, matrice_clients_classes

st.set_page_config(page_title="FedAvg vs FedProx (non-IID)", layout="wide")


@st.cache_data(ttl=60)
def runs_en_cache() -> pd.DataFrame:
    """60 s de cache : le dashboard suit une grille en cours sans la marteler."""
    return charger_runs()


@st.cache_data(ttl=60)
def courbe_en_cache(run_id: str) -> pd.DataFrame:
    return historique_accuracy(run_id)


st.title("FedAvg vs FedProx sur donnees non-IID")
st.caption(
    "MNIST partitionne par Dirichlet(alpha), 10 clients, 5 tires par round. "
    "Comparaison encadree par les bornes centralise (superieure) et local-seul "
    "(inferieure)."
)

if st.button("Rafraichir"):
    st.cache_data.clear()

runs = runs_en_cache()
if runs.empty:
    st.warning(
        "Aucun run termine dans MLflow. Lancer : `docker compose --profile train "
        "run --rm trainer python scripts/run_grid.py`"
    )
    st.stop()

st.caption(f"{len(runs)} run(s) termine(s) — MLflow : http://localhost:5000")

onglets = st.tabs(
    ["Heterogeneite", "Convergence", "Tableau croise", "FedProx vs FedAvg"]
)

# --- 1. A quoi ressemble alpha --------------------------------------------------
with onglets[0]:
    st.subheader("Ce que signifie alpha")
    colonne_gauche, colonne_droite = st.columns([1, 3])
    with colonne_gauche:
        alpha = st.select_slider("alpha", options=[0.05, 0.1, 0.5, 1.0, 10.0], value=0.05)
        nb_clients = st.slider("Nombre de clients", 3, 20, 10)

    train, _ = charger_mnist("/data")
    etiquettes = etiquettes_de(train)
    indices = partition_dirichlet(etiquettes, nb_clients, alpha, seed=0)
    matrice = matrice_clients_classes(indices, etiquettes)

    with colonne_droite:
        st.pyplot(figure_heatmap(matrice, alpha))

    tailles = matrice.sum(axis=1)
    dominante = (matrice.max(axis=1) / tailles).mean()
    mesure_1, mesure_2, mesure_3 = st.columns(3)
    mesure_1.metric("Classe dominante par client", f"{dominante:.1%}",
                    help="10 % correspondrait a une repartition parfaitement IID.")
    mesure_2.metric("Plus petit client", f"{tailles.min():,} images")
    mesure_3.metric("Plus gros client", f"{tailles.max():,} images")
    st.caption(
        "Plus la classe dominante pese lourd, plus les clients sont specialises — "
        "et plus leurs mises a jour divergent lors de l'agregation."
    )

# --- 2. Les courbes de convergence ----------------------------------------------
with onglets[1]:
    st.subheader("Courbes de convergence")
    alphas = sorted(runs["alpha"].dropna().unique())
    if not alphas:
        st.info("Aucun run federe termine pour l'instant.")
    else:
        alpha_choisi = st.selectbox("alpha", alphas, index=0)
        selection = runs[
            (runs["alpha"] == alpha_choisi) | (runs["methode"] == "centralise")
        ]

        courbes = []
        for _, run in selection.iterrows():
            historique = courbe_en_cache(run["run_id"])
            if historique.empty:
                continue
            historique = historique.copy()
            historique["methode"] = run["methode"]
            courbes.append(historique)

        if courbes:
            toutes = pd.concat(courbes)
            moyenne = (
                toutes.groupby(["round", "methode"])["test_accuracy"].mean().unstack()
            )
            st.line_chart(moyenne, height=420)
            st.caption(
                "Moyenne sur les seeds. Le centralise est identique a tous les alpha "
                "(il ne partitionne pas) : c'est la borne superieure."
            )

# --- 3. Le tableau croise, livrable du sujet ------------------------------------
with onglets[2]:
    st.subheader("Algorithme x degre d'heterogeneite")
    table = tableau_croise(runs[runs["phase"] != "mu_sweep"])
    st.dataframe(
        table.style.format(
            {
                "accuracy_moyenne": "{:.4f}",
                "accuracy_ecart_type": "{:.4f}",
                "stabilite_moyenne": "{:.4f}",
                "rounds_medians": "{:.0f}",
            }
        ),
        use_container_width=True,
    )
    st.caption(
        "`rounds_medians` vide = la cible de convergence n'a jamais ete atteinte. "
        "`accuracy_ecart_type` = dispersion entre seeds ; `stabilite_moyenne` = "
        "dispersion entre rounds a l'interieur d'un run (la derive client)."
    )

    balayage = runs[runs["phase"] == "mu_sweep"]
    if not balayage.empty:
        st.subheader("Balayage de mu (a l'heterogeneite la plus severe)")
        st.dataframe(
            balayage[["run_name", "mu", "final_accuracy", "stabilite", "rounds_to_target"]]
            .sort_values("mu"),
            use_container_width=True,
        )

# --- 4. La reponse a la question du sujet ---------------------------------------
with onglets[3]:
    st.subheader("A partir de quel alpha FedProx depasse-t-il FedAvg ?")
    grille = runs[runs["phase"] == "grid"]
    table = tableau_croise(grille) if not grille.empty else pd.DataFrame()

    if not table.empty and {"fedavg", "fedprox"}.issubset(set(table["methode"])):
        pivot_accuracy = table.pivot(index="alpha", columns="methode",
                                     values="accuracy_moyenne")
        pivot_stabilite = table.pivot(index="alpha", columns="methode",
                                      values="stabilite_moyenne")

        comparaison = pd.DataFrame({
            "ecart_accuracy": pivot_accuracy["fedprox"] - pivot_accuracy["fedavg"],
            "gain_stabilite": pivot_stabilite["fedavg"] - pivot_stabilite["fedprox"],
        })

        gauche, droite = st.columns(2)
        with gauche:
            st.markdown("**Ecart d'accuracy** (positif = FedProx meilleur)")
            st.bar_chart(comparaison["ecart_accuracy"])
        with droite:
            st.markdown("**Gain de stabilite** (positif = FedProx oscille moins)")
            st.bar_chart(comparaison["gain_stabilite"])

        st.dataframe(comparaison.style.format("{:.4f}"), use_container_width=True)
        st.caption(
            "L'hypothese du papier de Li et al. : l'avantage de FedProx croit quand "
            "alpha diminue. Sur MNIST, l'effet attendu porte davantage sur la "
            "stabilite du plateau que sur le plafond d'accuracy."
        )
    else:
        st.info("Lancer la phase `grid` pour remplir cette vue.")
