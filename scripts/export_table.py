"""Exporte les livrables du sujet depuis MLflow vers CSV et Markdown.

Produit dans docs/ :
  - tableau_croise.csv / .md  : algorithme x alpha (accuracy, stabilite, rounds)
  - comparaison_fedprox.csv   : ecart FedProx - FedAvg par alpha
"""
from pathlib import Path

import pandas as pd

from fl.lecture_mlflow import charger_runs, tableau_croise

SORTIE = Path("/app/docs")


def _vers_markdown(table: pd.DataFrame) -> str:
    """Petit formateur Markdown maison : evite une dependance a `tabulate`."""
    colonnes = list(table.columns)
    lignes = ["| " + " | ".join(colonnes) + " |",
              "|" + "|".join("---" for _ in colonnes) + "|"]
    for _, ligne in table.iterrows():
        cellules = []
        for valeur in ligne:
            if isinstance(valeur, float):
                cellules.append("" if valeur != valeur else f"{valeur:.4f}")
            else:
                cellules.append(str(valeur))
        lignes.append("| " + " | ".join(cellules) + " |")
    return "\n".join(lignes)


def main() -> None:
    runs = charger_runs()
    if runs.empty:
        raise SystemExit("Aucun run dans MLflow — lancer scripts/run_grid.py d'abord.")

    SORTIE.mkdir(exist_ok=True)

    # --- Tableau croise algorithme x alpha ---
    table = tableau_croise(runs[runs["phase"] != "mu_sweep"])
    # NaN = cible jamais atteinte : on l'ecrit "> R" plutot que de laisser un vide.
    rounds_max = int(runs["rounds"].max()) if "rounds" in runs else 0
    table["rounds_convergence"] = table["rounds_medians"].apply(
        lambda valeur: f"> {rounds_max}" if valeur != valeur else f"{valeur:.0f}"
    )
    table = table.drop(columns=["rounds_medians"])

    table.to_csv(SORTIE / "tableau_croise.csv", index=False)
    (SORTIE / "tableau_croise.md").write_text(_vers_markdown(table), encoding="utf-8")

    print("=== Tableau croise algorithme x alpha ===")
    print(table.to_string(index=False))

    # --- Ecart FedProx - FedAvg, la reponse a la question du sujet ---
    grille = tableau_croise(runs[runs["phase"] == "grid"])
    methodes = set(grille["methode"]) if not grille.empty else set()
    if {"fedavg", "fedprox"}.issubset(methodes):
        accuracy = grille.pivot(index="alpha", columns="methode", values="accuracy_moyenne")
        ecart_type = grille.pivot(index="alpha", columns="methode", values="accuracy_ecart_type")
        stab = grille.pivot(index="alpha", columns="methode", values="stabilite_moyenne")

        comparaison = pd.DataFrame({
            "fedavg": accuracy["fedavg"],
            "fedprox": accuracy["fedprox"],
            "ecart_accuracy": accuracy["fedprox"] - accuracy["fedavg"],
            # Critere de significativite : l'ecart depasse la somme des ecarts-types
            # inter-seeds des deux methodes.
            "seuil_significativite": ecart_type["fedavg"] + ecart_type["fedprox"],
            "gain_stabilite": stab["fedavg"] - stab["fedprox"],
        })
        comparaison["significatif"] = (
            comparaison["ecart_accuracy"] > comparaison["seuil_significativite"]
        )
        comparaison.to_csv(SORTIE / "comparaison_fedprox.csv")
        (SORTIE / "comparaison_fedprox.md").write_text(
            _vers_markdown(comparaison.reset_index()), encoding="utf-8")

        print("\n=== FedProx vs FedAvg par alpha ===")
        print(comparaison.to_string())
    else:
        print("\n(phase `grid` incomplete : comparaison FedProx/FedAvg non generee)")

    print(f"\nEcrit dans {SORTIE}")


if __name__ == "__main__":
    main()
