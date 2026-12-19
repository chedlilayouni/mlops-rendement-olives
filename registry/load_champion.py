"""TP4 - Charge le modèle « champion » depuis le registry et fait une prédiction.

Usage : python registry/load_champion.py
"""
import os

import mlflow
import pandas as pd

URI = "models:/rendement-olives@champion"

EXEMPLE = pd.DataFrame([{
    "age_arbres": 40, "densite_arbres_ha": 100, "pluie_mm": 320.0,
    "temperature_moy_c": 19.5, "engrais_kg_ha": 120.0, "irrigation": 1,
    "taille_annuelle": 1, "region": "Sousse", "variete": "Chemlali",
    "type_sol": "limoneux", "annee_charge": "forte",
}])


def main() -> None:
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    modele = mlflow.sklearn.load_model(URI)
    print(f"Modèle chargé : {URI}")
    print(f"Rendement prédit : {modele.predict(EXEMPLE)[0]:.2f} kg/arbre")


if __name__ == "__main__":
    main()
