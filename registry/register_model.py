"""TP4 - Enregistre le meilleur run (plus petit RMSE) dans le Model Registry
et lui donne l'alias « champion ».

Usage : python registry/register_model.py
"""
import os

import mlflow
from mlflow import MlflowClient

EXPERIENCE = "rendement-olives"
NOM_MODELE = "rendement-olives"
ALIAS = "champion"


def main() -> None:
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    runs = mlflow.search_runs(
        experiment_names=[EXPERIENCE],
        filter_string="metrics.rmse > 0",
        order_by=["metrics.rmse ASC"],
        max_results=1,
    )
    if runs.empty:
        raise SystemExit("Aucun run : lancez d'abord training/train_mlflow.py")

    meilleur = runs.iloc[0]
    run_id = meilleur["run_id"]
    version = mlflow.register_model(f"runs:/{run_id}/model", NOM_MODELE)

    client = MlflowClient()
    client.set_registered_model_alias(NOM_MODELE, ALIAS, version.version)
    client.set_model_version_tag(NOM_MODELE, version.version, "rmse", f"{meilleur['metrics.rmse']:.3f}")
    client.set_model_version_tag(NOM_MODELE, version.version, "run_name", meilleur["tags.mlflow.runName"])
    print(f"{NOM_MODELE} v{version.version} ({meilleur['tags.mlflow.runName']}, "
          f"RMSE={meilleur['metrics.rmse']:.2f}) -> alias @{ALIAS}")


if __name__ == "__main__":
    main()
