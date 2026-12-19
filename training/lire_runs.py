"""TP3 - Lit les runs de l'expérience et les compare (meilleur RMSE en premier).

Usage : python training/lire_runs.py
"""
import os

import mlflow

from features import EXPERIENCE


def main() -> None:
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    runs = mlflow.search_runs(
        experiment_names=[EXPERIENCE],
        filter_string="metrics.rmse > 0",
        order_by=["metrics.rmse ASC"],
    )
    if runs.empty:
        print("Aucun run : lancez d'abord training/train_mlflow.py")
        return
    colonnes = ["run_id", "tags.mlflow.runName", "metrics.rmse", "metrics.mae", "metrics.r2"]
    print(runs[colonnes].round(3).to_string(index=False))
    meilleur = runs.iloc[0]
    print(f"\nMeilleur modèle : {meilleur['tags.mlflow.runName']} "
          f"(run {meilleur['run_id']}, RMSE={meilleur['metrics.rmse']:.2f})")


if __name__ == "__main__":
    main()
