"""TP3 - Entraîne et compare plusieurs modèles, suivis par MLflow.

Chaque essai = un run MLflow avec ses paramètres, ses métriques (RMSE, MAE, R2
sur le jeu de test) et le modèle complet (préparation + régresseur).

Usage : python training/train_mlflow.py
Serveur : variable MLFLOW_TRACKING_URI (sinon base locale sqlite:///mlflow.db).
"""
import os

import mlflow
import numpy as np
from mlflow.models import infer_signature
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from features import EXPERIENCE, SEED, charger_donnees, construire_pipeline

ESSAIS = [
    ("ridge", Ridge, {"alpha": 1.0}),
    ("random_forest", RandomForestRegressor, {"n_estimators": 200, "max_depth": 12, "random_state": SEED, "n_jobs": -1}),
    ("gradient_boosting", GradientBoostingRegressor, {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 4, "random_state": SEED}),
    ("gradient_boosting_profond", GradientBoostingRegressor, {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 6, "random_state": SEED}),
]


def evaluer(y_vrai, y_pred) -> dict:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_vrai, y_pred))),
        "mae": float(mean_absolute_error(y_vrai, y_pred)),
        "r2": float(r2_score(y_vrai, y_pred)),
    }


def main() -> None:
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(EXPERIENCE)
    X_train, X_test, y_train, y_test = charger_donnees()

    for nom, classe, params in ESSAIS:
        with mlflow.start_run(run_name=nom):
            pipe = construire_pipeline(classe(**params))
            pipe.fit(X_train, y_train)
            metriques = evaluer(y_test, pipe.predict(X_test))

            mlflow.set_tag("algorithme", classe.__name__)
            mlflow.log_params(params)
            mlflow.log_params({"n_train": len(X_train), "n_test": len(X_test)})
            mlflow.log_metrics(metriques)
            mlflow.sklearn.log_model(
                pipe,
                artifact_path="model",
                signature=infer_signature(X_train, pipe.predict(X_train.head())),
                input_example=X_train.head(3),
            )
            print(f"{nom:28s} RMSE={metriques['rmse']:.2f}  MAE={metriques['mae']:.2f}  R2={metriques['r2']:.3f}")


if __name__ == "__main__":
    main()
