"""TP3 - Même entraînement, mais suivi automatique avec mlflow.sklearn.autolog().

Usage : python training/train_autolog.py
"""
import os

import mlflow
from sklearn.ensemble import RandomForestRegressor

from features import EXPERIENCE, SEED, charger_donnees, construire_pipeline


def main() -> None:
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(EXPERIENCE)
    mlflow.sklearn.autolog(log_input_examples=True)

    X_train, X_test, y_train, y_test = charger_donnees()
    with mlflow.start_run(run_name="random_forest_autolog"):
        pipe = construire_pipeline(
            RandomForestRegressor(n_estimators=300, max_depth=15, random_state=SEED, n_jobs=-1)
        )
        pipe.fit(X_train, y_train)
        # score() sur le test est enregistré automatiquement (metric "..._score_X_test")
        r2 = pipe.score(X_test, y_test)
        print(f"R2 test (autolog) = {r2:.3f}")


if __name__ == "__main__":
    main()
