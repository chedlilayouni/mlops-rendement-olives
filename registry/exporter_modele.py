"""TP4 - Exporte le modèle « champion » du registry vers api/model/.

L'API et l'image Docker n'ont ainsi pas besoin d'un serveur MLflow :
elles chargent api/model/model.joblib et lisent api/model/metadata.json.

Usage : python registry/exporter_modele.py
"""
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
from mlflow import MlflowClient

NOM_MODELE = "rendement-olives"
ALIAS = "champion"
DOSSIER = Path(__file__).resolve().parents[1] / "api" / "model"


def main() -> None:
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    version = MlflowClient().get_model_version_by_alias(NOM_MODELE, ALIAS)
    modele = mlflow.sklearn.load_model(f"models:/{NOM_MODELE}@{ALIAS}")

    DOSSIER.mkdir(parents=True, exist_ok=True)
    joblib.dump(modele, DOSSIER / "model.joblib")
    metadata = {
        "nom": NOM_MODELE,
        "version": str(version.version),
        "alias": ALIAS,
        "run_id": version.run_id,
        "source": "mlflow-registry",
        "exporte_le": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (DOSSIER / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Modèle v{version.version} exporté dans {DOSSIER}")


if __name__ == "__main__":
    main()
