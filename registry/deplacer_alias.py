"""TP4 - Déplace l'alias « champion » vers une autre version (promotion / retour arrière).

Usage : python registry/deplacer_alias.py <version> [alias]
"""
import os
import sys

import mlflow
from mlflow import MlflowClient

NOM_MODELE = "rendement-olives"


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage : python registry/deplacer_alias.py <version> [alias]")
    version, alias = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "champion")
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    client = MlflowClient()
    client.set_registered_model_alias(NOM_MODELE, alias, version)
    for v in client.search_model_versions(f"name='{NOM_MODELE}'"):
        detail = client.get_model_version(NOM_MODELE, v.version)  # contient les alias
        print(f"v{v.version:>3}  alias={detail.aliases}  run={v.run_id}")


if __name__ == "__main__":
    main()
