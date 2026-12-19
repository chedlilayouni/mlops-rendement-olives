"""TP6 - Entraînement rapide pour la CI (et l'image Docker si aucun modèle n'est fourni).

Ne dépend pas d'un serveur MLflow : entraîne le modèle retenu (Gradient Boosting),
vérifie un seuil de qualité, puis écrit api/model/model.joblib + metadata.json.

Usage : python ci/entrainer_ci.py [--seuil-r2 0.80]
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "training"))
sys.path.insert(0, str(RACINE / "data"))

from features import DONNEES, SEED, charger_donnees, construire_pipeline  # noqa: E402

DOSSIER = RACINE / "api" / "model"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seuil-r2", type=float, default=0.80)
    args = parser.parse_args()

    if not DONNEES.exists():
        from generate_data import main as generer  # noqa: E402

        sys.argv = [sys.argv[0]]
        generer()

    X_train, X_test, y_train, y_test = charger_donnees()
    pipe = construire_pipeline(
        GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=4, random_state=SEED)
    )
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    r2 = r2_score(y_test, pred)
    rmse = mean_squared_error(y_test, pred) ** 0.5
    print(f"CI : R2={r2:.3f}  RMSE={rmse:.2f}")
    if r2 < args.seuil_r2:
        raise SystemExit(f"Qualité insuffisante : R2={r2:.3f} < {args.seuil_r2}")

    DOSSIER.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, DOSSIER / "model.joblib")
    (DOSSIER / "metadata.json").write_text(json.dumps({
        "nom": "rendement-olives",
        "version": "ci",
        "source": "ci/entrainer_ci.py",
        "r2_test": round(r2, 4),
        "rmse_test": round(rmse, 4),
        "exporte_le": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, indent=2), encoding="utf-8")
    print(f"Modèle écrit dans {DOSSIER}")


if __name__ == "__main__":
    main()
