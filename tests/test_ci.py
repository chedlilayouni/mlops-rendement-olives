"""TP6 - Tests lancés par la CI : données, qualité du modèle, artefacts."""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import r2_score

from training.features import CIBLE, DONNEES, FEATURES, charger_donnees

RACINE = Path(__file__).resolve().parents[1]
DOSSIER_MODELE = RACINE / "api" / "model"


def test_donnees_presentes_et_coherentes():
    df = pd.read_csv(DONNEES)
    assert len(df) >= 1000
    assert set(FEATURES + [CIBLE]).issubset(df.columns)
    assert (df[CIBLE] > 0).all()
    assert df[CIBLE].isna().sum() == 0


def test_artefacts_modele():
    assert (DOSSIER_MODELE / "model.joblib").exists()
    meta = json.loads((DOSSIER_MODELE / "metadata.json").read_text(encoding="utf-8"))
    assert "version" in meta


def test_qualite_modele():
    _, X_test, _, y_test = charger_donnees()
    modele = joblib.load(DOSSIER_MODELE / "model.joblib")
    assert r2_score(y_test, modele.predict(X_test)) > 0.80


def test_modele_gere_valeurs_manquantes():
    _, X_test, _, _ = charger_donnees()
    X = X_test.head(5).copy()
    X["pluie_mm"] = None
    pred = joblib.load(DOSSIER_MODELE / "model.joblib").predict(X)
    assert len(pred) == 5
