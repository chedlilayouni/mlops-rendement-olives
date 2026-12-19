"""TP4 - API FastAPI de prédiction du rendement des oliveraies.

Routes :
  GET  /health   état de l'API et du modèle
  POST /predict  rendement prédit (kg d'olives par arbre) pour une parcelle

Lancement : uvicorn api.app:app --reload
"""
import json
import os
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

DOSSIER_MODELE = Path(os.getenv("MODEL_DIR", Path(__file__).resolve().parent / "model"))


def charger_modele():
    chemin = DOSSIER_MODELE / "model.joblib"
    if not chemin.exists():
        return None, {}
    meta_path = DOSSIER_MODELE / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return joblib.load(chemin), meta


modele, metadata = charger_modele()

app = FastAPI(
    title="API Rendement Oliveraies",
    description="Prédit le rendement (kg/arbre) d'une parcelle d'oliviers.",
    version="1.0.0",
)


class Parcelle(BaseModel):
    """Caractéristiques d'une parcelle pour une campagne."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "region": "Sousse", "variete": "Chemlali", "type_sol": "limoneux",
                "age_arbres": 40, "densite_arbres_ha": 100, "pluie_mm": 320,
                "temperature_moy_c": 19.5, "engrais_kg_ha": 120, "irrigation": 1,
                "taille_annuelle": 1, "annee_charge": "forte",
            }
        },
    )

    region: Literal["Nabeul", "Sousse", "Monastir", "Mahdia", "Kairouan", "Sfax"]
    variete: Literal["Chemlali", "Chetoui", "Oueslati", "Arbequina"]
    type_sol: Literal["limoneux", "argileux", "calcaire", "sableux"]
    age_arbres: int = Field(ge=1, le=200, description="Âge moyen des arbres (années)")
    densite_arbres_ha: int = Field(ge=10, le=2500, description="Arbres par hectare")
    pluie_mm: float = Field(ge=0, le=1500, description="Pluie annuelle (mm)")
    temperature_moy_c: float = Field(ge=5, le=35, description="Température moyenne (°C)")
    engrais_kg_ha: float = Field(ge=0, le=1000, description="Engrais apporté (kg/ha)")
    irrigation: Literal[0, 1]
    taille_annuelle: Literal[0, 1]
    annee_charge: Literal["forte", "faible"] = Field(description="Alternance : année de forte ou faible charge")


class Prediction(BaseModel):
    rendement_kg_arbre: float
    version_modele: str


@app.get("/health")
def health():
    return {
        "status": "ok" if modele is not None else "degraded",
        "model_loaded": modele is not None,
        "model_version": metadata.get("version", "inconnue"),
    }


@app.post("/predict", response_model=Prediction)
def predict(parcelle: Parcelle):
    if modele is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    X = pd.DataFrame([parcelle.model_dump()])
    y = float(modele.predict(X)[0])
    return Prediction(
        rendement_kg_arbre=round(max(y, 0.0), 2),
        version_modele=metadata.get("version", "inconnue"),
    )
