"""TP4 - Tests de l'API : /health, /predict et validation des entrées."""
import pytest
from fastapi.testclient import TestClient

from api.app import app

client = TestClient(app)

PARCELLE = {
    "region": "Sousse", "variete": "Chemlali", "type_sol": "limoneux",
    "age_arbres": 40, "densite_arbres_ha": 100, "pluie_mm": 320,
    "temperature_moy_c": 19.5, "engrais_kg_ha": 120, "irrigation": 1,
    "taille_annuelle": 1, "annee_charge": "forte",
}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    corps = r.json()
    assert corps["status"] == "ok"
    assert corps["model_loaded"] is True


def test_predict_ok():
    r = client.post("/predict", json=PARCELLE)
    assert r.status_code == 200
    corps = r.json()
    assert 0 <= corps["rendement_kg_arbre"] < 200
    assert "version_modele" in corps


def test_annee_forte_plus_productive():
    forte = client.post("/predict", json=PARCELLE).json()["rendement_kg_arbre"]
    faible = client.post("/predict", json={**PARCELLE, "annee_charge": "faible"}).json()["rendement_kg_arbre"]
    assert forte > faible


@pytest.mark.parametrize("champ, valeur", [
    ("region", "Paris"),           # catégorie inconnue
    ("variete", "Picholine"),
    ("age_arbres", -5),            # hors bornes
    ("pluie_mm", 5000),
    ("irrigation", 2),
    ("annee_charge", "moyenne"),
    ("age_arbres", "vieux"),       # mauvais type
])
def test_predict_entree_invalide(champ, valeur):
    r = client.post("/predict", json={**PARCELLE, champ: valeur})
    assert r.status_code == 422


def test_predict_champ_manquant():
    incomplet = {k: v for k, v in PARCELLE.items() if k != "pluie_mm"}
    assert client.post("/predict", json=incomplet).status_code == 422


def test_predict_champ_en_trop():
    assert client.post("/predict", json={**PARCELLE, "pirate": 1}).status_code == 422
