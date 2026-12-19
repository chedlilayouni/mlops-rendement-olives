"""Code commun : colonnes, chargement des données et pipeline de préparation."""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RACINE = Path(__file__).resolve().parents[1]
DONNEES = RACINE / "data" / "olive_data.csv"

CIBLE = "rendement_kg_arbre"
COLS_NUM = [
    "age_arbres",
    "densite_arbres_ha",
    "pluie_mm",
    "temperature_moy_c",
    "engrais_kg_ha",
    "irrigation",
    "taille_annuelle",
]
COLS_CAT = ["region", "variete", "type_sol", "annee_charge"]
FEATURES = COLS_NUM + COLS_CAT

EXPERIENCE = "rendement-olives"
NOM_MODELE = "rendement-olives"
SEED = 42


def charger_donnees(chemin: Path = DONNEES):
    """Retourne X_train, X_test, y_train, y_test (80 / 20)."""
    df = pd.read_csv(chemin)
    df = df.dropna(subset=[CIBLE])
    X, y = df[FEATURES], df[CIBLE]
    return train_test_split(X, y, test_size=0.2, random_state=SEED)


def construire_pipeline(modele) -> Pipeline:
    """Préparation (imputation, normalisation, one-hot) + modèle."""
    prep = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                COLS_NUM,
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore"), COLS_CAT),
        ]
    )
    return Pipeline([("prep", prep), ("modele", modele)])
