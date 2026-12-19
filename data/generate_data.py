"""TP1 - Génère le jeu de données synthétique des oliveraies tunisiennes.

Chaque ligne décrit une parcelle d'oliviers pour une campagne, avec le rendement
observé en kg d'olives par arbre (cible de régression).

Usage : python data/generate_data.py [--n 3000] [--seed 42]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SORTIE = Path(__file__).resolve().parent / "olive_data.csv"

# Pluviométrie annuelle moyenne (mm) par région
REGIONS = {
    "Nabeul": 450,
    "Sousse": 320,
    "Monastir": 330,
    "Mahdia": 300,
    "Kairouan": 260,
    "Sfax": 210,
}
# Rendement de base (kg/arbre) par variété
VARIETES = {"Chemlali": 35, "Chetoui": 45, "Oueslati": 40, "Arbequina": 18}
SOLS = {"limoneux": 1.10, "argileux": 1.00, "calcaire": 0.90, "sableux": 0.85}


def generer(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    region = rng.choice(list(REGIONS), size=n, p=[0.15, 0.2, 0.15, 0.15, 0.15, 0.2])
    variete = rng.choice(list(VARIETES), size=n, p=[0.45, 0.25, 0.15, 0.15])
    type_sol = rng.choice(list(SOLS), size=n)
    age = rng.integers(4, 121, size=n)
    irrigation = rng.binomial(1, 0.35, size=n)
    taille = rng.binomial(1, 0.6, size=n)
    annee_charge = rng.choice(["forte", "faible"], size=n)

    # Densité : verger traditionnel (17-300 arbres/ha) ou super-intensif (Arbequina)
    densite = np.where(
        variete == "Arbequina",
        rng.integers(800, 1700, size=n),
        rng.integers(17, 300, size=n),
    )
    pluie = np.array([REGIONS[r] for r in region]) + rng.normal(0, 70, size=n)
    pluie = np.clip(pluie, 80, 800).round(0)
    temperature = np.clip(rng.normal(19.5, 1.6, size=n), 15, 25).round(1)
    engrais = np.clip(rng.gamma(2.0, 50.0, size=n), 0, 400).round(0)

    # --- Rendement « réel » (inconnu du modèle) ---
    base = np.array([VARIETES[v] for v in variete], dtype=float)
    f_age = np.minimum(age / 35, 1.0) * (1 - np.maximum(0, age - 80) / 120)
    eau = pluie + irrigation * 250
    f_eau = 1 - np.exp(-eau / 330)
    f_temp = 1 - 0.03 * (temperature - 19) ** 2
    f_dens = (150 / densite) ** 0.15
    f_sol = np.array([SOLS[s] for s in type_sol])
    f_engrais = 1 + 0.15 * (1 - np.exp(-engrais / 100))
    f_taille = np.where(taille == 1, 1.08, 1.0)
    f_charge = np.where(annee_charge == "forte", 1.25, 0.75)
    bruit = rng.lognormal(0, 0.12, size=n)

    rendement = base * f_age * f_eau * f_temp * f_dens * f_sol * f_engrais
    rendement = np.clip(rendement * f_taille * f_charge * bruit * 1.6, 0.5, None)

    df = pd.DataFrame(
        {
            "region": region,
            "variete": variete,
            "type_sol": type_sol,
            "age_arbres": age,
            "densite_arbres_ha": densite,
            "pluie_mm": pluie,
            "temperature_moy_c": temperature,
            "engrais_kg_ha": engrais,
            "irrigation": irrigation,
            "taille_annuelle": taille,
            "annee_charge": annee_charge,
            "rendement_kg_arbre": rendement.round(2),
        }
    )
    # Valeurs manquantes réalistes (relevés absents) : à traiter à la préparation
    for col in ["pluie_mm", "engrais_kg_ha"]:
        masque = rng.random(n) < 0.02
        df.loc[masque, col] = np.nan
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    df = generer(args.n, args.seed)
    df.to_csv(SORTIE, index=False)
    print(f"{len(df)} lignes écrites dans {SORTIE}")
    print(df["rendement_kg_arbre"].describe().round(2))


if __name__ == "__main__":
    main()
