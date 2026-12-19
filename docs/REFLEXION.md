# Réflexion sur les essais

## Choix des métriques

| Métrique | Pourquoi |
|---|---|
| **RMSE** (kg/arbre) | Métrique principale, utilisée pour choisir le champion. Elle pénalise fortement les grosses erreurs, qui sont les plus coûteuses : une récolte très sous-estimée manque de main-d'œuvre et de capacité d'huilerie. |
| **MAE** (kg/arbre) | Erreur moyenne dans l'unité métier, facile à expliquer à un agriculteur. |
| **R²** | Part de la variance expliquée, comparable entre modèles. Sert aussi de seuil de qualité dans la CI (≥ 0,80). |

## Essais comparés (jeu de test, 600 parcelles)

| Run MLflow | Modèle | RMSE | MAE | R² |
|---|---|---|---|---|
| `ridge` | Ridge (α = 1) | 12,35 | 9,64 | 0,587 |
| `random_forest` | Random Forest (200 arbres, profondeur 12) | 7,24 | 5,06 | 0,858 |
| `random_forest_autolog` | Random Forest (300 arbres, profondeur 15), autolog | — | — | 0,863 |
| **`gradient_boosting`** | **Gradient Boosting (300, lr 0,05, profondeur 4)** | **5,67** | **4,01** | **0,913** |
| `gradient_boosting_profond` | Gradient Boosting (500, lr 0,05, profondeur 6) | 5,69 | 3,97 | 0,912 |

## Analyse

- **Le modèle linéaire sert de base** et reste insuffisant (R² 0,59). Le rendement dépend de
  facteurs **multiplicatifs et non linéaires** : courbe de l'âge (croissance, plateau,
  déclin après ~80 ans), saturation de l'apport en eau, optimum de température, interaction
  variété × densité (l'Arbequina en super-intensif porte moins par arbre).
- **Les arbres de décision** captent ces effets. Le Gradient Boosting corrige les erreurs de
  façon séquentielle et gagne nettement sur la Random Forest (−22 % de RMSE).
- **Le Gradient Boosting plus profond n'apporte rien** (RMSE 5,69 contre 5,67) et coûte plus
  cher à entraîner et à servir. Le modèle le plus simple à performance égale est retenu.
- **Champion :** `gradient_boosting`, enregistré en version 1 de `rendement-olives` avec
  l'alias `@champion`.

## Préparation des données

- ~2 % de valeurs manquantes sur `pluie_mm` et `engrais_kg_ha`, imputées par la médiane
  **dans le pipeline**. L'API reçoit donc exactement le même traitement qu'à l'entraînement.
- One-hot avec `handle_unknown="ignore"` ; l'API refuse en amont les catégories inconnues (422).
- Split 80 / 20 avec une graine fixe (42) pour des comparaisons reproductibles.

## Limites et pistes

- Les données sont **synthétiques**. Il faudrait des relevés réels (ONH, coopératives) et
  une validation sur une campagne future (split temporel).
- L'alternance (forte / faible charge) est fournie en entrée. En pratique, il faudrait la
  déduire du rendement de l'année précédente.
- Pistes : optimisation d'hyperparamètres suivie dans MLflow, intervalle de prédiction
  (régression quantile), surveillance de la dérive des données climatiques.
