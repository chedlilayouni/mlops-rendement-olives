# MLOps — Prédiction du rendement des oliveraies 🫒

Projet MLOps (École Polytechnique de Sousse, 2026-2027), réalisé en individuel : du modèle au déploiement.

**Problème.** Avant la récolte, un exploitant ou une coopérative doit estimer la production
d'olives pour planifier la main-d'œuvre, réserver les huileries et négocier la vente.
On prédit le **rendement en kg d'olives par arbre** d'une parcelle à partir de la région,
de la variété, du sol, de l'âge et de la densité des arbres, de la pluie, de la
température, de l'engrais, de l'irrigation, de la taille et de l'alternance (année de forte
ou faible charge).

- Type : **régression**
- Données : `data/olive_data.csv`, 3000 parcelles générées par `data/generate_data.py`
  (6 régions : Nabeul, Sousse, Monastir, Mahdia, Kairouan, Sfax ; 4 variétés : Chemlali,
  Chetoui, Oueslati, Arbequina ; ~2 % de valeurs manquantes à traiter)
- Modèle retenu : **Gradient Boosting**, R² = 0,913 et RMSE = 5,67 kg/arbre sur le jeu de test

## La chaîne

```
┌──────────┐   ┌─────────────┐   ┌────────────────┐   ┌──────────┐   ┌──────────┐   ┌────────────┐
│ Données  │ → │ Suivi MLflow│ → │ Registry + API │ → │  Docker  │ → │  CI/CD   │ → │ Kubernetes │
│   TP1    │   │     TP3     │   │      TP4       │   │   TP5    │   │   TP6    │   │ TP7 bonus  │
└──────────┘   └─────────────┘   └────────────────┘   └──────────┘   └──────────┘   └────────────┘
  Git et GitHub (TP2) : toutes les étapes sont versionnées, une branche par partie, develop = dernière version
```

## Arborescence

```
├── README.md, .gitignore, .dockerignore, pytest.ini
├── requirements.txt          dépendances de l'API (image Docker)
├── requirements-dev.txt      + MLflow et tests
├── Jenkinsfile               pipeline Jenkins (webhook GitHub)
├── .github/workflows/ci.yml  GitHub Actions → GHCR
├── data/                     generate_data.py, olive_data.csv
├── notebooks/                olive_model.ipynb (TP1 : exploration, deux essais comparés)
├── training/                 features.py (préparation commune), train_mlflow.py, train_autolog.py, lire_runs.py
├── registry/                 register_model.py, deplacer_alias.py, load_champion.py, exporter_modele.py
├── api/                      app.py (FastAPI) ; model/ (modèle exporté, hors Git)
├── tests/                    test_api.py, test_ci.py
├── ci/                       entrainer_ci.py
├── docker/                   Dockerfile, docker-compose.yml
├── k8s/                      configmap.yaml, deployment.yaml, service.yaml
└── docs/                     REFLEXION.md
```

## Démarrage rapide

```bash
python -m venv venv
venv\Scripts\activate            # Linux/macOS : source venv/bin/activate
pip install -r requirements-dev.txt

python data/generate_data.py         # TP1 : données
python training/train_mlflow.py      # TP3 : 4 essais suivis dans MLflow
python training/train_autolog.py     # TP3 : variante autolog
python training/lire_runs.py         # TP3 : comparaison des runs
mlflow ui --backend-store-uri sqlite:///mlflow.db    # http://localhost:5000

python registry/register_model.py    # TP4 : meilleur run -> registry, alias @champion
python registry/load_champion.py     # TP4 : charge models:/rendement-olives@champion
python registry/exporter_modele.py   # TP4 : exporte le champion dans api/model/
uvicorn api.app:app --reload         # TP4 : http://localhost:8000/docs
pytest -v                            # TP4/TP6 : 16 tests
```

## API

| Route | Méthode | Rôle |
|---|---|---|
| `/health` | GET | état de l'API, modèle chargé, version |
| `/predict` | POST | rendement prédit (kg/arbre) |

Exemple :

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "region": "Sousse", "variete": "Chemlali", "type_sol": "limoneux",
  "age_arbres": 40, "densite_arbres_ha": 100, "pluie_mm": 320,
  "temperature_moy_c": 19.5, "engrais_kg_ha": 120, "irrigation": 1,
  "taille_annuelle": 1, "annee_charge": "forte"}'
```

Les entrées sont validées par Pydantic : catégories fermées (`Literal`), bornes numériques,
champs obligatoires et champs inconnus refusés (réponse **422**).

## Docker (TP5)

```bash
docker compose -f docker/docker-compose.yml up -d --build
```

Démarre l'API (http://localhost:8000) et un serveur MLflow (http://localhost:5000).
L'image utilise le modèle exporté dans `api/model/`. S'il est absent, elle l'entraîne au build
avec `ci/entrainer_ci.py`.

Pour suivre les entraînements dans le MLflow du conteneur :
`MLFLOW_TRACKING_URI=http://localhost:5000 python training/train_mlflow.py`.

## CI/CD (TP6)

**GitHub Actions** (`.github/workflows/ci.yml`), à chaque push ou pull request :
1. installation des dépendances ;
2. entraînement (`ci/entrainer_ci.py`), qui échoue si R² < 0,80 ;
3. tests pytest, avec le rapport JUnit en artefact ;
4. construction de l'image Docker et test de fumée du conteneur (`/health`, `/predict`) ;
5. sur **develop** seulement : publication sur
   `ghcr.io/chedlilayouni/rendement-olives-api:latest` et `:sha-<commit>` avec le `GITHUB_TOKEN`.
   Aucun secret n'est écrit dans le dépôt.

**Jenkins** (`Jenkinsfile`) suit les mêmes étapes (Python dans un conteneur `python:3.11-slim`,
plus un test du conteneur) et se déclenche par webhook GitHub (événement *push*). Le jeton GHCR
est stocké dans Jenkins sous l'identifiant `ghcr-credentials` et n'apparaît jamais dans les fichiers.

Jenkins tourne en local : un tunnel Cloudflare lui donne une adresse publique pour le webhook.

```bash
docker run -d --name jenkins-tunnel cloudflare/cloudflared:latest \
  tunnel --no-autoupdate --url http://host.docker.internal:8080
docker logs jenkins-tunnel 2>&1 | grep trycloudflare.com   # adresse publique
```

Webhook GitHub (Settings → Webhooks) : `https://<adresse>.trycloudflare.com/github-webhook/`,
`application/json`, *Just the push event*. L'adresse change à chaque redémarrage du tunnel.

## Kubernetes (TP7, bonus)

```bash
kubectl apply -f k8s/
kubectl rollout status deployment/olives-api
# Mise à jour sans coupure (RollingUpdate, maxUnavailable: 0, readinessProbe /health)
kubectl set image deployment/olives-api api=ghcr.io/chedlilayouni/rendement-olives-api:sha-<commit>
kubectl rollout undo deployment/olives-api   # retour arrière
```

## Organisation Git

- `main` : version rendue ; `develop` : dernière version intégrée
- une branche par partie : `projet-modele`, `projet-mlflow`, `projet-api`, `projet-docker`,
  `projet-cicd`, `projet-k8s`, fusionnées dans `develop`
- messages de commit au format « Projet : … »

## Auteur

Projet réalisé individuellement par [@chedlilayouni](https://github.com/chedlilayouni),
sur toutes les parties : données et modèle, MLflow, registry et API, Docker, CI/CD et Kubernetes.

Image publiée : `ghcr.io/chedlilayouni/rendement-olives-api`
