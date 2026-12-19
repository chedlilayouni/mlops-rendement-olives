# TP5 - Image de l'API de prédiction du rendement des oliveraies
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY data/ data/
COPY training/ training/
COPY ci/ ci/
COPY api/ api/

# Utilise le modèle exporté du registry (api/model) ; sinon l'entraîne au build
RUN test -f api/model/model.joblib || python ci/entrainer_ci.py

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
