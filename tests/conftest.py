"""Garantit qu'un modèle existe dans api/model avant les tests."""
import subprocess
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

if not (RACINE / "api" / "model" / "model.joblib").exists():
    subprocess.run([sys.executable, str(RACINE / "ci" / "entrainer_ci.py")], check=True)
