"""Entraîne, enregistre et exporte le modèle (utilisé par la CI)."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for script in ["training/train_mlflow.py", "registry/register_model.py", "registry/exporter_modele.py"]:
    subprocess.run([sys.executable, str(ROOT / script)], check=True)
