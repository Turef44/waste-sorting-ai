"""Télécharge le modèle du bras UR5e (à lancer une seule fois)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wastesim.assets import fetch_ur5e

print("UR5e installé dans", fetch_ur5e())
