"""Téléchargement du modèle UR5e (MuJoCo Menagerie, licence BSD-3) dans assets/ur5e.

Les maillages ne sont pas versionnés dans le dépôt : on les récupère une fois avec
    python scripts/fetch_assets.py
"""
import shutil
import subprocess
import tempfile
from pathlib import Path

from . import ASSETS

MENAGERIE = "https://github.com/google-deepmind/mujoco_menagerie.git"
UR5E_DIR = ASSETS / "ur5e"


def ur5e_available() -> bool:
    return (UR5E_DIR / "ur5e.xml").exists()


def fetch_ur5e(force: bool = False) -> Path:
    if ur5e_available() and not force:
        return UR5E_DIR
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp) / "menagerie"
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", MENAGERIE, str(repo)], check=True)
        subprocess.run(["git", "sparse-checkout", "set", "universal_robots_ur5e"], cwd=repo, check=True)
        if UR5E_DIR.exists():
            shutil.rmtree(UR5E_DIR)
        UR5E_DIR.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(repo / "universal_robots_ur5e", UR5E_DIR)
    return UR5E_DIR
