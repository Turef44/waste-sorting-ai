"""Catalogue de déchets : transforme les statistiques réelles de SpectralWaste en objets physiques.

Chaque objet simulé est tiré d'un objet réel annoté (surface, allongement, couleur), puis converti
en dimensions métriques. Hypothèse d'échelle : une image SpectralWaste (256 px) couvre ~0,45 m de tapis.
"""
import csv
from dataclasses import dataclass, field

import numpy as np

from . import DATA

PX_TO_M = 0.45 / 256  # hypothèse : une image de 256 px couvre ~45 cm de tapis (voir README)

CLASSES = ["film", "basket", "cardboard", "video_tape", "filament", "bag"]

# forme, épaisseur (m), masse (kg, min-max) par classe : ordres de grandeur réalistes
CLASS_PHYSICS = {
    "film":       dict(shape="box",       thickness=0.004, mass=(0.02, 0.06)),
    "bag":        dict(shape="ellipsoid", thickness=0.070, mass=(0.20, 0.60)),
    "basket":     dict(shape="box",       thickness=0.060, mass=(0.10, 0.30)),
    "cardboard":  dict(shape="box",       thickness=0.012, mass=(0.05, 0.20)),
    "video_tape": dict(shape="box",       thickness=0.003, mass=(0.005, 0.02)),
    "filament":   dict(shape="capsule",   thickness=0.006, mass=(0.01, 0.03)),
}

# bac de destination par classe (configurable)
DEFAULT_BINS = {
    "film": "plastique", "bag": "plastique", "basket": "plastique",
    "cardboard": "carton",
    "video_tape": "bourrage", "filament": "bourrage",
}


@dataclass
class WasteSpec:
    cls: str
    shape: str
    length: float   # m, plus grande dimension au sol
    width: float    # m
    thickness: float
    mass: float
    rgba: tuple = field(default=(0.5, 0.5, 0.5, 1.0))
    yaw: float = 0.0

    def half_height(self) -> float:
        if self.shape == "capsule":
            return self.width / 2
        return self.thickness / 2


def load_catalog(path=None):
    path = path or DATA / "waste_catalog.csv"
    rows = list(csv.DictReader(open(path)))
    by_cls = {c: [r for r in rows if r["class_name"] == c and float(r["area_px"]) >= 50] for c in CLASSES}
    return by_cls


def sample_spec(cls: str, rng: np.random.Generator, catalog) -> WasteSpec:
    row = catalog[cls][rng.integers(len(catalog[cls]))]
    area = float(row["area_px"]) * PX_TO_M ** 2
    bh, bw = float(row["bbox_h"]), float(row["bbox_w"])
    aspect = np.clip(max(bh, bw) / max(1.0, min(bh, bw)), 1.0, 6.0)
    if cls in ("video_tape", "filament"):       # objets fins et longs : l'aire vient surtout de la longueur
        aspect = max(aspect, 12.0)
    length = float(np.clip(np.sqrt(area * aspect), 0.04, 0.26))
    width = float(np.clip(area / length, 0.006, 0.20))
    if cls == "filament":
        width = float(np.clip(width, 0.008, 0.014))
    if cls == "video_tape":
        width = float(np.clip(width, 0.012, 0.02))
    phys = CLASS_PHYSICS[cls]
    rgba = (float(row["r_mean"]), float(row["g_mean"]), float(row["b_mean"]), 1.0)
    return WasteSpec(cls=cls, shape=phys["shape"], length=length, width=width,
                     thickness=phys["thickness"], mass=float(rng.uniform(*phys["mass"])),
                     rgba=rgba, yaw=float(rng.uniform(-np.pi / 4, np.pi / 4)))
