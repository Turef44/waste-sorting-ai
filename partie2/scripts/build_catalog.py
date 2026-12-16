"""Construit data/waste_catalog.csv à partir de objects.csv (dataset SpectralWaste réduit).

On ne garde que ce qui sert à la simulation : classe, surface et boîte englobante en pixels,
couleur RGB moyenne. Usage :
    python scripts/build_catalog.py chemin/vers/spectralwaste_reduit/objects.csv
"""
import csv
import sys
from pathlib import Path

src = Path(sys.argv[1])
dst = Path(__file__).resolve().parents[1] / "data" / "waste_catalog.csv"
keep = ["class_name", "area_px", "bbox_h", "bbox_w", "r_mean", "g_mean", "b_mean", "split"]
rows = [{k: r[k] for k in keep} for r in csv.DictReader(open(src))]
with open(dst, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keep)
    w.writeheader()
    w.writerows(rows)
print(len(rows), "objets ->", dst)
