"""Enregistre une vidéo de démonstration (mp4 ou gif).

    python scripts/record_demo.py --out results/demo.mp4 --speed 0.25 --objects 6 --seed 1
Sur Mac/Linux sans écran, définir MUJOCO_GL=egl (Linux) ; sur Mac, aucun réglage n'est nécessaire.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wastesim.render import Recorder
from wastesim.sim import Episode, EpisodeConfig

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(ROOT / "results" / "demo.mp4"))
ap.add_argument("--speed", type=float, default=0.25)
ap.add_argument("--objects", type=int, default=6)
ap.add_argument("--interval", type=float, default=3.5)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--width", type=int, default=1024)
ap.add_argument("--height", type=int, default=576)
ap.add_argument("--fps", type=int, default=30)
args = ap.parse_args()

ep = Episode(EpisodeConfig(n_objects=args.objects, belt_speed=args.speed, spawn_interval=args.interval, seed=args.seed))
rec = Recorder(ep.m, width=args.width, height=args.height)
rows = ep.run(on_frame=rec, frame_dt=1 / args.fps)
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
rec.save(args.out, fps=args.fps)
ok = sum(r["outcome"] == "correct_bin" for r in rows)
print(f"{ok}/{len(rows)} déchets triés correctement -> {args.out}")
