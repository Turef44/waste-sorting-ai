"""Visualisation interactive (fenêtre MuJoCo).

    Mac   : mjpython scripts/run_viewer.py      (mjpython est installé avec le paquet mujoco)
    Linux : python scripts/run_viewer.py
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import mujoco.viewer

from wastesim.sim import Episode, EpisodeConfig

ap = argparse.ArgumentParser()
ap.add_argument("--speed", type=float, default=0.25)
ap.add_argument("--objects", type=int, default=8)
ap.add_argument("--interval", type=float, default=3.5)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

ep = Episode(EpisodeConfig(n_objects=args.objects, belt_speed=args.speed, spawn_interval=args.interval, seed=args.seed))
with mujoco.viewer.launch_passive(ep.m, ep.d) as viewer:
    viewer.cam.azimuth, viewer.cam.elevation, viewer.cam.distance = -60, -38, 1.9
    viewer.cam.lookat[:] = (0, 0.12, -0.05)
    while viewer.is_running() and not ep.finished(ep.d.time):
        t0 = time.time()
        ep.step_control()
        viewer.sync()
        time.sleep(max(0.0, 1 / ep.cfg.control_hz - (time.time() - t0)))
for r in ep.results():
    print(r["obj"], r["cls"], "->", r["outcome"])
