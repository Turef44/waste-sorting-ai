"""Tests rapides : python -m pytest -q"""
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wastesim.assets import ur5e_available
from wastesim.catalog import CLASSES, load_catalog, sample_spec

pytestmark = pytest.mark.skipif(not ur5e_available(), reason="lancer d'abord scripts/fetch_assets.py")


def test_catalog_sizes_are_physical():
    cat = load_catalog()
    rng = np.random.default_rng(0)
    for c in CLASSES:
        s = sample_spec(c, rng, cat)
        assert 0.04 <= s.length <= 0.26 and 0.006 <= s.width <= 0.2 and s.mass > 0


def test_scene_compiles_and_ik_reaches_belt():
    from wastesim.ik import DiffIK
    from wastesim.scene import HOME_Q, build_scene
    specs = [sample_spec("film", np.random.default_rng(0), load_catalog())]
    m = build_scene(specs).model
    ik = DiffIK(m)
    target = np.array([0.2, 0.45, 0.05])
    q = HOME_Q.copy()
    for _ in range(10):
        q = ik.solve(q, target, HOME_Q, iters=10)
    d = mujoco.MjData(m)
    d.qpos[:6] = q
    mujoco.mj_forward(m, d)
    assert np.linalg.norm(d.site("tcp").xpos - target) < 0.005
    assert d.site("tcp").xmat.reshape(3, 3)[2, 2] < -0.99      # ventouse verticale vers le bas


def test_conveyor_moves_objects_at_belt_speed():
    from wastesim.sim import Episode, EpisodeConfig
    ep = Episode(EpisodeConfig(n_objects=1, belt_speed=0.3, seed=0))
    ep.ctrl.p.max_attempts = 0                 # le robot ne prend rien
    while ep.d.time < 2.5:
        ep.step_control()
    v = ep.d.qvel[ep.conv.dof[ep.m.body("waste0").id]]
    assert abs(v - 0.3) < 0.03


def test_suction_holds_and_releases():
    from wastesim.gripper import SuctionGripper
    from wastesim.scene import HOME_Q, build_scene
    specs = [sample_spec("cardboard", np.random.default_rng(1), load_catalog())]
    m = build_scene(specs).model
    d = mujoco.MjData(m)
    d.qpos[:6] = d.ctrl[:6] = HOME_Q
    mujoco.mj_forward(m, d)
    tcp = d.site("tcp").xpos.copy()
    j = m.jnt_qposadr[m.body("waste0").jntadr[0]]
    d.qpos[j:j + 7] = [tcp[0], tcp[1], tcp[2] - specs[0].half_height() - 0.001, 1, 0, 0, 0]
    mujoco.mj_forward(m, d)
    g = SuctionGripper(m, ["waste0"], specs)
    g.vacuum = True
    for _ in range(300):
        g.update(d)
        mujoco.mj_step(m, d)
    assert g.held == "waste0" and d.body("waste0").xpos[2] > 0.2
    g.vacuum = False
    for _ in range(300):
        g.update(d)
        mujoco.mj_step(m, d)
    assert g.held is None and d.body("waste0").xpos[2] < 0.2


def test_full_episode_sorts_most_objects():
    from wastesim.sim import Episode, EpisodeConfig
    rows = Episode(EpisodeConfig(n_objects=4, belt_speed=0.2, spawn_interval=5.0, seed=1)).run()
    assert sum(r["outcome"] == "correct_bin" for r in rows) >= 3


def test_rl_env_step():
    from wastesim.env import ConveyorPickEnv
    env = ConveyorPickEnv(n_objects=2, belt_speed=(0.25, 0.25))
    obs, _ = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape
    obs, r, done, _, _ = env.step(np.zeros(6))
    assert np.isfinite(r)
