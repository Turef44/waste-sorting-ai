"""Boucle de simulation d'un épisode : arrivée des déchets, perception, contrôle, bilan."""
from dataclasses import dataclass, field

import mujoco
import numpy as np

from .catalog import CLASSES, DEFAULT_BINS, load_catalog, sample_spec
from .controller import ControllerParams, InterceptController
from .conveyor import Conveyor
from .gripper import SuctionGripper
from .perception import Perception
from .scene import BIN_HALF, BIN_POS, BIN_TOP, EXIT_X, HOME_Q, build_scene

CAMERA_X_MAX = 0.6   # la caméra voit le tapis jusqu'ici


@dataclass
class EpisodeConfig:
    n_objects: int = 6
    belt_speed: float = 0.25       # m/s
    spawn_interval: float = 3.0    # s entre deux déchets
    pos_noise: float = 0.0         # m, écart-type du bruit de position
    latency: float = 0.0           # s, retard de la perception
    latency_known: bool = True     # le retard est-il compensé (mesures horodatées à la prise de vue) ?
    class_error: float = 0.0       # probabilité de mauvaise classe
    classes: list = field(default_factory=lambda: list(CLASSES))
    seed: int = 0
    max_time: float = None
    control_hz: float = 100.0
    params: ControllerParams = field(default_factory=ControllerParams)


def _in_bin(pos):
    for name, (bx, by) in BIN_POS.items():
        if abs(pos[0] - bx) < BIN_HALF and abs(pos[1] - by) < BIN_HALF and pos[2] < BIN_TOP + 0.02:
            return name
    return None


class Episode:
    def __init__(self, cfg: EpisodeConfig, catalog=None, classifier=None):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        catalog = catalog or load_catalog()
        self.true_cls = [self.rng.choice(cfg.classes) for _ in range(cfg.n_objects)]
        self.specs = [sample_spec(c, self.rng, catalog) for c in self.true_cls]
        self.scene = build_scene(self.specs)
        self.m = self.scene.model
        self.d = mujoco.MjData(self.m)
        self.names = self.scene.waste_bodies
        self.d.qpos[:6] = HOME_Q
        self.d.ctrl[:6] = HOME_Q
        mujoco.mj_forward(self.m, self.d)
        self.conv = Conveyor(self.m, self.names, cfg.belt_speed)
        self.per = Perception(self.rng, pos_noise=cfg.pos_noise, latency=cfg.latency,
                              class_error=cfg.class_error, classes=list(CLASSES), classifier=classifier,
                              latency_known=cfg.latency_known)
        self.grip = SuctionGripper(self.m, self.names, self.specs)
        self.ctrl = InterceptController(self.m, self.per, dict(zip(self.names, self.specs)), self.grip, cfg.params)
        self.spawn_t = [1.0 + i * cfg.spawn_interval for i in range(cfg.n_objects)]
        self.spawned = [False] * cfg.n_objects
        self.outcome = [None] * cfg.n_objects
        travel = (EXIT_X - (-1.15)) / max(cfg.belt_speed, 0.05)
        self.max_time = cfg.max_time or (self.spawn_t[-1] + travel + 4.0)
        self.n_sub = max(1, int(round(1.0 / (cfg.control_hz * self.m.opt.timestep))))

    # --------------------------------------------------------------
    def _update_world(self, t):
        for i, name in enumerate(self.names):
            if not self.spawned[i] and t >= self.spawn_t[i]:
                self.conv.place(self.d, name, self.specs[i], self.rng)
                self.spawned[i] = True
                mujoco.mj_kinematics(self.m, self.d)
            if not self.spawned[i] or self.outcome[i] is not None:
                continue
            pos = self.d.body(name).xpos
            b = _in_bin(pos)
            if b is not None:
                self.outcome[i] = "correct_bin" if b == DEFAULT_BINS[self.true_cls[i]] else "wrong_bin"
            elif pos[0] > EXIT_X:
                self.outcome[i] = "missed"
                Conveyor.park(self.m, self.d, name, i)
                mujoco.mj_kinematics(self.m, self.d)
            elif pos[2] < -0.3:
                self.outcome[i] = "dropped"
                Conveyor.park(self.m, self.d, name, i)
                mujoco.mj_kinematics(self.m, self.d)

    def _visible(self):
        vis = {}
        for i, name in enumerate(self.names):
            if self.spawned[i] and self.outcome[i] is None:
                p = self.d.body(name).xpos
                if p[0] < CAMERA_X_MAX and abs(p[2]) < 0.05 + self.specs[i].half_height() and name != self.ctrl.obj \
                        or (name == self.ctrl.obj and self.ctrl.state in ("APPROACH", "TRACK", "DESCEND")):
                    vis[name] = p.copy()
        return vis

    def finished(self, t):
        return (all(o is not None for o in self.outcome) and self.ctrl.state == "HOME") or t >= self.max_time

    def step_control(self):
        """Avance d'un pas de contrôle (1/control_hz secondes)."""
        t = self.d.time
        self._update_world(t)
        self.per.observe(t, self._visible(), dict(zip(self.names, self.true_cls)))
        self.ctrl.step(self.d, t, self.n_sub * self.m.opt.timestep)
        for _ in range(self.n_sub):
            self.conv.apply(self.d)
            self.grip.update(self.d)
            mujoco.mj_step(self.m, self.d)

    def run(self, on_frame=None, frame_dt=1 / 30):
        next_frame = 0.0
        while not self.finished(self.d.time):
            self.step_control()
            if on_frame is not None and self.d.time >= next_frame:
                on_frame(self)
                next_frame += frame_dt
        return self.results()

    def results(self):
        rows = []
        for i, name in enumerate(self.names):
            ev = [e for e in self.ctrl.events if e["obj"] == name]
            rel = [e for e in ev if e["event"] == "release"]
            rows.append(dict(seed=self.cfg.seed, obj=name, cls=self.true_cls[i],
                             cls_pred=self.per.labels.get(name),
                             length=round(self.specs[i].length, 3), width=round(self.specs[i].width, 3),
                             mass=round(self.specs[i].mass, 3),
                             outcome=self.outcome[i] or "unresolved",
                             attempts=self.ctrl.attempts.get(name, 0),
                             cycle_time=rel[0]["cycle_time"] if rel else None,
                             failure=next((e["event"] for e in ev if e["event"] in
                                           ("grasp_failed", "dropped", "missed_window", "intercept_infeasible")), None),
                             seal=next((round(g[3], 2) for g in self.grip.log if g[1] == "attach" and g[2] == name), None)))
        return rows
