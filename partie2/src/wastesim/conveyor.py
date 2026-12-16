"""Convoyeur : MuJoCo n'a pas de tapis roulant natif.

On modélise l'entraînement par le tapis comme une force de traction appliquée aux déchets en
contact avec la bande : elle pousse leur vitesse vers celle du tapis, et elle est bornée par le
frottement de Coulomb (mu * m * g). Le contact tapis/déchet est donc déclaré sans frottement dans
MuJoCo (condim=1) : c'est cette force qui joue le rôle du frottement d'un tapis en mouvement. Un déchet soulevé par la ventouse n'est donc plus entraîné,
et un déchet qui glisse n'est entraîné qu'au maximum de ce que le frottement permet.
"""
import mujoco
import numpy as np

from .scene import BELT_HALF_W, BELT_TOP, BELT_Y, SPAWN_X

GAIN = 25.0   # 1/s : rapidité avec laquelle un objet posé rejoint la vitesse du tapis
MU = 0.9


class Conveyor:
    def __init__(self, model: mujoco.MjModel, waste_bodies: list, speed: float):
        self.m = model
        self.speed = speed
        self.belt_geom = model.geom("belt").id
        self.body_ids = [model.body(b).id for b in waste_bodies]
        self.geom_to_body = {model.body(b).geomadr[0]: model.body(b).id for b in waste_bodies}
        self.mass = {bid: model.body_subtreemass[bid] for bid in self.body_ids}
        self.izz = {bid: float(model.body_inertia[bid].max()) for bid in self.body_ids}
        self.dof = {bid: model.jnt_dofadr[model.body_jntadr[bid]] for bid in self.body_ids}

    def bodies_on_belt(self, d: mujoco.MjData) -> set:
        on = set()
        for i in range(d.ncon):
            c = d.contact[i]
            if c.dist > 0.002:
                continue
            if c.geom1 == self.belt_geom and c.geom2 in self.geom_to_body:
                on.add(self.geom_to_body[c.geom2])
            elif c.geom2 == self.belt_geom and c.geom1 in self.geom_to_body:
                on.add(self.geom_to_body[c.geom1])
        return on

    def apply(self, d: mujoco.MjData):
        d.xfrc_applied[self.body_ids, :] = 0.0
        for bid in self.bodies_on_belt(d):
            m = self.mass[bid]
            v = d.qvel[self.dof[bid]:self.dof[bid] + 2]
            f = GAIN * m * (np.array([self.speed, 0.0]) - v)
            fmax = MU * m * 9.81
            n = np.linalg.norm(f)
            if n > fmax:
                f *= fmax / n
            d.xfrc_applied[bid, :2] = f
            wz = d.qvel[self.dof[bid] + 5]
            d.xfrc_applied[bid, 5] = -5.0 * self.izz[bid] * wz   # freine la rotation (stable : proportionnel à l'inertie)

    def place(self, d: mujoco.MjData, body: str, spec, rng: np.random.Generator):
        """Pose un déchet à l'entrée du tapis, à une position latérale aléatoire, déjà à la vitesse du tapis."""
        bid = self.m.body(body).id
        jadr = self.m.jnt_qposadr[self.m.body_jntadr[bid]]
        yaw = spec.yaw
        margin = 0.5 * (spec.length * abs(np.sin(yaw)) + spec.width * abs(np.cos(yaw))) + 0.02
        y = BELT_Y + rng.uniform(-(BELT_HALF_W - margin), BELT_HALF_W - margin)
        z = BELT_TOP + spec.half_height() + 0.003
        d.qpos[jadr:jadr + 7] = [SPAWN_X, y, z, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        dof = self.dof[bid]
        d.qvel[dof:dof + 6] = [self.speed, 0, 0, 0, 0, 0]

    @staticmethod
    def park(m, d, body: str, slot: int):
        from .scene import PARK_Z
        bid = m.body(body).id
        jadr = m.jnt_qposadr[m.body_jntadr[bid]]
        dof = m.jnt_dofadr[m.body_jntadr[bid]]
        d.qpos[jadr:jadr + 7] = [2.0 + 0.4 * slot, -1.5, PARK_Z, 1, 0, 0, 0]
        d.qvel[dof:dof + 6] = 0
