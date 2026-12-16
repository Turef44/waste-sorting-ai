"""Modèle de ventouse à vide.

Une ventouse réelle tient un objet tant que (1) l'étanchéité est faite et (2) l'effort demandé
(poids + accélérations) reste inférieur à la force de maintien, qui vaut grossièrement
pression de vide x surface utile.

Modèle :
- vide activé + contact ventouse/déchet  ->  on "soude" le déchet à la ventouse (contrainte weld) ;
- qualité d'étanchéité s ∈ [0, 1] = porosité/rigidité de la matière x couverture de la ventouse
  (un filament de 8 mm de large ne couvre qu'une petite partie d'une ventouse de 50 mm)
  x centrage (une prise décalée sur un objet étroit fuit) ;
- force de maintien = SUCTION_FORCE x s ; si l'effort dans la liaison la dépasse, le déchet tombe.
"""
import mujoco
import numpy as np

from .scene import CUP_RADIUS, SUCTION_FORCE

MATERIAL_SEAL = {"film": 0.9, "bag": 0.65, "basket": 0.8, "cardboard": 0.55, "video_tape": 0.9, "filament": 0.8}


class SuctionGripper:
    def __init__(self, model: mujoco.MjModel, names: list, specs: list):
        self.m = model
        self.names = names
        self.specs = dict(zip(names, specs))
        self.cup_geom = model.geom("cup").id
        self.cup_body = model.body("cup").id
        self.eq = {n: model.equality(f"grip{i}").id for i, n in enumerate(names)}
        self.geom = {n: model.body(n).geomadr[0] for n in names}
        self.vacuum = False
        self.held = None
        self.capacity = 0.0
        self.seal = 0.0
        self.log = []

    def _touching(self, d):
        for i in range(d.ncon):
            c = d.contact[i]
            if c.dist < 0.0015 and self.cup_geom in (c.geom1, c.geom2):
                other = c.geom2 if c.geom1 == self.cup_geom else c.geom1
                for n, g in self.geom.items():
                    if g == other:
                        return n
        return None

    def seal_quality(self, d, name):
        s = self.specs[name]
        narrow = min(s.width, s.length)
        coverage = min(1.0, narrow / (2 * CUP_RADIUS)) ** 0.5
        # centrage : distance (dans le plan) entre l'axe de la ventouse et l'axe long de l'objet
        R = d.xmat[self.m.body(name).id].reshape(3, 3)
        rel = d.xpos[self.cup_body] - d.xpos[self.m.body(name).id]
        lateral = abs(rel @ R[:, 1])          # écart selon la largeur de l'objet
        centering = float(np.clip(1.0 - max(0.0, lateral - narrow / 2) / CUP_RADIUS, 0.0, 1.0))
        return MATERIAL_SEAL[s.cls] * coverage * centering

    def _attach(self, d, name):
        eid = self.eq[name]
        b1, b2 = self.cup_body, self.m.body(name).id
        # pose du déchet dans le repère de la ventouse, figée au moment de la prise
        q1, q2 = d.xquat[b1], d.xquat[b2]
        q1inv = np.zeros(4)
        mujoco.mju_negQuat(q1inv, q1)
        rel_pos = np.zeros(3)
        mujoco.mju_rotVecQuat(rel_pos, d.xpos[b2] - d.xpos[b1], q1inv)
        rel_quat = np.zeros(4)
        mujoco.mju_mulQuat(rel_quat, q1inv, q2)
        self.m.eq_data[eid, 0:3] = 0.0
        self.m.eq_data[eid, 3:6] = rel_pos
        self.m.eq_data[eid, 6:10] = rel_quat
        self.m.eq_data[eid, 10] = 1.0
        d.eq_active[eid] = 1
        # tant qu'il est tenu, le déchet ne "collisionne" plus avec la ventouse : sinon le contact et la
        # liaison se combattent et créent des efforts internes fictifs
        self.m.geom_conaffinity[self.geom[name]] = 1
        self.held = name
        self._f, self._t_air = 0.0, None
        self.seal = self.seal_quality(d, name)
        self.capacity = SUCTION_FORCE * self.seal
        self.log.append((round(d.time, 3), "attach", name, round(self.seal, 2)))

    def release(self, d, reason="release"):
        if self.held is not None:
            d.eq_active[self.eq[self.held]] = 0
            self.m.geom_conaffinity[self.geom[self.held]] = 3
            self.log.append((round(d.time, 3), reason, self.held))
        self.held = None

    def _airborne(self, d):
        g = self.geom[self.held]
        for i in range(d.ncon):
            c = d.contact[i]
            if c.dist < 0.001 and g in (c.geom1, c.geom2) and self.cup_geom not in (c.geom1, c.geom2):
                return False
        return True

    def _load(self, d):
        """Effort transmis par la liaison (N), lu dans les forces de contrainte du solveur."""
        eid = self.eq[self.held]
        rows = np.where((d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & (d.efc_id == eid))[0]
        return float(np.linalg.norm(d.efc_force[rows[:3]])) if len(rows) else 0.0

    def update(self, d):
        if not self.vacuum:
            self.release(d)
            return
        if self.held is None:
            name = self._touching(d)
            if name is not None:
                self._attach(d, name)
        elif self._airborne(d):
            # l'effort ne "tire" sur l'étanchéité que quand le déchet est en l'air (pas quand on l'appuie
            # sur le tapis) ; on ignore les 50 premières ms après le décollage (transitoire numérique de
            # la liaison) et on filtre sur ~25 ms pour ignorer les pics d'un seul pas de calcul
            if self._t_air is None:
                self._t_air = d.time
            self._f = 0.92 * self._f + 0.08 * self._load(d)
            if d.time - self._t_air > 0.05 and self._f > self.capacity:
                self.release(d, "seal_broken")
        else:
            self._f, self._t_air = 0.0, None
