"""Contrôleur classique d'interception (référence avant le RL).

Machine à états :
    HOME -> APPROACH -> TRACK -> DESCEND -> LIFT -> TRANSPORT -> RELEASE -> RETURN -> HOME

- APPROACH (cartésien) : on vise le point où le déchet SERA quand le bras y arrivera
  (prédiction à vitesse constante + modèle du temps de trajet du bras).
- TRACK (cartésien) : on se cale au-dessus du déchet et on le suit à la vitesse du tapis.
- DESCEND (cartésien) : on descend en continuant de suivre, ventouse activée ; arrêt au contact,
  quand la ventouse touche le tapis, ou si le bras est bloqué.
- LIFT (cartésien) : on remonte et on vérifie que le déchet est tenu.
- TRANSPORT / RETURN (articulaire) : grands déplacements vers le bac puis retour, interpolés
  dans l'espace des articulations (évite les singularités près de la base du robot).
- RELEASE : on attend que le bras soit immobile au-dessus du bac, puis on coupe le vide.
"""
from dataclasses import dataclass

import mujoco
import numpy as np

from .catalog import DEFAULT_BINS
from .ik import DiffIK
from .scene import BELT_TOP, BELT_Y, HOME_Q

X_MIN, X_MAX = -0.42, 0.42       # fenêtre de prise atteignable le long du tapis
SAFE_Z = 0.22                    # altitude de transit
HOME_POS = np.array([0.0, BELT_Y - 0.05, SAFE_Z])
ACCEL = 4.0                      # m/s², accélération cartésienne max
SERVO_LAG = 0.2                  # s, kv/kp des actionneurs du UR5e (Menagerie)
JOINT_VMAX = 3.0                 # rad/s (UR5e réel : 3,14 rad/s) pour les déplacements articulaires
JOINT_ACC = 8.0                  # rad/s²
RELEASE_Z = 0.07                 # hauteur de lâcher au-dessus des bacs (bord des bacs à z = -0,10)
CUP_BOTTOM_MIN = BELT_TOP + 0.004  # la ventouse ne descend jamais plus bas (elle toucherait le tapis)
TIMEOUTS = {"APPROACH": 4.0, "TRACK": 1.5, "DESCEND": 1.0, "LIFT": 1.0, "TRANSPORT": 4.0, "RELEASE": 1.0, "RETURN": 4.0}


@dataclass
class ControllerParams:
    v_max: float = 1.2           # m/s, vitesse cartésienne max de la ventouse
    hover: float = 0.08          # m, hauteur de survol avant descente
    descend_speed: float = 0.35  # m/s
    press: float = 0.006         # m, enfoncement visé sous le dessus de l'objet
    track_time: float = 0.12     # s de suivi stable avant de descendre
    track_tol: float = 0.012     # m, erreur horizontale tolérée pour descendre
    lag_comp: float = 0.05       # s, anticipation pour compenser le retard des moteurs
    max_attempts: int = 2
    joint_speed: float = JOINT_VMAX   # rad/s pour les grands déplacements
    heavy_mass: float = 0.2      # kg : au-delà, on transporte plus lentement (charge sur la ventouse)
    heavy_scale: float = 0.6
    x_offset: float = 0.0        # corrections du point de prise (utilisées par l'agent RL)
    y_offset: float = 0.0


class InterceptController:
    def __init__(self, model, perception, specs: dict, gripper, params: ControllerParams = None, bins: dict = None):
        self.m = model
        self.grip = gripper
        self.p = params or ControllerParams()
        self.per = perception
        self.specs = specs
        self.bins = bins or DEFAULT_BINS
        self.ik = DiffIK(model)
        self.cup_geom = model.geom("cup").id
        self.state, self.t_state = "HOME", 0.0
        self.goal = HOME_POS.copy()
        self.target = None
        self.q_des = HOME_Q.copy()
        self.q_vel = np.zeros(6)
        self.speed = 0.0
        self.integ = np.zeros(3)
        self.ee_prev, self.ee_vel = None, np.zeros(3)
        self.obj = None
        self.attempts, self.done, self.events = {}, set(), []
        self.attempt_start = None
        self.external_decision = False    # True : un agent externe (RL) valide chaque saisie
        self.pending, self.approved = None, False
        self._last_z, self._z_stall_t = None, 0.0
        # configurations articulaires pré-calculées : survol "maison" et dessus de chaque bac
        self.q_home = self._ik_from_pan(HOME_POS)
        self.q_bins, self.q_bins_high = {}, {}
        d = mujoco.MjData(model)
        mujoco.mj_forward(model, d)
        for b in set(self.bins.values()):
            pos = d.site(f"bin_{b}").xpos.copy()
            pos[2] = RELEASE_Z
            self.q_bins[b] = self._ik_from_pan(pos)
            pos[2] = SAFE_Z + 0.06            # on arrive au-dessus du bac en hauteur, puis on descend
            self.q_bins_high[b] = self._ik_from_pan(pos)

    # ------------------------------------------------------------------ utilitaires
    def _ik_from_pan(self, pos):
        seed = HOME_Q.copy()
        seed[0] += np.arctan2(pos[1], pos[0]) - np.arctan2(0.492, -0.134)   # on tourne la base vers la cible
        q = self.ik.solve(seed, pos, seed, iters=80)
        return q

    def _set(self, state, t):
        self.state, self.t_state = state, t

    def _log(self, t, kind, **kw):
        self.events.append(dict(t=round(t, 3), event=kind, obj=self.obj, **kw))

    def _top(self, name):
        return self.specs[name].half_height() * 2

    def _contact(self, d, name):
        return self.grip.held == name

    def _held(self, d, name, tcp):
        return self.grip.held == name

    def _intercept(self, name, t, ee):
        """Plus petit délai T tel que le bras puisse être au-dessus du déchet à t+T."""
        p0, v = self.per.predict(name, t)
        if p0 is None:
            return None, None
        for T in np.arange(0.0, 4.0, 0.02):
            p = p0 + v * T
            if p[0] > X_MAX:
                return None, None
            if p[0] < X_MIN:
                continue
            goal = p + np.array([self.p.x_offset, self.p.y_offset, self._top(name) / 2 + self.p.hover])
            if 1.3 * np.linalg.norm(goal - ee) / self.p.v_max + 0.05 <= T:
                return goal, T
        return None, None

    def _choose(self, t, ee):
        best, best_x = None, -np.inf
        for name in self.per.tracks:
            if name in self.done or self.attempts.get(name, 0) >= self.p.max_attempts:
                continue
            goal, _ = self._intercept(name, t, ee)
            if goal is None:
                continue
            p, _ = self.per.predict(name, t)
            if p[0] > best_x:          # le plus en aval d'abord : c'est le plus urgent
                best, best_x = name, p[0]
        return best

    def _obj_speed(self, d):
        bid = self.m.body(self.obj).id
        dof = self.m.jnt_dofadr[self.m.body_jntadr[bid]]
        return float(np.linalg.norm(d.qvel[dof:dof + 3]))

    def _finish(self, d, t, event=None, done=True, next_state="RETURN", **kw):
        if event:
            self._log(t, event, **kw)
        self.grip.vacuum = False
        if done or self.attempts.get(self.obj, 0) >= self.p.max_attempts:
            self.done.add(self.obj)
        self.obj = None
        self._set(next_state, t)

    # ------------------------------------------------------------------ boucle de contrôle
    def step(self, d: mujoco.MjData, t: float, dt: float):
        ee, _ = self.ik.tcp_pose(d)
        if self.target is None:
            self.target = ee.copy()
        self.ee_vel = (ee - self.ee_prev) / dt if self.ee_prev is not None else np.zeros(3)
        self.ee_prev = ee.copy()
        p, s = self.p, self.state
        joint_mode = False

        if s in TIMEOUTS and t - self.t_state > TIMEOUTS[s] and s not in ("TRANSPORT", "RETURN", "RELEASE"):
            self._finish(d, t, "timeout_" + s.lower(), done=False)
            s = self.state

        if s == "HOME":
            self.grip.vacuum = False
            self.goal = HOME_POS.copy()
            name = self._choose(t, ee)
            if name is not None and self.external_decision and not self.approved:
                self.pending = name               # on attend la décision de l'agent RL
            elif name is not None:
                self.pending, self.approved = None, False
                self.obj = name
                self.attempts[name] = self.attempts.get(name, 0) + 1
                self.attempt_start = t
                self._log(t, "select", cls_pred=self.per.labels.get(name))
                self._set("APPROACH", t)

        elif s in ("APPROACH", "TRACK", "DESCEND"):
            name = self.obj
            pnow, _ = self.per.predict(name, t + p.lag_comp)
            if pnow is None or pnow[0] > X_MAX + 0.05:
                self._finish(d, t, "missed_window", done=False)
            elif s == "APPROACH":
                goal, _ = self._intercept(name, t, ee)
                if goal is None:
                    self._finish(d, t, "intercept_infeasible", done=False)
                else:
                    self.goal = goal
                    over = pnow + np.array([p.x_offset, p.y_offset, self._top(name) / 2 + p.hover])
                    if np.linalg.norm(ee - over) < 0.04:
                        self._set("TRACK", t)
            else:
                xy = pnow[:2] + np.array([p.x_offset, p.y_offset])
                top_z = max(pnow[2] + self._top(name) / 2, CUP_BOTTOM_MIN)
                if s == "TRACK":
                    self.goal = np.array([*xy, top_z + p.hover])
                    if np.linalg.norm(ee[:2] - xy) > p.track_tol:
                        self._track_ok = t
                    elif t - getattr(self, "_track_ok", t) > p.track_time:
                        self.grip.vacuum = True
                        self._last_z, self._z_stall_t = ee[2], t
                        self._set("DESCEND", t)
                else:  # DESCEND
                    self.grip.vacuum = True
                    z_goal = max(top_z - p.press, CUP_BOTTOM_MIN, self.goal[2] - p.descend_speed * dt)
                    self.goal = np.array([*xy, z_goal])
                    if ee[2] < self._last_z - 0.002:
                        self._last_z, self._z_stall_t = ee[2], t
                    touching = self._contact(d, name)
                    bottom = ee[2] < top_z - 0.003 or ee[2] < CUP_BOTTOM_MIN + 0.002
                    stalled = t - self._z_stall_t > 0.15
                    if touching or bottom or stalled:
                        self._log(t, "contact" if touching else ("stalled" if stalled and not bottom else "reached_bottom"))
                        self.goal = np.array([*xy, ee[2] + 0.002])
                        self._set("LIFT", t)

        elif s == "LIFT":
            self.grip.vacuum = True
            if t - self.t_state < 0.06:          # courte pause : on suit le tapis le temps d'agripper
                _, v = self.per.predict(self.obj, t)
                if v is not None:
                    self.goal[:2] = self.goal[:2] + v[:2] * dt
            else:
                self.goal = np.array([ee[0], ee[1], SAFE_Z])
                if ee[2] > 0.12:
                    if self._held(d, self.obj, ee):
                        self._log(t, "lifted")
                        label = self.per.labels.get(self.obj)
                        self.bin_name = self.bins.get(label, "bourrage")
                        self._over_bin = False
                        self._set("TRANSPORT", t)
                    else:
                        self._finish(d, t, "grasp_failed", done=False)

        elif s == "TRANSPORT":
            self.grip.vacuum = True
            joint_mode = True
            high = self.q_bins_high[self.bin_name]
            if not self._over_bin and np.abs(self.q_des - high).max() < 0.02:
                self._over_bin = True
            q_goal = self.q_bins[self.bin_name] if self._over_bin else high
            heavy = self.specs[self.obj].mass > p.heavy_mass
            self._jvmax = p.joint_speed * (p.heavy_scale if heavy else 1.0)
            if np.abs(self.q_des - self.q_bins[self.bin_name]).max() >= 0.01:
                self._arrived = t                  # on attend que le déchet arrête de se balancer
            if not self._held(d, self.obj, ee):
                self._finish(d, t, "dropped")
            elif (self._over_bin and np.abs(self.q_des - q_goal).max() < 0.01 and np.linalg.norm(self.ee_vel) < 0.08
                  and (self._obj_speed(d) < 0.12 or t - self._arrived > 0.6)) \
                    or t - self.t_state > TIMEOUTS["TRANSPORT"]:
                self.grip.vacuum = False
                self._log(t, "release", bin=self.bin_name, cycle_time=round(t - self.attempt_start, 3))
                self.done.add(self.obj)
                self._set("RELEASE", t)

        elif s == "RELEASE":
            joint_mode = True
            q_goal = self.q_bins[self.bin_name]
            self.grip.vacuum = False
            if t - self.t_state > 0.25:
                self.obj = None
                self._set("RETURN", t)

        if self.state == "RETURN":
            joint_mode = True
            self._jvmax = p.joint_speed
            q_goal = self.q_home
            self.grip.vacuum = False
            if (np.abs(self.q_des - q_goal).max() < 0.02) or t - self.t_state > TIMEOUTS["RETURN"]:
                self.target = HOME_POS.copy()
                self.speed = 0.0
                self._set("HOME", t)

        # ---------------- génération de consigne
        q_prev = self.q_des.copy()
        if joint_mode:
            self._joint_move(q_goal, dt)
            self.target = ee.copy()
            self.integ[:] = 0.0
            ff = self.q_vel
        else:
            if self.state in ("TRACK", "DESCEND") or (self.state == "LIFT" and t - self.t_state < 0.06):
                self._servo(dt)          # suivi direct d'une cible mobile (le déchet)
            else:
                self._profiled(dt)       # déplacement libre, profil trapézoïdal
            # correction intégrale lente : compense l'affaissement dû à la gravité (servos à gain fini)
            self.integ = np.clip(self.integ + 3.0 * (self.target - ee) * dt, -0.03, 0.03)
            self.q_des = self.ik.solve(self.q_des, self.target + self.integ, HOME_Q)
            ff = (self.q_des - q_prev) / dt
            self.q_vel = ff
        # anticipation en vitesse : les servos position (PD) ont un retard de kv/kp sur une rampe
        d.ctrl[:6] = self.q_des + SERVO_LAG * ff

    # ------------------------------------------------------------------ générateurs de trajectoire
    def _joint_move(self, q_goal, dt):
        """Interpolation articulaire à vitesse et accélération bornées (articulation par articulation),
        sans discontinuité de vitesse : c'est ce qui ménage la ventouse lors des changements de phase."""
        err = q_goal - self.q_des
        dist = np.abs(err).max()
        vmax = getattr(self, "_jvmax", JOINT_VMAX)
        acc = JOINT_ACC * (vmax / JOINT_VMAX)
        if dist < 1e-5:
            v_des = np.zeros(6)
        else:
            v_des = err / dist * min(vmax, np.sqrt(2 * acc * dist))
        self.q_vel = self.q_vel + np.clip(v_des - self.q_vel, -acc * dt, acc * dt)
        step = self.q_vel * dt
        # ne pas dépasser la cible
        over = np.abs(step) > np.abs(err)
        step[over] = err[over]
        self.q_des = self.q_des + step

    def _servo(self, dt):
        step = self.goal - self.target
        n = np.linalg.norm(step)
        vmax = 0.8 * dt
        self.target = self.target + (step if n <= vmax else step * vmax / n)
        self.speed = min(n / dt, self.p.v_max)

    def _profiled(self, dt):
        step = self.goal - self.target
        dist = np.linalg.norm(step)
        if dist < 1e-6:
            self.speed = 0.0
            return
        self.speed = min(self.p.v_max, self.speed + ACCEL * dt, np.sqrt(2 * ACCEL * dist))
        self.target = self.target + step * min(1.0, self.speed * dt / dist)
