"""Environnement Gymnasium pour la phase RL (après le contrôleur classique).

Idée : on ne demande pas au RL de réapprendre toute la commande du bras (trop long à entraîner
en quelques semaines). On garde la machine à états du contrôleur classique, et l'agent choisit,
pour CHAQUE déchet, les réglages de la saisie à partir de ce qu'il voit du déchet :

    action (6 valeurs dans [-1, 1]) ->  décalage x, décalage y du point de prise,
                                        anticipation (lag_comp), hauteur de survol,
                                        vitesse de descente, tolérance de suivi
    observation (14 valeurs)        ->  position et vitesse prédites du déchet, temps restant avant
                                        la sortie de la fenêtre de prise, dimensions estimées,
                                        classe prédite (one-hot), vitesse du tapis
    récompense                      ->  +1 trié dans le bon bac, -0,5 mauvais bac, -1 raté ou tombé,
                                        -0,02 par seconde écoulée (incite à aller vite)

Une "étape" RL = une décision de saisie. Action nulle = réglages par défaut du contrôleur
classique : c'est la référence à battre.
"""
import copy

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .catalog import CLASSES
from .controller import X_MAX, ControllerParams
from .sim import Episode, EpisodeConfig

REWARD = {"correct_bin": 1.0, "wrong_bin": -0.5, "missed": -1.0, "dropped": -1.0}
TIME_PENALTY = 0.02


def action_to_params(a, base: ControllerParams) -> ControllerParams:
    a = np.clip(np.asarray(a, dtype=float), -1, 1)
    p = copy.copy(base)
    p.x_offset = 0.02 * a[0]
    p.y_offset = 0.02 * a[1]
    p.lag_comp = base.lag_comp + 0.05 * a[2]          # 0 .. 0,10 s
    p.hover = base.hover + 0.03 * a[3]                # 5 .. 11 cm
    p.descend_speed = base.descend_speed * (1 + 0.5 * a[4])
    p.track_tol = base.track_tol * (1 + 0.6 * a[5])
    return p


class ConveyorPickEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, belt_speed=(0.15, 0.5), n_objects=6, spawn_interval=3.5, pos_noise=0.005, seed=0):
        self.belt_speed = belt_speed
        self.n_objects = n_objects
        self.spawn_interval = spawn_interval
        self.pos_noise = pos_noise
        self.base = ControllerParams()
        self.action_space = spaces.Box(-1, 1, (6,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (8 + len(CLASSES),), np.float32)
        self._rng = np.random.default_rng(seed)
        self.ep = None

    # ------------------------------------------------------------------
    def _obs(self, name):
        ep = self.ep
        t = ep.d.time
        p, v = ep.per.predict(name, t)
        spec = ep.ctrl.specs[name]
        t_left = (X_MAX - p[0]) / max(v[0], 1e-3)
        cls = ep.per.labels.get(name)
        onehot = [1.0 if c == cls else 0.0 for c in CLASSES]
        return np.array([p[0], p[1] - 0.4, v[0], v[1], min(t_left, 10.0),
                         spec.length, spec.width, ep.cfg.belt_speed, *onehot], dtype=np.float32)

    def _advance(self):
        """Fait tourner la simulation jusqu'à la prochaine décision de saisie (ou la fin)."""
        ep = self.ep
        reward, t0 = 0.0, ep.d.time
        seen = {i for i, o in enumerate(ep.outcome) if o is not None}
        ep.ctrl.pending = None
        while not ep.finished(ep.d.time):
            ep.step_control()
            if ep.ctrl.pending is not None:
                self._pending = ep.ctrl.pending
                break
        for i, o in enumerate(ep.outcome):
            if o is not None and i not in seen:
                reward += REWARD.get(o, 0.0)
        reward -= TIME_PENALTY * (ep.d.time - t0)
        done = ep.finished(ep.d.time)
        if done:   # déchets jamais résolus en fin d'épisode : comptés comme ratés
            reward += sum(REWARD["missed"] for i, o in enumerate(ep.outcome) if o is None and i not in seen)
        return reward, done

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        lo, hi = self.belt_speed if isinstance(self.belt_speed, tuple) else (self.belt_speed,) * 2
        cfg = EpisodeConfig(n_objects=self.n_objects, belt_speed=float(self._rng.uniform(lo, hi)),
                            spawn_interval=self.spawn_interval, pos_noise=self.pos_noise,
                            seed=int(self._rng.integers(1 << 30)))
        self.ep = Episode(cfg)
        self.ep.ctrl.external_decision = True
        self._pending = None
        _, done = self._advance()
        obs = self._obs(self._pending) if not done else np.zeros(self.observation_space.shape, np.float32)
        return obs, {}

    def step(self, action):
        ep = self.ep
        ep.ctrl.p = action_to_params(action, self.base)
        ep.ctrl.approved = True       # la saisie du déchet observé est lancée avec ces réglages
        reward, done = self._advance()
        obs = self._obs(self._pending) if not done else np.zeros(self.observation_space.shape, np.float32)
        return obs, reward, done, False, {"results": ep.results() if done else None}
