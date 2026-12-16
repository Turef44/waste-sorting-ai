"""Perception simulée : une caméra au-dessus du tapis observe les déchets.

Modèle réaliste mais simple : mesures à fréquence fixe, bruit gaussien sur la position, latence,
et estimation de la vitesse par régression linéaire sur une fenêtre glissante.
La classe du déchet est fournie par un "classifieur" : vérité terrain par défaut, avec un taux
d'erreur réglable, ou une fonction externe (branchement prévu avec la partie 1 du projet).
"""
from collections import deque

import numpy as np


class Track:
    def __init__(self, window: int):
        self.t = deque(maxlen=window)
        self.p = deque(maxlen=window)

    def add(self, t, p):
        self.t.append(t)
        self.p.append(p)

    def estimate(self, t_query: float):
        """Position prédite à t_query et vitesse estimée."""
        if len(self.t) == 0:
            return None, None
        t = np.array(self.t)
        P = np.array(self.p)
        if len(t) < 3:
            return P[-1].copy(), np.zeros(3)
        A = np.vstack([t - t[-1], np.ones_like(t)]).T
        coef, *_ = np.linalg.lstsq(A, P, rcond=None)
        v, p_last = coef[0], coef[1]
        v[2] = 0.0
        return p_last + v * (t_query - t[-1]), v


class Perception:
    def __init__(self, rng, rate_hz=30.0, pos_noise=0.0, latency=0.0, window=10,
                 class_error=0.0, classes=None, classifier=None, latency_known=True):
        self.rng = rng
        self.period = 1.0 / rate_hz
        self.noise = pos_noise
        self.latency = latency
        self.latency_known = latency_known   # False : mesures horodatées à leur arrivée (retard non compensé)
        self.window = window
        self.class_error = class_error
        self.classes = classes or []
        self.classifier = classifier
        self.tracks = {}
        self.labels = {}
        self._buffer = deque()
        self._next = 0.0

    def reset_object(self, name):
        self.tracks.pop(name, None)
        self.labels.pop(name, None)

    def observe(self, t, visible: dict, true_classes: dict):
        """visible : {nom: position vraie (3,)} des déchets sur le tapis, dans le champ de la caméra."""
        if t + 1e-9 < self._next:
            self._release(t)
            return
        self._next = t + self.period
        for name, p in visible.items():
            meas = p + self.rng.normal(0, self.noise, 3) * np.array([1, 1, 0.3])
            self._buffer.append((t + self.latency, t, name, meas))
            if name not in self.labels:
                self.labels[name] = self._classify(name, true_classes[name])
        self._release(t)

    def _release(self, t):
        while self._buffer and self._buffer[0][0] <= t + 1e-9:
            t_arr, t_meas, name, meas = self._buffer.popleft()
            if not self.latency_known:
                t_meas = t_arr
            self.tracks.setdefault(name, Track(self.window)).add(t_meas, meas)

    def _classify(self, name, true_cls):
        if self.classifier is not None:
            return self.classifier(name, true_cls)
        if self.class_error > 0 and self.rng.random() < self.class_error:
            return self.rng.choice([c for c in self.classes if c != true_cls])
        return true_cls

    def predict(self, name, t_query):
        tr = self.tracks.get(name)
        return (None, None) if tr is None else tr.estimate(t_query)


class ConfusionClassifier:
    """Branchement avec la partie 1 : classe prédite tirée d'une matrice de confusion.

    La partie 1 (active sensing RGB / hyperspectral) produit une matrice de confusion
    (lignes = vraie classe, colonnes = classe prédite). On l'utilise ici pour simuler les erreurs
    de classification et mesurer leur effet sur la qualité du tri en bout de chaîne.
    Format CSV attendu : première colonne = vraie classe, en-tête = classes prédites, valeurs = effectifs.
    """

    def __init__(self, csv_path, rng=None):
        import csv
        rows = list(csv.reader(open(csv_path)))
        self.pred_classes = rows[0][1:]
        self.table = {}
        for r in rows[1:]:
            counts = np.array([float(x) for x in r[1:]])
            self.table[r[0]] = counts / counts.sum()
        self.rng = rng or np.random.default_rng(0)

    def __call__(self, name, true_cls):
        p = self.table.get(str(true_cls))
        if p is None:
            return true_cls
        return self.pred_classes[self.rng.choice(len(p), p=p)]
