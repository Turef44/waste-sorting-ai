"""Cinématique inverse différentielle (moindres carrés amortis) pour le point outil de la ventouse.

Contrainte : position 3D + axe de la ventouse vertical vers le bas (5 contraintes). Le degré de
liberté restant (rotation autour de l'axe vertical) est utilisé pour rester proche de la posture
de référence (projection dans le noyau du jacobien).
"""
import mujoco
import numpy as np

DOWN = np.array([0.0, 0.0, -1.0])


class DiffIK:
    def __init__(self, model: mujoco.MjModel, site: str = "tcp", n_arm: int = 6, damping: float = 0.03):
        self.m = model
        self.site = model.site(site).id
        self.n = n_arm
        self.lam = damping
        self.jacp = np.zeros((3, model.nv))
        self.jacr = np.zeros((3, model.nv))
        self.scratch = mujoco.MjData(model)
        self.lo = model.jnt_range[:n_arm, 0].copy()
        self.hi = model.jnt_range[:n_arm, 1].copy()

    def solve(self, q0: np.ndarray, target: np.ndarray, q_ref: np.ndarray, iters: int = 4) -> np.ndarray:
        d = self.scratch
        q = q0.copy()
        for _ in range(iters):
            d.qpos[:self.n] = q
            mujoco.mj_kinematics(self.m, d)
            mujoco.mj_comPos(self.m, d)
            mujoco.mj_jacSite(self.m, d, self.jacp, self.jacr, self.site)
            pos = d.site_xpos[self.site]
            zaxis = d.site_xmat[self.site].reshape(3, 3)[:, 2]
            e = np.concatenate([target - pos, np.cross(zaxis, DOWN)])
            J = np.vstack([self.jacp[:, :self.n], self.jacr[:, :self.n]])
            JJt = J @ J.T + self.lam ** 2 * np.eye(6)
            Jpinv = J.T @ np.linalg.inv(JJt)
            dq = Jpinv @ e + (np.eye(self.n) - Jpinv @ J) @ (0.2 * (q_ref - q))
            q = np.clip(q + dq, self.lo, self.hi)
        return q

    def tcp_pose(self, d: mujoco.MjData):
        return d.site_xpos[self.site].copy(), d.site_xmat[self.site].reshape(3, 3)[:, 2].copy()
