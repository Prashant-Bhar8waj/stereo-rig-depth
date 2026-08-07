"""All numbers refined together: Levenberg-Marquardt on the reprojection error, written out by hand.

The unknowns are the 9 camera numbers plus 6 pose numbers per picture. A camera number moves the
corners of every picture, a pose number only those of its own picture, so the Jacobian is built
block by block with finite differences.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .camera import N_CAM, project


@dataclass
class Result:
    cam: np.ndarray                     # the 9 camera numbers
    poses: list[np.ndarray]             # 6 numbers per picture
    rms: float                          # RMS reprojection error in pixels
    per_picture: np.ndarray             # RMS per picture
    residuals: list[np.ndarray]         # observed minus projected, (N, 2) per picture
    std: np.ndarray                     # standard deviation of each camera number, from the covariance
    iterations: int
    history: list[float] = field(default_factory=list)


def residuals(cam, poses, board, observed):
    return [uv - project(board, cam, p) for uv, p in zip(observed, poses)]


def _jacobian(cam, poses, board, observed, free):
    """Dense Jacobian of the stacked residuals with respect to the free camera numbers and all poses."""
    m = sum(2 * len(o) for o in observed)
    n_free = int(free.sum())
    J = np.zeros((m, n_free + 6 * len(poses)))
    base = [project(board, cam, p) for p in poses]
    rows = np.cumsum([0] + [2 * len(o) for o in observed])
    col = 0
    for k in np.flatnonzero(free):
        h = 1e-6 * max(1.0, abs(cam[k]))
        c2 = cam.copy(); c2[k] += h
        for j, p in enumerate(poses):
            J[rows[j]:rows[j + 1], col] = -((project(board, c2, p) - base[j]) / h).ravel()
        col += 1
    for j, p in enumerate(poses):
        for k in range(6):
            h = 1e-7 if k < 3 else 1e-6 * max(1.0, abs(p[k]))
            p2 = p.copy(); p2[k] += h
            J[rows[j]:rows[j + 1], n_free + 6 * j + k] = -((project(board, cam, p2) - base[j]) / h).ravel()
    return J


def calibrate(board, observed, cam0, poses0, free=None, max_iter: int = 100, tol: float = 1e-10) -> Result:
    """free: which of the 9 camera numbers to estimate (default all). The others keep their start value."""
    free = np.ones(N_CAM, bool) if free is None else np.asarray(free, bool)
    cam, poses = np.array(cam0, float), [np.array(p, float) for p in poses0]

    def stack(c, ps):
        return np.concatenate([r.ravel() for r in residuals(c, ps, board, observed)])

    def step_to(c, ps, delta):
        c = c.copy(); c[free] += delta[:free.sum()]
        ps = [p + delta[free.sum() + 6 * j: free.sum() + 6 * j + 6] for j, p in enumerate(ps)]
        return c, ps

    r = stack(cam, poses)
    cost, lam, history, it = r @ r, 1e-3, [float(np.sqrt(np.mean(r * r) * 2))], 0
    for it in range(1, max_iter + 1):
        J = _jacobian(cam, poses, board, observed, free)
        A, g = J.T @ J, J.T @ r
        improved = False
        while lam < 1e12:
            delta = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), -g)
            c2, p2 = step_to(cam, poses, delta)
            r2 = stack(c2, p2)
            if r2 @ r2 < cost:
                improved = True
                rel = (cost - r2 @ r2) / cost
                cam, poses, r, cost, lam = c2, p2, r2, r2 @ r2, max(lam / 10, 1e-12)
                break
            lam *= 10
        history.append(float(np.sqrt(np.mean(r * r) * 2)))
        if not improved or rel < tol:
            break

    J = _jacobian(cam, poses, board, observed, free)
    dof = max(1, len(r) - J.shape[1])
    cov = np.linalg.pinv(J.T @ J) * (r @ r) / dof
    std = np.zeros(N_CAM)
    std[free] = np.sqrt(np.clip(np.diag(cov)[:free.sum()], 0, None))
    res = residuals(cam, poses, board, observed)
    per = np.array([np.sqrt(np.mean(np.sum(e * e, 1))) for e in res])
    allr = np.concatenate(res)
    return Result(cam, poses, float(np.sqrt(np.mean(np.sum(allr * allr, 1)))), per, res, std, it, history)


def solve_pose(board, observed, cam, pose0, max_iter: int = 50) -> tuple[np.ndarray, float]:
    """The pose of one picture with the camera numbers held fixed. Returns (pose, rms)."""
    out = calibrate(board, [observed], cam, [pose0], free=np.zeros(N_CAM, bool), max_iter=max_iter)
    return out.poses[0], out.rms
