"""Two cameras fixed to each other: their relation, its calibration, rectification and depth.

Camera 1 is the reference. A point X in camera 1 coordinates is at R X + T in camera 2 coordinates.
The baseline is the length of T, in the board's unit (mm here).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .camera import pixel_to_ray, project, rodrigues, rotation_vector


@dataclass
class Rig:
    cam1: np.ndarray        # 9 camera numbers each
    cam2: np.ndarray
    R: np.ndarray           # 3 x 3, camera 1 to camera 2
    T: np.ndarray           # 3, mm

    @property
    def baseline(self) -> float:
        return float(np.linalg.norm(self.T))

    def turned(self, axis_deg) -> "Rig":
        """The same rig after camera 2 has turned by a small rotation, given in degrees about its own x, y, z."""
        D = rodrigues(np.radians(np.asarray(axis_deg, float)))
        return Rig(self.cam1, self.cam2, D @ self.R, D @ self.T)


def pose2(rig_R, rig_T, pose1) -> np.ndarray:
    """The board pose in camera 2 from its pose in camera 1."""
    R1 = rodrigues(pose1[:3])
    return np.r_[rotation_vector(rig_R @ R1), rig_R @ pose1[3:6] + rig_T]


def lm(fun, x0, max_iter: int = 100, tol: float = 1e-12):
    """A plain Levenberg-Marquardt with a finite-difference Jacobian. Returns (x, residual, J)."""
    x = np.asarray(x0, float).copy()
    r = fun(x)
    cost, lam = r @ r, 1e-3

    def jac(x, r):
        J = np.empty((len(r), len(x)))
        for k in range(len(x)):
            h = 1e-7 * max(1.0, abs(x[k]))
            x2 = x.copy(); x2[k] += h
            J[:, k] = (fun(x2) - r) / h
        return J

    for _ in range(max_iter):
        J = jac(x, r)
        A, g = J.T @ J, J.T @ r
        while lam < 1e12:
            x2 = x - np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), g)
            r2 = fun(x2)
            if r2 @ r2 < cost:
                rel = (cost - r2 @ r2) / cost
                x, r, cost, lam = x2, r2, r2 @ r2, max(lam / 10, 1e-12)
                break
            lam *= 10
        else:
            break
        if rel < tol:
            break
    return x, r, jac(x, r)


def calibrate_pair(board, obs1, obs2, cam1, cam2, poses1) -> tuple[Rig, float]:
    """R and T from pictures where both cameras see the board, intrinsics held fixed (note 12, step 4).
    poses1: the board pose in camera 1 for each pair, as start values. Returns (rig, rms in px)."""
    from .refine import solve_pose
    from . import zhang
    starts = []
    for o2, p1 in zip(obs2, poses1):
        H = zhang.homography(board[:, :2], o2)
        p2, _ = solve_pose(board, o2, cam2, zhang.pose(np.array([[cam2[0], 0, cam2[2]], [0, cam2[1], cam2[3]], [0, 0, 1]]), H))
        R12 = rodrigues(p2[:3]) @ rodrigues(p1[:3]).T
        starts.append(np.r_[rotation_vector(R12), p2[3:] - R12 @ p1[3:]])
    x0 = np.r_[np.median(starts, 0), np.concatenate(poses1)]

    def residual(x):
        R, T = rodrigues(x[:3]), x[3:6]
        out = []
        for j, (o1, o2) in enumerate(zip(obs1, obs2)):
            p1 = x[6 + 6 * j: 12 + 6 * j]
            out += [(o1 - project(board, cam1, p1)).ravel(), (o2 - project(board, cam2, pose2(R, T, p1))).ravel()]
        return np.concatenate(out)

    x, r, _ = lm(residual, x0)
    return Rig(cam1, cam2, rodrigues(x[:3]), x[3:6]), float(np.sqrt(np.mean(r.reshape(-1, 2) ** 2) * 2))


def triangulate(rig: Rig, uv1, uv2) -> np.ndarray:
    """Midpoint of the two rays, in camera 1 coordinates (mm)."""
    d1 = np.c_[pixel_to_ray(uv1, rig.cam1), np.ones(len(uv1))]
    d2 = np.c_[pixel_to_ray(uv2, rig.cam2), np.ones(len(uv2))] @ rig.R      # into camera 1 axes
    return _mid(d1, d2, -rig.R.T @ rig.T)


def _mid(d1, d2, c2):
    """Closest points on ray 1 (through 0) and ray 2 (through c2), and their midpoint."""
    a, b, c = (d1 * d1).sum(1), (d1 * d2).sum(1), (d2 * d2).sum(1)
    d, e = (d1 * c2).sum(1), (d2 * c2).sum(1)
    den = a * c - b * b
    s = (c * d - b * e) / den                  # along ray 1
    t = (b * d - a * e) / den                  # along ray 2
    return (d1 * s[:, None] + c2 + d2 * t[:, None]) / 2


@dataclass
class Rectified:
    """Two virtual cameras with the same K, turned so that matching points share an image row."""
    R1: np.ndarray          # rotation from camera 1 axes to rectified axes
    R2: np.ndarray          # rotation from camera 2 axes to rectified axes
    f: float
    cx: float
    cy: float
    baseline: float

    def pixels(self, rig: Rig, uv, which: int) -> np.ndarray:
        cam, Rr = (rig.cam1, self.R1) if which == 1 else (rig.cam2, self.R2)
        d = np.c_[pixel_to_ray(uv, cam), np.ones(len(uv))] @ Rr.T
        return np.c_[self.f * d[:, 0] / d[:, 2] + self.cx, self.f * d[:, 1] / d[:, 2] + self.cy]

    def depth(self, disparity) -> np.ndarray:
        """Z = f B / d, in rectified camera 1 coordinates."""
        return self.f * self.baseline / disparity


def rectify(rig: Rig) -> Rectified:
    """New x axis along the baseline, z as close to camera 1's viewing direction as possible."""
    c2 = -rig.R.T @ rig.T
    e1 = c2 / np.linalg.norm(c2)
    e2 = np.cross([0, 0, 1.0], e1); e2 /= np.linalg.norm(e2)
    e3 = np.cross(e1, e2)
    Rr = np.stack([e1, e2, e3])
    f = (rig.cam1[0] + rig.cam1[1] + rig.cam2[0] + rig.cam2[1]) / 4
    return Rectified(Rr, Rr @ rig.R.T, f, rig.cam1[2], rig.cam1[3], rig.baseline)


def measure(rig: Rig, uv1, uv2):
    """Rectify both sets of matched pixels with the rig's calibration.
    Returns (row difference, disparity, depth along the rectified axis, rectification)."""
    rect = rectify(rig)
    a, b = rect.pixels(rig, uv1, 1), rect.pixels(rig, uv2, 2)
    d = a[:, 0] - b[:, 0]
    return a[:, 1] - b[:, 1], d, rect.depth(d), rect
