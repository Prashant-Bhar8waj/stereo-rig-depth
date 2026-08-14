"""Finding and undoing a small turn of camera 2 after calibration.

The drift is modelled as camera 2 turning about its own centre: three numbers. Intrinsics and the
position of camera 2 stay as calibrated. Two ways to find the three numbers:
  from_matches  matched points of an unknown scene, through the epipolar constraint
  from_board    pictures of the calibration board, whose known size also fixes the depth
"""
from __future__ import annotations

import numpy as np

from .camera import pixel_to_ray, rodrigues, rotation_vector
from .stereo import Rig, lm


def _sampson(E, x1, x2):
    """Sampson distance of matches on the z = 1 planes (first-order distance to the epipolar constraint)."""
    Ex1, Etx2 = x1 @ E.T, x2 @ E
    num = (x2 * Ex1).sum(1)
    den = Ex1[:, 0] ** 2 + Ex1[:, 1] ** 2 + Etx2[:, 0] ** 2 + Etx2[:, 1] ** 2
    return num / np.sqrt(den)


def _skew(t):
    return np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])


def from_matches(rig: Rig, uv1, uv2) -> Rig:
    """Refit the turn of camera 2 (three numbers) to matched pixels of an unknown scene.
    Camera 2 is assumed to have turned about its own centre, so the baseline stays as calibrated."""
    x1 = np.c_[pixel_to_ray(uv1, rig.cam1), np.ones(len(uv1))]
    x2 = np.c_[pixel_to_ray(uv2, rig.cam2), np.ones(len(uv2))]
    f = rig.cam1[0]

    def residual(w):
        D = rodrigues(w)
        R, t = D @ rig.R, D @ rig.T
        return f * _sampson(_skew(t / np.linalg.norm(t)) @ R, x1, x2)      # roughly in pixels

    w, _, _ = lm(residual, np.zeros(3))
    return rig.turned(np.degrees(w))


def from_board(rig: Rig, board, obs1, obs2, poses1) -> Rig:
    """Refit the turn of camera 2 from pairs that show the board. The board's known size makes the
    depth known, which matches alone cannot give."""
    from .camera import project
    from .stereo import pose2

    def residual(x):
        D = rodrigues(x[:3])
        R, T = D @ rig.R, D @ rig.T
        out = []
        for j, (o1, o2) in enumerate(zip(obs1, obs2)):
            p1 = x[3 + 6 * j: 9 + 6 * j]
            out += [(o1 - project(board, rig.cam1, p1)).ravel(), (o2 - project(board, rig.cam2, pose2(R, T, p1))).ravel()]
        return np.concatenate(out)

    x, _, _ = lm(residual, np.r_[np.zeros(3), np.concatenate(poses1)])
    return rig.turned(np.degrees(x[:3]))


def rotation_error_deg(Ra, Rb) -> float:
    return float(np.degrees(np.linalg.norm(rotation_vector(Ra @ Rb.T))))
