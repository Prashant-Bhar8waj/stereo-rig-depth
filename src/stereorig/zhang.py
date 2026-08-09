"""First values for the camera numbers, after Zhang (2000), "A flexible new technique for camera calibration".

1. One homography per picture: board plane to image.
2. Each homography gives two linear equations on B = K^-T K^-1. Three or more pictures fix B.
3. K comes out of B in closed form; the pose of each picture comes out of K and its homography.
4. Two radial distortion numbers by linear least squares, with everything else held.
"""
from __future__ import annotations

import numpy as np

from .camera import rotation_vector


def _normaliser(p):
    """Hartley normalisation: centre at 0, mean distance sqrt(2)."""
    c = p.mean(0)
    s = np.sqrt(2) / np.mean(np.linalg.norm(p - c, axis=1))
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])


def homography(src, dst) -> np.ndarray:
    """3 x 3 H with dst ~ H src, from N >= 4 point pairs (N, 2), by the normalised DLT."""
    Ts, Td = _normaliser(src), _normaliser(dst)
    s = np.c_[src, np.ones(len(src))] @ Ts.T
    d = np.c_[dst, np.ones(len(dst))] @ Td.T
    rows = []
    for (x, y, _), (u, v, _) in zip(s, d):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, Vt = np.linalg.svd(np.asarray(rows))
    H = np.linalg.inv(Td) @ Vt[-1].reshape(3, 3) @ Ts
    return H / H[2, 2]


def _v(H, i, j):
    h = H.T
    return np.array([h[i, 0] * h[j, 0], h[i, 0] * h[j, 1] + h[i, 1] * h[j, 0], h[i, 1] * h[j, 1],
                     h[i, 2] * h[j, 0] + h[i, 0] * h[j, 2], h[i, 2] * h[j, 1] + h[i, 1] * h[j, 2], h[i, 2] * h[j, 2]])


class Degenerate(ValueError):
    """The pictures do not fix the camera matrix, for example because all boards are parallel."""


def intrinsics(Hs) -> np.ndarray:
    """fx, fy, cx, cy from three or more homographies (zero skew). Raises Degenerate if B is not usable."""
    V = []
    for H in Hs:
        V.append(_v(H, 0, 1))
        V.append(_v(H, 0, 0) - _v(H, 1, 1))
    V.append([0, 1, 0, 0, 0, 0])                     # zero skew
    _, sv, Vt = np.linalg.svd(np.asarray(V))
    b11, b12, b22, b13, b23, b33 = Vt[-1]
    if b11 < 0:
        b11, b12, b22, b13, b23, b33 = -Vt[-1]
    den = b11 * b22 - b12 * b12
    if den <= 0 or b11 <= 0:
        raise Degenerate("B is not positive definite")
    cy = (b12 * b13 - b11 * b23) / den
    lam = b33 - (b13 * b13 + cy * (b12 * b13 - b11 * b23)) / b11
    if lam / b11 <= 0 or lam * b11 / den <= 0:
        raise Degenerate("negative focal length squared")
    fx = np.sqrt(lam / b11)
    fy = np.sqrt(lam * b11 / den)
    cx = -b13 * fx * fx / lam
    return np.array([fx, fy, cx, cy])


def pose(K, H) -> np.ndarray:
    """rvec and tvec of the board from K and its homography. R is made orthonormal by an SVD."""
    A = np.linalg.inv(K) @ H
    lam = 1 / np.linalg.norm(A[:, 0])
    r1, r2, t = lam * A[:, 0], lam * A[:, 1], lam * A[:, 2]
    if t[2] < 0:                                     # the board must be in front of the camera
        r1, r2, t = -r1, -r2, -t
    U, _, Vt = np.linalg.svd(np.c_[r1, r2, np.cross(r1, r2)])
    R = U @ Vt
    if np.linalg.det(R) < 0:
        R = U @ np.diag([1, 1, -1]) @ Vt
    return np.r_[rotation_vector(R), t]


def radial(K, poses, board, observed) -> np.ndarray:
    """k1, k2 by linear least squares, as in section 3.3 of the paper."""
    from .camera import rodrigues
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    D, d = [], []
    for p, uv in zip(poses, observed):
        Xc = board @ rodrigues(p[:3]).T + p[3:]
        x, y = Xc[:, 0] / Xc[:, 2], Xc[:, 1] / Xc[:, 2]
        r2 = x * x + y * y
        u0, v0 = fx * x + cx, fy * y + cy
        D += [np.c_[(u0 - cx) * r2, (u0 - cx) * r2 * r2], np.c_[(v0 - cy) * r2, (v0 - cy) * r2 * r2]]
        d += [uv[:, 0] - u0, uv[:, 1] - v0]
    k, *_ = np.linalg.lstsq(np.vstack(D), np.concatenate(d), rcond=None)
    return k


def initial(board, observed, size) -> tuple[np.ndarray, list[np.ndarray], bool]:
    """Camera numbers and poses to start the refinement from.

    Returns (cam, poses, zhang_ok). If Zhang's closed form fails, the start is the guess OpenCV
    also uses for planar targets: focal length from the homographies with the centre in the middle."""
    Hs = [homography(board[:, :2], uv) for uv in observed]
    try:
        fx, fy, cx, cy = intrinsics(Hs)
        # a start is only used if it is physically possible: centre inside the image, square-ish pixels
        ok = (0.2 * size[0] < fx < 20 * size[0] and 0.8 < fy / fx < 1.25
              and 0 < cx < size[0] and 0 < cy < size[1])
    except Degenerate:
        ok = False
    if not ok:
        cx, cy = (size[0] - 1) / 2, (size[1] - 1) / 2
        fx = fy = _focal_with_centre(Hs, cx, cy) or size[0]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    poses = [pose(K, H) for H in Hs]
    k1, k2 = radial(K, poses, board, observed)
    return np.array([fx, fy, cx, cy, k1, k2, 0, 0, 0]), poses, ok


def _focal_with_centre(Hs, cx, cy):
    """One focal length (fx = fy) from the homographies with the centre known; None if it cannot be found."""
    T = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]])
    A, b = [], []
    for H in Hs:
        h = T @ H
        a1, a2 = h[:, 0], h[:, 1]
        A.append(a1[0] * a2[0] + a1[1] * a2[1]); b.append(-a1[2] * a2[2])
        A.append(a1[0] ** 2 + a1[1] ** 2 - a2[0] ** 2 - a2[1] ** 2); b.append(-(a1[2] ** 2 - a2[2] ** 2))
    A, b = np.asarray(A), np.asarray(b)
    inv_f2 = (A @ b) / (A @ A) if A @ A > 0 else -1
    return float(1 / np.sqrt(inv_f2)) if inv_f2 > 0 else None
