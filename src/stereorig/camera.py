"""The camera model: pinhole projection, Brown distortion, then the camera matrix.

    pixel = K( D( projection( R X + t ) ) )

Parameters are kept in one flat vector so the optimiser can treat them alike:
    intrinsics  fx, fy, cx, cy                 (pixels)
    distortion  k1, k2, p1, p2, k3             (no unit)
    pose        rx, ry, rz, tx, ty, tz         (rotation vector in radians, shift in the board's unit)
"""
from __future__ import annotations

import numpy as np

N_CAM = 9            # fx fy cx cy k1 k2 p1 p2 k3
CAM_NAMES = ["fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3"]


def rodrigues(rvec) -> np.ndarray:
    """Rotation vector (axis times angle) to a 3 x 3 rotation matrix."""
    rvec = np.asarray(rvec, float)
    angle = np.linalg.norm(rvec)
    if angle < 1e-12:
        kx, ky, kz = rvec
        return np.eye(3) + np.array([[0, -kz, ky], [kz, 0, -kx], [-ky, kx, 0]])
    k = rvec / angle
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * Kx + (1 - np.cos(angle)) * Kx @ Kx


def rotation_vector(R) -> np.ndarray:
    """3 x 3 rotation matrix to a rotation vector. Inverse of rodrigues()."""
    R = np.asarray(R, float)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    angle = np.arctan2(np.linalg.norm(w) / 2, (np.trace(R) - 1) / 2)     # atan2 stays accurate near 0 and 180 degrees
    if angle < 1e-9:
        return w / 2
    if np.pi - angle < 1e-4:                          # near 180 degrees w is tiny; read the axis from the symmetric part
        axis = np.sqrt(np.maximum((np.diag(R) + 1) / 2, 0))
        i = int(np.argmax(axis))
        axis[np.arange(3) != i] = (R[i] + R[:, i])[np.arange(3) != i] / (4 * axis[i])
        axis /= np.linalg.norm(axis)
        if axis @ w < 0:
            axis = -axis
        return axis * angle
    return w / (2 * np.sin(angle)) * angle


def matrix(cam) -> np.ndarray:
    fx, fy, cx, cy = cam[:4]
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])


def distort(xy, dist) -> np.ndarray:
    """Brown model on normalised coordinates (the plane at z = 1)."""
    k1, k2, p1, p2, k3 = dist
    x, y = xy[:, 0], xy[:, 1]
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.stack([xd, yd], 1)


def undistort(xy_d, dist, iterations: int = 30) -> np.ndarray:
    """Inverse of distort() by fixed-point iteration. Good for normal lenses, not for fisheyes."""
    xy = xy_d.copy()
    for _ in range(iterations):
        err = distort(xy, dist) - xy_d
        xy = xy - err
    return xy


def project(points, cam, pose) -> np.ndarray:
    """Board points (N, 3) to pixels (N, 2). cam: the 9 camera numbers. pose: rvec and tvec, 6 numbers."""
    R = rodrigues(pose[:3])
    Xc = points @ R.T + pose[3:6]
    xy = Xc[:, :2] / Xc[:, 2:3]
    xy = distort(xy, cam[4:9])
    return np.stack([cam[0] * xy[:, 0] + cam[2], cam[1] * xy[:, 1] + cam[3]], 1)


def pixel_to_ray(uv, cam) -> np.ndarray:
    """Pixels (N, 2) to points on the z = 1 plane, undoing K and the distortion."""
    xy_d = np.stack([(uv[:, 0] - cam[2]) / cam[0], (uv[:, 1] - cam[3]) / cam[1]], 1)
    return undistort(xy_d, cam[4:9])


def map_difference(cam_a, cam_b, size, step: int = 8, align: bool = True) -> np.ndarray:
    """How far apart two calibrations put the same ray, in pixels, over a grid on the image.

    A pixel is turned into a ray with camera a and back into a pixel with camera b. Single numbers
    such as k2 and k3 can differ a lot while the two cameras agree on every ray; this compares what
    matters. With align, the rays of a are first turned by the one rotation that fits them best to
    those of b: a turn of the whole camera changes no angle between rays and is not an error of the
    lens model (it is taken up by the poses)."""
    w, h = size
    u, v = np.meshgrid(np.arange(0, w + 1, step), np.arange(0, h + 1, step))
    uv = np.stack([u.ravel(), v.ravel()], 1).astype(float)
    ra = np.c_[pixel_to_ray(uv, cam_a), np.ones(len(uv))]
    if align:
        rb = np.c_[pixel_to_ray(uv, cam_b), np.ones(len(uv))]
        a = ra / np.linalg.norm(ra, axis=1, keepdims=True)
        b = rb / np.linalg.norm(rb, axis=1, keepdims=True)
        good = np.isfinite(a).all(1) & np.isfinite(b).all(1)   # a wild model can send corner pixels nowhere
        if good.sum() < 3:
            return np.full(u.shape, np.nan)
        U, _, Vt = np.linalg.svd(a[good].T @ b[good])         # Kabsch: R a ~ b
        D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
        ra = a @ (Vt.T @ D @ U.T).T
    back = project(ra, cam_b, np.zeros(6))
    return np.linalg.norm(back - uv, axis=1).reshape(u.shape)
