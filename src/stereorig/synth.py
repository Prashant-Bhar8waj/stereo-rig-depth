"""Synthetic pictures of a checkerboard through a known camera, so every estimate has a true value.

The image is rendered by sending a ray through every sub-pixel (undoing K and the distortion),
meeting the board plane, and looking up black or white there. 3 x 3 sub-pixels are averaged, then a
little blur and sensor noise are added.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .camera import pixel_to_ray, project, rodrigues, rotation_vector

SIZE = (640, 480)
# The running example of the notes: f = 800, centre near (320, 240), a normal lens.
TRUE_CAM = np.array([800.0, 800.0, 331.4, 236.2, -0.25, 0.08, 0.0008, -0.0006, 0.0])


@dataclass
class Board:
    cols: int = 9            # inner corners across
    rows: int = 6            # inner corners down
    square: float = 25.0     # mm

    def points(self) -> np.ndarray:
        """Inner corners in board coordinates (mm), row by row, as OpenCV orders them."""
        x, y = np.meshgrid(np.arange(self.cols), np.arange(self.rows))
        return np.c_[x.ravel(), y.ravel(), np.zeros(x.size)] * self.square

    def centre(self) -> np.ndarray:
        return np.array([(self.cols - 1) / 2, (self.rows - 1) / 2, 0]) * self.square

    def outline(self) -> np.ndarray:
        """Outer edge of the printed board, one square of white margin around the pattern."""
        s = self.square
        x0, y0, x1, y1 = -2 * s, -2 * s, (self.cols + 1) * s, (self.rows + 1) * s
        return np.array([[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]])


_RAYS: dict = {}


def _rays(cam, size, sub) -> np.ndarray:
    """The ray of every sub-pixel. Undoing the distortion is the slow part of rendering and is the
    same for every picture of one camera, so it is done once per camera and kept."""
    key = (tuple(np.round(cam, 12)), tuple(size), sub)
    if key not in _RAYS:
        w, h = size
        g = (np.arange(w * sub) + 0.5) / sub - 0.5, (np.arange(h * sub) + 0.5) / sub - 0.5
        u, v = np.meshgrid(*g)
        ray = pixel_to_ray(np.c_[u.ravel(), v.ravel()], cam)
        if len(_RAYS) >= 4:                                   # two cameras, plus room for a drifted one
            _RAYS.pop(next(iter(_RAYS)))
        _RAYS[key] = np.c_[ray, np.ones(len(ray))]
    return _RAYS[key]


def render(cam, pose, board: Board, rng, size=SIZE, blur: float = 0.7, noise: float = 2.0, sub: int = 3) -> np.ndarray:
    import cv2
    w, h = size
    d = _rays(cam, size, sub)
    R, t = rodrigues(pose[:3]), pose[3:6]
    n = R[:, 2]
    s = (n @ t) / (d @ n)
    Xb = (d * s[:, None] - t) @ R                          # back into board coordinates
    sq = board.square
    i, j = np.floor(Xb[:, 0] / sq), np.floor(Xb[:, 1] / sq)
    inside_pattern = (i >= -1) & (i < board.cols) & (j >= -1) & (j < board.rows)
    inside_board = (Xb[:, 0] >= -2 * sq) & (Xb[:, 0] < (board.cols + 1) * sq) & (Xb[:, 1] >= -2 * sq) & (Xb[:, 1] < (board.rows + 1) * sq)
    value = np.full(len(d), 0.42)                          # grey background
    value[inside_board] = 0.92                             # white paper
    black = inside_pattern & (((i + j) % 2) == 0)
    value[black] = 0.08
    value[s <= 0] = 0.42
    img = value.reshape(h * sub, w * sub).reshape(h, sub, w, sub).mean((1, 3))
    if blur > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    img = img * 255 + rng.normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def look_at_pose(board: Board, target_px, distance, tilt_deg, tilt_dir_deg, spin_deg, cam=TRUE_CAM) -> np.ndarray:
    """A pose that puts the board centre on pixel target_px at the given depth, tilted by tilt_deg
    about an in-plane axis at angle tilt_dir_deg, and turned by spin_deg in its own plane."""
    ray = pixel_to_ray(np.array([target_px], float), cam)[0]
    centre_cam = np.r_[ray, 1.0] * distance
    a = np.radians(tilt_dir_deg)
    tilt = rodrigues(np.array([np.cos(a), np.sin(a), 0]) * np.radians(tilt_deg))
    R = tilt @ rodrigues(np.array([0, 0, np.radians(spin_deg)]))
    t = centre_cam - R @ board.centre()
    return np.r_[rotation_vector(R), t]


def fully_visible(board: Board, pose, cam=TRUE_CAM, size=SIZE, margin: float = 8) -> bool:
    uv = project(board.outline(), cam, pose)
    return bool(np.all(uv > margin) and np.all(uv[:, 0] < size[0] - margin) and np.all(uv[:, 1] < size[1] - margin))


SETS = {
    # The three sets of note 9, "what tilt buys".
    "A_straight": dict(tilt=(0, 3), distance=(450, 450)),       # straight on, one distance, spread over the image
    "B_distance": dict(tilt=(0, 3), distance=(330, 650)),       # straight on, distance varies
    "C_tilted": dict(tilt=(20, 45), distance=(330, 650)),       # tilted 20 to 45 degrees in all directions
}


def sample_poses(kind: str, n: int, board: Board, rng, cam=TRUE_CAM, size=SIZE) -> list[np.ndarray]:
    spec, poses = SETS[kind], []
    while len(poses) < n:
        target = (rng.uniform(0.15, 0.85) * size[0], rng.uniform(0.15, 0.85) * size[1])
        p = look_at_pose(board, target, rng.uniform(*spec["distance"]), rng.uniform(*spec["tilt"]),
                         rng.uniform(0, 360), rng.uniform(-20, 20), cam)
        if fully_visible(board, p, cam, size):
            poses.append(p)
    return poses
