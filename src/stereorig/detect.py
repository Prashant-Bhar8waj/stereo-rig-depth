"""Corner finding with OpenCV, then the comparison with OpenCV's own calibration.

Finding the corners is not the subject of this project, so OpenCV does it. The calibration after it
is written by hand in zhang.py and refine.py.
"""
from __future__ import annotations

import numpy as np


def corners(image, board) -> np.ndarray | None:
    """Sub-pixel inner corners (N, 2), or None if the board is not found."""
    import cv2
    ok, c = cv2.findChessboardCorners(image, (board.cols, board.rows),
                                      cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        return None
    # the search window must stay inside one square, or a corner can jump to its neighbour
    grid = c.reshape(board.rows, board.cols, 2)
    spacing = np.median(np.linalg.norm(np.diff(grid, axis=1), axis=2))
    half = int(np.clip(spacing * 0.4, 2, 7))
    c = cv2.cornerSubPix(image, c, (half, half), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4))
    return c.reshape(-1, 2).astype(float)


def opencv_calibrate(board_points, observed, size) -> tuple[np.ndarray, float]:
    """OpenCV's calibrateCamera with the same model (fx, fy, cx, cy, k1, k2, p1, p2, k3)."""
    import cv2
    obj = [board_points.astype(np.float32)] * len(observed)
    img = [o.astype(np.float32).reshape(-1, 1, 2) for o in observed]
    rms, K, dist, *_ = cv2.calibrateCamera(obj, img, size, None, None)
    d = dist.ravel()
    return np.array([K[0, 0], K[1, 1], K[0, 2], K[1, 2], d[0], d[1], d[2], d[3], d[4]]), float(rms)
