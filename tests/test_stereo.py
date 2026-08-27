"""Each step on noise-free data, where the answer must be exact."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from importlib.machinery import SourceFileLoader

from stereorig import camera, drift, stereo, synth

E = SourceFileLoader("experiments", str(Path(__file__).resolve().parents[1] / "scripts/01_experiments.py")).load_module()
TRUE, BOARD = E.TRUE, E.BOARD


def pixels(rig, X):
    return (camera.project(X, rig.cam1, np.zeros(6)),
            camera.project(X, rig.cam2, np.r_[camera.rotation_vector(rig.R), rig.T]))


def test_triangulation_is_exact_without_noise():
    X = E.scene("deep", np.random.default_rng(0), 50)
    assert np.allclose(stereo.triangulate(TRUE, *pixels(TRUE, X)), X, atol=1e-6)


def test_rectified_rows_agree_and_depth_follows_f_b_over_d():
    X = E.scene("deep", np.random.default_rng(1), 50)
    rows, d, z, rect = stereo.measure(TRUE, *pixels(TRUE, X))
    assert np.abs(rows).max() < 1e-6
    Xr = X @ rect.R1.T                                   # depth along the rectified axis
    assert np.allclose(z, Xr[:, 2], rtol=1e-9)


def test_a_turn_keeps_the_centre_of_camera_2():
    turned = TRUE.turned([0.1, -0.2, 0.05])
    assert np.allclose(-turned.R.T @ turned.T, -TRUE.R.T @ TRUE.T, atol=1e-9)


def test_pair_calibration_recovers_the_rig_without_noise():
    rng = np.random.default_rng(2)
    poses = E.pair_poses(4, rng)
    obs1 = [camera.project(BOARD.points(), TRUE.cam1, p) for p in poses]
    obs2 = [camera.project(BOARD.points(), TRUE.cam2, stereo.pose2(TRUE.R, TRUE.T, p)) for p in poses]
    rig, rms = stereo.calibrate_pair(BOARD.points(), obs1, obs2, TRUE.cam1, TRUE.cam2, [E.start_pose(TRUE.cam1, o) for o in obs1])
    assert rms < 1e-6 and drift.rotation_error_deg(rig.R, TRUE.R) < 1e-6 and np.allclose(rig.T, TRUE.T, atol=1e-5)


def test_both_drift_fixes_find_the_turn_without_noise():
    world = TRUE.turned([0.03, 0.05, -0.02])
    X = E.scene("deep", np.random.default_rng(3), 100)
    fixed = drift.from_matches(TRUE, *pixels(world, X))
    assert drift.rotation_error_deg(fixed.R, world.R) < 1e-5
    pose = synth.look_at_pose(BOARD, (320, 240), 700, 30, 40, 0, TRUE.cam1)
    o1 = camera.project(BOARD.points(), TRUE.cam1, pose)
    o2 = camera.project(BOARD.points(), TRUE.cam2, stereo.pose2(world.R, world.T, pose))
    fixed = drift.from_board(TRUE, BOARD.points(), [o1], [o2], [E.start_pose(TRUE.cam1, o1)])
    assert drift.rotation_error_deg(fixed.R, world.R) < 1e-6


def test_stage_fit_absorbs_a_constant_disparity_offset():
    z = np.arange(400, 1501, 100.0)
    f, B, offset = 800.0, 100.0, 0.3
    rows = [{"z": zi, "found": True, "rig": {"disparity": f * B / zi + offset}} for zi in z]
    fit = E.fit_stage(rows, "rig")
    assert np.allclose(fit["error"], 0, atol=1e-6) and abs(fit["d0"] - offset) < 1e-6


def test_same_order_turns_a_reversed_list_round():
    a = np.arange(20.0).reshape(10, 2)
    assert np.array_equal(E.same_order(a, a[::-1] + 1), a + 1)
