"""All experiments with a known true rig. Writes results/experiments.json.

1. calibration: each camera from 20 pictures, then R and T from 12 pictures that both cameras see
2. the stage: a board moved from 400 to 1500 mm; depth error split into random and systematic,
   for the true rig, the calibrated rig and a rig with a 0.02 degree rotation error; then a fit of
   Z = a / (d - d0) on the stage
3. drift: camera 2 turns after calibration; what the row check sees, what the depth does, and how
   well a refit from matches or from one board picture undoes it
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from stereorig import camera, detect, drift, refine, stereo, synth, zhang

CAM1 = synth.TRUE_CAM
CAM2 = np.array([805.0, 803.5, 318.7, 241.9, -0.23, 0.06, -0.0004, 0.0009, 0.0])
# camera 2 sits about 100 mm to the right of camera 1, turned in by 1.2 degrees
TRUE = stereo.Rig(CAM1, CAM2, camera.rodrigues(np.radians([0.4, -1.2, 0.3])), np.array([-100.0, 0.8, 1.5]))
BOARD = synth.Board()                                   # 9 x 6 corners, 25 mm squares, for calibration
SMALL = synth.Board(cols=9, rows=6, square=15.0)        # the stage target
STOPS = list(range(400, 1501, 100))
TRIALS = 20


def same_order(o1, o2):
    """OpenCV may number the corners from either end. Side by side cameras see the board the same
    way round, so the first-to-last direction must agree; otherwise reverse the second list."""
    return o2 if np.dot(o1[-1] - o1[0], o2[-1] - o2[0]) > 0 else o2[::-1]


def single(cam, n, rng):
    obs = []
    for p in synth.sample_poses("C_tilted", n, BOARD, rng, cam):
        c = detect.corners(synth.render(cam, p, BOARD, rng), BOARD)
        if c is not None:
            obs.append(c)
    cam0, p0, _ = zhang.initial(BOARD.points(), obs, synth.SIZE)
    return refine.calibrate(BOARD.points(), obs, cam0, p0).cam


def pair_poses(n, rng, board=BOARD, kind="C_tilted"):
    out = []
    while len(out) < n:
        p = synth.sample_poses(kind, 1, board, rng, CAM1)[0]
        if synth.fully_visible(board, stereo.pose2(TRUE.R, TRUE.T, p), CAM2):
            out.append(p)
    return out


def see_pair(pose1, rng, board=BOARD):
    i1 = synth.render(CAM1, pose1, board, rng)
    i2 = synth.render(CAM2, stereo.pose2(TRUE.R, TRUE.T, pose1), board, rng)
    c1, c2 = detect.corners(i1, board), detect.corners(i2, board)
    if c1 is None or c2 is None:
        return None
    return c1, same_order(c1, c2)


def start_pose(cam, obs, board=BOARD):
    H = zhang.homography(board.points()[:, :2], obs)
    p, _ = refine.solve_pose(board.points(), obs, cam, zhang.pose(camera.matrix(cam), H))
    return p


def stage(rigs: dict, rng):
    """The small board at each stop, centred between the cameras and facing them."""
    rows = []
    for z in STOPS:
        centre = np.array([-TRUE.R.T @ TRUE.T])[0] / 2 + np.array([0, 0, z])      # half way between the cameras
        pose = np.r_[0, 0, 0, centre - SMALL.centre()]
        seen = see_pair(pose, rng, SMALL)
        if seen is None:
            rows.append({"z": z, "found": False}); continue
        o1, o2 = seen
        true_pts = SMALL.points() + pose[3:]                  # R = identity
        # match detected corners to true corners (the first list can be reversed too)
        if np.linalg.norm(o1[0] - camera.project(true_pts, CAM1, np.zeros(6))[0]) > 5:
            true_pts = true_pts[::-1]
        row = {"z": z, "found": True}
        for name, rig in rigs.items():
            X = stereo.triangulate(rig, o1, o2)
            err = X[:, 2] - true_pts[:, 2]
            _, d, _, _ = stereo.measure(rig, o1, o2)
            mad = 1.4826 * np.median(np.abs(err - np.median(err)))          # robust spread: one bad corner does not dominate
            row[name] = {"mean": float(np.median(err)), "std": float(mad), "std_plain": float(err.std()),
                         "disparity": float(np.median(d)), "outliers": int(np.sum(np.abs(err - np.median(err)) > 5 * mad))}
        rows.append(row)
    return rows


def fit_stage(rows, name, fit_range=(400, 900)):
    """Z = a / (d - d0) by least squares on the stops inside fit_range; errors at every stop."""
    z = np.array([r["z"] for r in rows if r["found"]], float)
    d = np.array([r[name]["disparity"] for r in rows if r["found"]])
    use = (z >= fit_range[0]) & (z <= fit_range[1])
    # 1/Z = d/a - d0/a is linear in d
    A = np.c_[d[use], -np.ones(use.sum())]
    (p, q), *_ = np.linalg.lstsq(A, 1 / z[use], rcond=None)
    a, d0 = 1 / p, q / p
    return {"a": float(a), "d0": float(d0), "z": z.tolist(), "error": (a / (d - d0) - z).tolist()}


def trial(seed):
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    cam1, cam2 = single(CAM1, 20, rng), single(CAM2, 20, rng)
    obs1, obs2 = [], []
    for p in pair_poses(12, rng):
        seen = see_pair(p, rng)
        if seen:
            obs1.append(seen[0]); obs2.append(seen[1])
    poses1 = [start_pose(cam1, o) for o in obs1]
    rig, rms = stereo.calibrate_pair(BOARD.points(), obs1, obs2, cam1, cam2, poses1)
    rot_err = drift.rotation_error_deg(rig.R, TRUE.R)
    out = {"seed": seed, "rms": rms, "pairs": len(obs1),
           "baseline_err_mm": rig.baseline - TRUE.baseline, "rotation_err_deg": rot_err,
           "rotation_err_xyz_deg": np.degrees(camera.rotation_vector(rig.R @ TRUE.R.T)).tolist(),
           "T_dir_err_deg": float(np.degrees(np.arccos(np.clip(rig.T @ TRUE.T / rig.baseline / TRUE.baseline, -1, 1)))),
           "cam1": cam1.tolist(), "cam2": cam2.tolist(), "R": rig.R.tolist(), "T": rig.T.tolist()}
    rigs = {"true": TRUE, "calibrated": rig, "rot_0.02": stereo.Rig(CAM1, CAM2, camera.rodrigues(np.radians([0, 0.02, 0])) @ TRUE.R, TRUE.T)}
    out["stage"] = stage(rigs, rng)
    out["stage_fit"] = {name: fit_stage(out["stage"], name) for name in ("calibrated", "rot_0.02")}
    out["seconds"] = time.perf_counter() - t0
    print(f"trial {seed}: baseline {out['baseline_err_mm']:+.3f} mm, rotation {rot_err:.4f} deg, {out['seconds']:.0f} s", flush=True)
    return out


# ---------------- drift, with matched points instead of pictures (no rendering needed)
AXES = {"x": 0, "y": 1, "z": 2}
AMOUNTS = [0.01, 0.02, 0.05, 0.1, 0.2]


def scene(kind, rng, n=300):
    """Points seen by both cameras: a flat wall at 1 m, or points spread from 0.5 to 2.5 m."""
    pts = []
    while len(pts) < n:
        z = 1000.0 if kind == "wall" else rng.uniform(500, 2500)
        u, v = rng.uniform(20, 620), rng.uniform(20, 460)
        ray = camera.pixel_to_ray(np.array([[u, v]]), CAM1)[0]
        X = np.r_[ray, 1] * z
        x2 = camera.project(X[None], CAM2, np.r_[camera.rotation_vector(TRUE.R), TRUE.T])[0]
        if 5 < x2[0] < 635 and 5 < x2[1] < 475:
            pts.append(X)
    return np.array(pts)


def observe(world: stereo.Rig, X, rng, noise=0.1):
    p2 = np.r_[camera.rotation_vector(world.R), world.T]
    uv1 = camera.project(X, world.cam1, np.zeros(6)) + rng.normal(0, noise, (len(X), 2))
    uv2 = camera.project(X, world.cam2, p2) + rng.normal(0, noise, (len(X), 2))
    return uv1, uv2


def depth_error_1m(belief: stereo.Rig, world: stereo.Rig, rng):
    """Mean depth error on a wall at 1 m, measured with the rig we believe in. Noise-free pixels, so
    the number is the error of the calibration alone."""
    X = scene("wall", np.random.default_rng(99))
    uv1, uv2 = observe(world, X, rng, noise=0.0)
    return float(np.mean(stereo.triangulate(belief, uv1, uv2)[:, 2] - X[:, 2]))


def drift_job(job):
    axis, amount, seed = job
    rng = np.random.default_rng([seed, AXES[axis], int(amount * 1000)])
    turn = np.zeros(3); turn[AXES[axis]] = amount
    world = TRUE.turned(turn)                       # what the cameras are now
    out = {"axis": axis, "amount": amount, "seed": seed}
    deep = scene("deep", rng)
    uv1, uv2 = observe(world, deep, rng)
    rows, _, _, _ = stereo.measure(TRUE, uv1, uv2)  # checked with the old calibration
    out["row_rms_px"] = float(np.sqrt(np.mean(rows ** 2)))
    out["depth_err_1m_mm"] = depth_error_1m(TRUE, world, rng)
    fixes = {}
    for kind in ("wall", "deep"):
        X = scene(kind, rng)
        a, b = observe(world, X, rng)
        fixes[f"matches_{kind}"] = drift.from_matches(TRUE, a, b)
    obs1, obs2, poses1 = [], [], []
    for _ in range(8):
        pose = synth.look_at_pose(BOARD, (rng.uniform(220, 420), rng.uniform(170, 310)), rng.uniform(500, 900),
                                  rng.uniform(20, 40), rng.uniform(0, 360), rng.uniform(-20, 20), CAM1)
        obs1.append(camera.project(BOARD.points(), CAM1, pose) + rng.normal(0, 0.05, (54, 2)))
        obs2.append(camera.project(BOARD.points(), CAM2, stereo.pose2(world.R, world.T, pose)) + rng.normal(0, 0.05, (54, 2)))
        poses1.append(start_pose(CAM1, obs1[-1]))
    for n in (1, 3, 8):
        fixes[f"board_{n}"] = drift.from_board(TRUE, BOARD.points(), obs1[:n], obs2[:n], poses1[:n])
    for name, rig in fixes.items():
        out[name] = {"rotation_err_deg": drift.rotation_error_deg(rig.R, world.R),
                     "depth_err_1m_mm": depth_error_1m(rig, world, rng)}
    return out


def main():
    workers = int(os.environ.get("WORKERS", min(10, os.cpu_count() or 1)))
    t0 = time.time()
    jobs = [(a, m, s) for a in AXES for m in AMOUNTS for s in range(10)]
    with ProcessPoolExecutor(workers) as ex:
        trials = list(ex.map(trial, range(TRIALS)))
        drifts = list(ex.map(drift_job, jobs))
    out = {"true": {"cam1": CAM1.tolist(), "cam2": CAM2.tolist(), "R": TRUE.R.tolist(), "T": TRUE.T.tolist(),
                    "baseline": TRUE.baseline}, "stops": STOPS, "trials": trials, "drift": drifts,
           "minutes": round((time.time() - t0) / 60, 1)}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/experiments.json").write_text(json.dumps(out, indent=1))
    b = [t["baseline_err_mm"] for t in trials]; r = [t["rotation_err_deg"] for t in trials]
    print(f"calibration: baseline error {np.mean(b):+.3f} +- {np.std(b):.3f} mm, rotation error median {np.median(r):.4f} deg")
    for z in (400, 800, 1200, 1500):
        for name in ("true", "calibrated", "rot_0.02"):
            m = [next(s for s in t["stage"] if s["z"] == z) for t in trials]
            m = [s[name] for s in m if s["found"]]
            print(f"  {z} mm {name:<11} mean {np.mean([x['mean'] for x in m]):+7.2f} mm   spread {np.mean([x['std'] for x in m]):.2f} mm")
    for axis in AXES:
        for amount in AMOUNTS:
            rows = [d for d in drifts if d["axis"] == axis and d["amount"] == amount]
            f = lambda k: np.median([abs(d[k]) for d in rows])
            g = lambda n, k: np.median([abs(d[n][k]) for d in rows])
            print(f"  drift {axis} {amount:.2f} deg: rows {f('row_rms_px'):.3f} px, depth at 1 m {f('depth_err_1m_mm'):6.2f} mm | "
                  f"after fix: wall {g('matches_wall', 'depth_err_1m_mm'):.2f}, deep {g('matches_deep', 'depth_err_1m_mm'):.2f}, "
                  f"board 1/3/8 {g('board_1', 'depth_err_1m_mm'):.2f}/{g('board_3', 'depth_err_1m_mm'):.2f}/{g('board_8', 'depth_err_1m_mm'):.2f} mm")
    print("minutes", out["minutes"])


if __name__ == "__main__":
    main()
