"""Figures for the README from results/experiments.json, plus a rectified picture pair."""
import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from importlib.machinery import SourceFileLoader

from stereorig import camera, stereo, synth

sys.path.insert(0, str(Path(__file__).resolve().parent))
import notes_style  # noqa: E402  (the look of my study notes)

notes_style.use()


E = SourceFileLoader("experiments", str(ROOT / "scripts/01_experiments.py")).load_module()
OUT = ROOT / "docs/figures"
BLUE, ORANGE, GREEN, RED, GREY = "#2F80ED", "#E8590C", "#12936B", "#D62828", "#8a96a3"


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


def rectified_pair():
    """Both pictures of one board, re-drawn as two parallel cameras: matching corners share a row."""
    rng = np.random.default_rng(5)
    pose = synth.look_at_pose(E.BOARD, (300, 250), 650, 32, 60, 10, E.CAM1)
    images = [synth.render(E.CAM1, pose, E.BOARD, rng), synth.render(E.CAM2, stereo.pose2(E.TRUE.R, E.TRUE.T, pose), E.BOARD, rng)]
    rect = stereo.rectify(E.TRUE)
    w, h = synth.SIZE
    u, v = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
    ray = np.c_[(u.ravel() - rect.cx) / rect.f, (v.ravel() - rect.cy) / rect.f, np.ones(u.size)]
    out = []
    for img, cam, Rr in ((images[0], E.CAM1, rect.R1), (images[1], E.CAM2, rect.R2)):
        uv = camera.project(ray @ Rr, cam, np.zeros(6))           # rectified ray back into the real camera
        mx, my = uv[:, 0].reshape(h, w).astype(np.float32), uv[:, 1].reshape(h, w).astype(np.float32)
        out.append(cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderValue=40))
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2))
    for col in range(2):
        axes[0, col].imshow(images[col], cmap="gray"); axes[1, col].imshow(out[col], cmap="gray")
        for y in range(30, h, 45):
            axes[1, col].axhline(y, color=ORANGE, lw=0.7, alpha=0.8)
        for r in range(2):
            axes[r, col].set_xticks([]); axes[r, col].set_yticks([])
    axes[0, 0].set_title("camera 1", fontsize=10); axes[0, 1].set_title("camera 2, about 100 mm to the right", fontsize=10)
    axes[0, 0].set_ylabel("as taken", fontsize=10); axes[1, 0].set_ylabel("rectified", fontsize=10)
    fig.suptitle("After rectification each corner lies on the same row in both pictures; depth comes from its sideways shift",
                 fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "rectified.jpg", dpi=100, pil_kwargs={"quality": 88}); plt.close(fig)


def stage(d):
    stops = np.array(d["stops"], float)
    f, B = (d["true"]["cam1"][0] + d["true"]["cam1"][1]) / 2, d["true"]["baseline"]

    def per_stop(name, key):
        vals = []
        for z in stops:
            m = [s[name][key] for t in d["trials"] for s in t["stage"] if s["z"] == z and s["found"]]
            vals.append(m)
        return vals

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1))
    ax = axes[0]
    spread = per_stop("true", "std")
    med = np.array([np.median(v) for v in spread])
    k = stops ** 2 / (f * B)
    sigma_d = float(np.sum(med * k) / np.sum(k * k))                  # least squares for the one number
    ax.plot(stops, med, "o", color=BLUE, label="measured spread over the 54 corners (median of 20 runs)")
    zz = np.linspace(stops[0], stops[-1], 100)
    ax.plot(zz, zz ** 2 / (f * B) * sigma_d, "--", color=ORANGE,
            label=f"Z² / (f B) x {sigma_d:.3f} px")
    ax.set_xlabel("distance (mm)"); ax.set_ylabel("random depth error, 1 std (mm)")
    ax.set_title("Random part: grows with the square of the distance", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8.5); clean(ax)

    ax = axes[1]
    for name, label, color in (("true", "true rig", GREY), ("calibrated", "calibrated rig (20 calibrations)", BLUE),
                               ("rot_0.02", "rig believed 0.02 degrees off about y", RED)):
        m = per_stop(name, "mean")
        lo, mid, hi = (np.array([np.percentile(v, q) for v in m]) for q in (10, 50, 90))
        ax.plot(stops, mid, "-o", ms=3.5, color=color, label=label)
        ax.fill_between(stops, lo, hi, color=color, alpha=0.15, lw=0)
    theta = np.radians(0.02)
    ax.plot(zz, -zz ** 2 / (f * B) * f * theta, ":", color=RED, lw=1.5, label="Z² / (f B) x f θ, the prediction")
    fits = np.array([t["stage_fit"]["rot_0.02"]["error"] for t in d["trials"]])
    zfit = np.array(d["trials"][0]["stage_fit"]["rot_0.02"]["z"])
    ax.plot(zfit, np.median(fits, 0), "-s", ms=3.5, color=GREEN, label="same rig after the stage fit (fitted 400 to 900 mm)")
    ax.axhline(0, color="#999", lw=0.8)
    ax.set_xlabel("distance (mm)"); ax.set_ylabel("mean depth error (mm)")
    ax.set_title("Systematic part: a tiny rotation error grows the same way", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower left"); clean(ax)
    fig.tight_layout(); fig.savefig(OUT / "stage.png", dpi=120); plt.close(fig)
    return sigma_d


def drift_effect(d):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    colors = {"x": BLUE, "y": RED, "z": GREEN}
    names = {"x": "about x (tilt up or down)", "y": "about y (turn in or out)", "z": "about z (roll)"}
    for axis in "xyz":
        a = sorted({r["amount"] for r in d["drift"]})
        rows = [np.median([r["row_rms_px"] for r in d["drift"] if r["axis"] == axis and r["amount"] == m]) for m in a]
        dep = [np.median([abs(r["depth_err_1m_mm"]) for r in d["drift"] if r["axis"] == axis and r["amount"] == m]) for m in a]
        axes[0].plot(a, rows, "-o", ms=4, color=colors[axis], label=names[axis])
        axes[1].plot(a, dep, "-o", ms=4, color=colors[axis], label=names[axis])
    axes[0].axhline(np.median([r["row_rms_px"] for r in d["drift"] if r["amount"] == 0.01 and r["axis"] == "y"]), color="#bbb", lw=0.8)
    axes[0].set_ylabel("row difference after rectification (px, RMS)")
    axes[1].set_ylabel("depth error on a wall at 1 m (mm)")
    for ax in axes:
        ax.set_xlabel("turn of camera 2 after calibration (degrees)"); ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xticks([0.01, 0.02, 0.05, 0.1, 0.2], ["0.01", "0.02", "0.05", "0.1", "0.2"])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); clean(ax)
    axes[0].legend(frameon=False, fontsize=8.5)
    axes[0].set_title("What the row check sees", fontsize=10, loc="left")
    axes[1].set_title("What it does to depth", fontsize=10, loc="left")
    fig.tight_layout(); fig.savefig(OUT / "drift.png", dpi=120); plt.close(fig)


def fixes(d, amount=0.05):
    methods = [("none", "no fix"), ("matches_wall", "matches,\nflat wall"), ("matches_deep", "matches,\n0.5 to 2.5 m"),
               ("board_1", "1 board\npair"), ("board_3", "3 board\npairs"), ("board_8", "8 board\npairs")]
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    colors = {"x": BLUE, "y": RED, "z": GREEN}
    for i, axis in enumerate("xyz"):
        rows = [r for r in d["drift"] if r["axis"] == axis and r["amount"] == amount]
        vals = [np.median([abs(r["depth_err_1m_mm"]) if m == "none" else abs(r[m]["depth_err_1m_mm"]) for r in rows]) for m, _ in methods]
        ax.bar(np.arange(len(methods)) + (i - 1) * 0.26, vals, 0.25, color=colors[axis], label=f"turn about {axis}")
    ax.set_yscale("log"); ax.set_xticks(range(len(methods)), [m[1] for m in methods], fontsize=8.5)
    ax.set_ylabel("depth error at 1 m (mm), median of 10")
    ax.set_title(f"After a {amount} degree turn of camera 2: what is left after each fix", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8.5); clean(ax)
    fig.tight_layout(); fig.savefig(OUT / "fixes.png", dpi=120); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = json.loads((ROOT / "results/experiments.json").read_text())
    rectified_pair()
    sigma_d = stage(d)
    drift_effect(d)
    fixes(d)
    print(f"fitted disparity noise {sigma_d:.4f} px")


if __name__ == "__main__":
    main()
