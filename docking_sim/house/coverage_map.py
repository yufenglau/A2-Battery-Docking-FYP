#!/usr/bin/env python3
"""
coverage_map.py - from which spots can the robot camera see the markers, and how good is the pose?

Grid of robot positions in front of / inside the house (robot facing the house, yaw 0 and +-10 deg).
At each spot: render the camera, run the same ArUco pose code, record how many markers were seen
and the error vs the truth. Camera calibration and marker placement get small random errors (like
dock_house_sim.py), and the image gets noise + JPEG, so the error is realistic-ish, not perfect.

Output: results/coverage_map.png + results/coverage_map.json
Run (from ~/unitree_a2/docking_sim):  MUJOCO_GL=egl .venv-rl/bin/python house/coverage_map.py
Try other layouts by editing HOUSE / CAMERA in house_scene.py (e.g. hfov_deg 120, pd_x -1.6).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mujoco                     # noqa: E402

import house_scene as hs          # noqa: E402
from aruco_pose import PoseFromMarkers, degrade   # noqa: E402

XS = np.round(np.arange(-2.2, 0.05, 0.1), 2)
YS = np.round(np.arange(-0.4, 0.401, 0.1), 2)
YAWS = (-10.0, 0.0, 10.0)
# 2 Dec 2026: WIDE=1 renders headings -40..+40 deg (the real camera sees ~100 deg, so the markers stay in
# view well past +-10 deg) and writes coverage_map_wide.json/.png; the original file is left as it was.
WIDE = os.environ.get("WIDE") == "1"
if WIDE:
    YAWS = tuple(float(v) for v in range(-40, 41, 10))
OUT_NAME = "coverage_map_wide" if WIDE else "coverage_map"
REPEATS = 3                       # random calibration / build errors per spot


def main():
    m, d = hs.build()
    ren = mujoco.Renderer(m, hs.CAMERA["height"], hs.CAMERA["width"])
    opt = hs.robot_cam_option()
    rng = np.random.default_rng(7)
    rows = []
    for x in XS:
        for y in YS:
            if hs.body_hits_house(x, y, 0.0) or (x > hs.HOUSE["entrance_x"] - 0.40 and abs(y) > 0.2):
                continue
            for yaw in YAWS:
                hs.set_pose(m, d, x, y, np.radians(yaw))
                ren.update_scene(d, camera="front_cam", scene_option=opt)
                clean = ren.render()
                for k in range(REPEATS):
                    K = hs.intrinsics().copy()
                    K[0, 0] = K[1, 1] = K[0, 0] * (1 + rng.normal(0, 0.01))
                    nominal = hs.marker_corners_world()
                    corners = {i: c + rng.normal(0, 0.0025, 3) for i, c in nominal.items()}
                    est = PoseFromMarkers(K, corners, np.array(hs.CAMERA["pos"]) + rng.normal(0, 0.0025, 3),
                                          hs.CAMERA["pitch_deg"] + rng.normal(0, 0.5))
                    e = est.estimate(degrade(clean, rng))
                    if e is None:
                        rows.append({"x": x, "y": y, "yaw": yaw, "n": 0})
                    else:
                        rows.append({"x": x, "y": y, "yaw": yaw, "n": e["n"], "ids": e["ids"],
                                     "ex_cm": 100 * (e["x"] - x), "ey_cm": 100 * (e["y"] - y),
                                     "eyaw_deg": float(np.degrees(e["yaw"]) - yaw)})
        print(f"x = {x:+.2f} done", flush=True)
    ren.close()
    out = os.path.join(HERE, "results")
    with open(os.path.join(out, OUT_NAME + ".json"), "w") as f:
        json.dump({"camera": hs.CAMERA, "house": hs.HOUSE, "rows": rows}, f)
    plot(rows, os.path.join(out, OUT_NAME + ".png"))


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    h = hs.HOUSE
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    # per spot: worst case over yaws/repeats -> min markers seen, sideways error (95th pct)
    spots = {}
    for r in rows:
        spots.setdefault((r["x"], r["y"]), []).append(r)
    for ax, what in zip(axs, ("markers", "err")):
        for (x, y), rs in spots.items():
            if what == "markers":
                n = min(r["n"] for r in rs)
                ids = set()
                for r in rs:
                    ids |= set(r.get("ids", []))
                col = {0: "#d62728", 1: "#ff9f1c", 2: "#9ecae1", 3: "#3182bd", 4: "#08519c"}[min(n, 4)]
                ax.add_patch(Rectangle((x - 0.05, y - 0.05), 0.1, 0.1, color=col))
                if n and (20 in ids or 21 in ids):
                    ax.plot(x, y, ".", color="white", ms=3)
            else:
                errs = [abs(r["ey_cm"]) for r in rs if r["n"] > 0]
                if len(errs) < len(rs):
                    col = "#d62728"
                else:
                    p95 = np.percentile(errs, 95)
                    col = "#08519c" if p95 < 1 else "#3182bd" if p95 < 2 else "#9ecae1" if p95 < 4 else "#ff9f1c"
                ax.add_patch(Rectangle((x - 0.05, y - 0.05), 0.1, 0.1, color=col))
        # house outline, pad, PD
        ex, bx, hw = h["entrance_x"], h["back_x"], h["inner_half_w"]
        ax.plot([ex, bx, bx, ex], [hw, hw, -hw, -hw], color="#6b4f2a", lw=3)
        ax.plot([ex, ex], [hw, hw + h["panel_w"]], color="#6b4f2a", lw=3)
        ax.plot([ex, ex], [-hw, -hw - h["panel_w"]], color="#6b4f2a", lw=3)
        ax.add_patch(Rectangle((-0.2285, -0.165), 0.457, 0.33, fill=False, ec="k", lw=1.5))
        ax.plot(h["pd_x"], 0, "x", color="k", ms=10, mew=2)
        ax.annotate("PD", (h["pd_x"], 0.07), ha="center", fontsize=9)
        ax.set_xlim(XS[0] - 0.1, bx + 0.1)
        ax.set_ylim(-0.8, 0.8)
        ax.set_aspect("equal")
        ax.set_xlabel("x (m, + = into the house)")
        ax.set_ylabel("y (m, + = robot's left)")
    axs[0].set_title("Fewest markers seen (robot facing house, yaw -10..+10 deg)\n"
                     "red 0 · orange 1 · light blue 2 · blue 3 · dark 4; white dot = an entrance marker seen",
                     fontsize=9)
    axs[1].set_title("Sideways (y) error of the camera pose, 95th percentile\n"
                     "dark < 1 cm · blue < 2 · light blue < 4 · orange >= 4 · red = sometimes nothing seen",
                     fontsize=9)
    c = hs.CAMERA
    fig.suptitle(f"Camera coverage, sim (ASSUMED camera: hfov {c['hfov_deg']} deg, tilt {c['pitch_deg']} deg; "
                 f"robot centre position shown)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    print("saved", path)


if __name__ == "__main__":
    main()
