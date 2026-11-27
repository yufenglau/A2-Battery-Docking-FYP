#!/usr/bin/env python3
"""
Docking tolerance study (T9/T13/T24 prep, no real pad yet).

Question: if the robot lies down with its body centre offset by (dx, dy) and
turned by yaw from the pad centre, do its electrodes still touch the plates?

Method (MuJoCo, Unitree's A2 model, REAL lying joint angles from 12 Nov):
  for every (dx, dy, yaw) on a grid: place the lying robot above the pad,
  let it settle 2.5 s under gravity, then check
    1. both belly electrodes are over the correct plate (with a 10 mm margin
       for the contact size) and within 3 mm of the plate surface
    2. the body is level (|roll|, |pitch| <= 3 deg), i.e. no leg propped on the pad
Then Monte Carlo: add the REAL lie-down drift measured on 2 Nov (tape) and
4 Nov (FAST-LIO) to see the chance of contact for different aim points.

v2 (26 Nov 2026): REAL plate layout from the pad photos. The robot lies HEAD
TOWARDS THE CABLE END (user, 25 Nov), so the two plates (119.4 x 259.4 mm,
centres 147 mm apart) sit FRONT and BACK under the belly, each plate running
ACROSS the robot. Origin = centre of the two plates. The plate pair is about
PAD_SHIFT towards the far end of the pad (estimated from the photos; tape-check).
STILL ASSUMED: robot belly contacts on the centreline, 147 mm apart fore/aft.
  * Pad fixed to the floor (doesn't slide).

Run:  ~/unitree_a2/battery/.venv-ml/bin/python dock_tolerance_study.py
"""
import csv
import json
import os
import time
from multiprocessing import Pool

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "v2_plates_front_back")

# ---- assumptions -----------------------------------------------------------
ELEC_Y = 0.0                # v2: contacts on the belly centreline (assumed)
ELEC_X = 0.147 / 2          # v2: front/back contacts, 147 mm apart (assumed = plate pitch)
PAD_SHIFT = float(os.environ.get("PAD_SHIFT", "0.055"))  # pad centre is this far FORWARD (cable/head side) of the plate-pair centre (m)
ELEC_R = 0.010              # contact radius margin (m)
GAP_OK = 0.003              # electrode within 3 mm of plate top = touching
TILT_OK = 3.0               # deg
SETTLE_S = 2.5

DX = np.round(np.arange(-0.15, 0.1501, 0.01), 3)
DY = np.round(np.arange(-0.16, 0.1601, 0.01), 3)
YAW = [-15, -10, -5, -2.5, 0, 2.5, 5, 10, 15]


def run_one(args):
    dx, dy, yaw_deg = args
    from dock_sim_common import (build, place, settle, rpy_deg, contacts, belly_bottom_points,
                                 PAD_H, PLATE_W, PLATE_L, PLATE_PITCH)
    import mujoco
    global _M, _D
    if "_M" not in globals():
        _M, _D = build(with_pad=True, pad_x=PAD_SHIFT)
    m, d = _M, _D
    place(m, d, dx, dy, np.radians(yaw_deg), z=0.14)
    settle(m, d, SETTLE_S)
    roll, pitch, _ = rpy_deg(d)
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    zb = min(-m.geom_size[g][2] + m.geom_pos[g][2] for g in range(m.ngeom)
             if m.geom_bodyid[g] == bid and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX)
    pts = belly_bottom_points(m, d, [(+ELEC_X, ELEC_Y, zb), (-ELEC_X, ELEC_Y, zb)])
    ok_plate = []
    for p, side in zip(pts, (+1, -1)):
        cx = side * PLATE_PITCH / 2            # v2: front contact on the front plate, back on the back plate
        inside = (abs(p[0] - cx) <= PLATE_W / 2 - ELEC_R) and (abs(p[1]) <= PLATE_L / 2 - ELEC_R)
        gap = p[2] - PAD_H
        ok_plate.append(bool(inside and gap <= GAP_OK))
    on_pad = contacts(m, d, "pad")
    legs_on_pad = sorted(b for b in on_pad if b != "base_link")
    level = abs(roll) <= TILT_OK and abs(pitch) <= TILT_OK
    return {"dx": dx, "dy": dy, "yaw": yaw_deg, "roll": float(roll), "pitch": float(pitch),
            "z": float(d.qpos[2]), "belly_on_pad": "base_link" in on_pad, "legs_on_pad": legs_on_pad,
            "elec_ok": ok_plate, "level": bool(level),
            "success": bool(all(ok_plate) and level)}


# ---- real drift data ---------------------------------------------------------
REPO_DRIFT = os.path.join(HERE, "..", "data", "drift")       # shared GitHub folder layout


def first_existing(*paths):
    for p in paths:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(paths[0])

def drift_samples():
    """(forward_m, left_m, twist_deg) of the body after lying down, relative to
    where it stood. + back in the logs = robot moved backwards (-x)."""
    tape = []
    with open(first_existing(os.path.expanduser("~/a2_session_2026-11-02/drift_test_2026-11-02.csv"),
                             os.path.join(REPO_DRIFT, "drift_tape_2026-11-02.csv"))) as f:
        for r in csv.DictReader(f):
            back = (float(r["front_back_cm"]) + float(r["rear_back_cm"])) / 2
            left = (float(r["front_left_cm"]) + float(r["rear_left_cm"])) / 2
            twist = np.degrees(np.arctan2(float(r["front_left_cm"]) - float(r["rear_left_cm"]), 60.0))  # domes ~0.6 m apart
            tape.append((-back / 100, left / 100, twist))
    lio = []
    with open(first_existing(os.path.expanduser("~/a2_session_2026-11-04/results/drift_results_2026-11-04.csv"),
                             os.path.join(REPO_DRIFT, "drift_results_2026-11-04.csv"))) as f:
        for r in csv.DictReader(f):
            if r["group"] in ("B", "stood_60s"):          # the recommended method: stand >= 10 s, then lie
                lio.append((-float(r["back_cm"]) / 100, float(r["left_cm"]) / 100, float(r["twist_deg"])))
    return {"2 Nov tape (4 trials)": np.array(tape), "4 Nov FAST-LIO, stand-then-lie (11 trials)": np.array(lio)}


def main():
    os.makedirs(OUT, exist_ok=True)
    grid = [(dx, dy, yaw) for yaw in YAW for dx in DX for dy in DY]
    t = time.time()
    with Pool(max(1, os.cpu_count() - 4)) as p:
        res = p.map(run_one, grid, chunksize=20)
    print(f"{len(res)} settles in {time.time() - t:.0f} s")
    with open(os.path.join(OUT, "tolerance_grid.json"), "w") as f:
        json.dump(res, f)

    S = {(r["dx"], r["dy"], r["yaw"]): r for r in res}

    def success(dx, dy, yaw):
        # nearest grid point (grid is fine: 1 cm, 2.5-5 deg)
        gx = DX[np.abs(DX - dx).argmin()]; gy = DY[np.abs(DY - dy).argmin()]
        gyaw = YAW[int(np.abs(np.array(YAW) - yaw).argmin())]
        if abs(gx - dx) > 0.006 or abs(gy - dy) > 0.006 or abs(gyaw - yaw) > 5:
            return False                       # outside the studied range = fail
        return S[(gx, gy, gyaw)]["success"]

    # --- tolerance at yaw 0: largest centred box that is all success
    def half_range(axis, yaw=0):
        vals = DX if axis == "x" else DY
        ok = [v for v in vals if (S[(v, 0.0, yaw)] if axis == "x" else S[(0.0, v, yaw)])["success"]]
        neg = [v for v in ok if v <= 0]; pos = [v for v in ok if v >= 0]
        # contiguous from 0
        lo = 0.0
        for v in sorted(neg, reverse=True):
            if np.isclose(v, lo) or np.isclose(v, lo - 0.01): lo = v
            else: break
        hi = 0.0
        for v in sorted(pos):
            if np.isclose(v, hi) or np.isclose(v, hi + 0.01): hi = v
            else: break
        return lo, hi

    tol = {}
    for yaw in YAW:
        tol[yaw] = {"x": half_range("x", yaw) if (0.0, 0.0, yaw) in S and S[(0.0, 0.0, yaw)]["success"] else None,
                    "y": half_range("y", yaw) if (0.0, 0.0, yaw) in S and S[(0.0, 0.0, yaw)]["success"] else None,
                    "share_ok": float(np.mean([S[(x, y, yaw)]["success"] for x in DX for y in DY]))}

    # why do failures fail? (yaw 0)
    why = {"electrode off plate": 0, "tilted (leg on pad)": 0}
    for x in DX:
        for y in DY:
            r = S[(x, y, 0)]
            if not r["success"]:
                if not r["level"]: why["tilted (leg on pad)"] += 1
                else: why["electrode off plate"] += 1

    # --- Monte Carlo with real drift
    rng = np.random.default_rng(0)
    drifts = drift_samples()
    POS_SD = 0.02                  # assumed fine-positioning error before lying (2 cm, 1 deg)
    YAW_SD = 1.0
    mc = {}
    for name, D in drifts.items():
        mean = D.mean(0)
        for aim_name, aim in (("aim at pad centre", np.zeros(3)),
                              ("aim corrected for mean drift", -mean)):
            n = 4000; ok = 0
            for _ in range(n):
                k = rng.integers(len(D))
                fwd, left, tw = D[k]
                dx = aim[0] + fwd + rng.normal(0, POS_SD)
                dy = aim[1] + left + rng.normal(0, POS_SD)
                yw = aim[2] + tw + rng.normal(0, YAW_SD)
                ok += success(dx, dy, yw)
            mc[f"{name} | {aim_name}"] = ok / n
        mc[f"{name} | mean drift (fwd, left, twist)"] = [round(float(v), 4) for v in mean]
        mc[f"{name} | SD (fwd, left, twist)"] = [round(float(v), 4) for v in D.std(0, ddof=1)]

    summary = {"assumptions": {"electrode_y_m": ELEC_Y, "electrode_x_m": ELEC_X, "pad_shift_m": PAD_SHIFT, "layout": "plates front/back (v2, 26 Nov)", "contact_margin_m": ELEC_R,
                               "gap_ok_m": GAP_OK, "tilt_ok_deg": TILT_OK, "positioning_sd_m": POS_SD,
                               "positioning_yaw_sd_deg": YAW_SD},
               "tolerance_by_yaw": {str(k): v for k, v in tol.items()}, "fail_reasons_yaw0": why,
               "monte_carlo": mc}
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))
    plot(S, drifts)


def plot(S, drifts):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    for ax, yaw in zip(axes, (0, 5, 10)):
        img = np.array([[2 if S[(x, y, yaw)]["success"] else (1 if not S[(x, y, yaw)]["level"] else 0)
                         for x in DX] for y in DY])
        ax.imshow(img, origin="lower", cmap=matplotlib.colors.ListedColormap(["#e9c46a", "#e76f51", "#2a9d8f"]),
                  vmin=0, vmax=2, extent=[DX[0] * 100 - .5, DX[-1] * 100 + .5, DY[0] * 100 - .5, DY[-1] * 100 + .5],
                  aspect="auto")
        if yaw == 0:
            for (name, D), mk in zip(drifts.items(), ("o", "^")):
                ax.scatter(D[:, 0] * 100, D[:, 1] * 100, marker=mk, s=22, edgecolor="k", facecolor="white",
                           label=name, zorder=3)
            ax.legend(fontsize=6, loc="lower left")
        ax.set_title(f"Twist {yaw}°"); ax.set_xlabel("Forward offset dx (cm)")
        ax.axhline(0, color="k", lw=0.4); ax.axvline(0, color="k", lw=0.4)
    axes[0].set_ylabel("Left offset dy (cm)")
    fig.suptitle("Where the lying robot still makes contact (green), electrode off plate (yellow), "
                 "tilted by a leg on the pad (red)", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "tolerance_map.png"), dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
