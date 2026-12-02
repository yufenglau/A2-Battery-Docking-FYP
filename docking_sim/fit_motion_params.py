#!/usr/bin/env python3
"""
Step 3: measure how the real A2 moves, from logs we already have.
Writes sim_params.json, which the docking simulator (dock_env.py) reads.

What it measures (all from REAL data, no robot needed):
  1. Start-up lag  - how long the robot takes to reach walking speed (time constant tau, s)
  2. Stop lag      - how long it takes to slow down to standstill (tau, s)
  3. Speed wobble  - how much the speed jitters while walking (SD as a % of speed)
  4. Heading wobble- how much the heading wanders while walking straight (deg/s)
  5. Side slip     - sideways speed while walking "straight" (% of forward speed)
  6. Lie-down drift- how far the body moves when it lies down (2 Nov tape, 4 Nov FAST-LIO, 14 Nov bay)

Data: 14 Nov gym log (walking blocks at 0.14-0.55 m/s), drift CSVs from 2 and 4 Nov.
Limit: docking uses <= 0.1 m/s, slower than anything logged, so the lag and wobble are
       extrapolated from 0.13-0.55 m/s. Re-check on the robot with scripted slow moves.

Run:  ~/unitree_a2/docking_sim/.venv-rl/bin/python fit_motion_params.py
"""
import csv
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
LOG_14NOV = [os.path.expanduser("~/a2_session_2026-11-14/battery_20261114_130623.csv"),
             os.path.join(HERE, "..", "data", "battery", "pc2", "battery_20261114_130623.csv.gz")]   # shared GitHub folder layout
MOVE_V = 0.08        # m/s: above this the robot counts as moving
STILL_V = 0.03       # m/s: below this it counts as stopped
DT = 0.1             # logger runs at 10 Hz


def first_existing(paths):
    for p in paths:
        if os.path.exists(p):
            return p
    raise FileNotFoundError("none of: " + ", ".join(paths))


def walking_segments(d):
    """Continuous stretches where |speed| > MOVE_V for at least 4 s."""
    mov = d.speed_mps.abs() > MOVE_V
    seg_id = (mov != mov.shift()).cumsum()
    segs = []
    for _, g in d[mov].groupby(seg_id[mov]):
        if g.t_s.iloc[-1] - g.t_s.iloc[0] >= 4.0:
            segs.append((g.index[0], g.index[-1]))
    return segs


def time_constant(t, v, v_from, v_to):
    """First-order lag: time to cover 63 % of the way from v_from to v_to."""
    target = v_from + 0.632 * (v_to - v_from)
    for ti, vi in zip(t, v):
        if (v_to > v_from and vi >= target) or (v_to < v_from and vi <= target):
            return ti - t[0]
    return None


def motion_params(d):
    rise, fall, cv, yaw_wob, slip, speeds = [], [], [], [], [], []
    for a, b in walking_segments(d):
        seg = d.loc[a:b]
        n = len(seg)
        mid = seg.iloc[int(0.2 * n): int(0.8 * n)]          # steady middle part
        v_ss = float(mid.speed_mps.abs().median())
        speeds.append(v_ss)
        cv.append(float(mid.speed_mps.abs().std() / v_ss))
        yaw_wob.append(float(np.degrees(mid.gyro_z.std())))
        # sideways speed from position + heading (robot frame)
        yaw = np.radians(mid.yaw_deg.values)
        dx, dy = np.gradient(mid.pos_x.values, DT), np.gradient(mid.pos_y.values, DT)
        v_lat = -np.sin(yaw) * dx + np.cos(yaw) * dy
        slip.append(float(np.mean(np.abs(v_lat)) / v_ss))
        # start-up: from the last 'still' sample before the segment
        pre = d.loc[max(a - 40, 0):a]
        still = pre.index[pre.speed_mps.abs() < STILL_V]
        if len(still):
            s0 = still[-1]
            w = d.loc[s0:a + 40]
            tau = time_constant(w.t_s.values, w.speed_mps.abs().values, 0.0, v_ss)
            if tau is not None and tau < 3:
                rise.append(tau)
        # stop: from the segment end until speed falls below STILL_V
        w = d.loc[b - 3:b + 40]
        tau = time_constant(w.t_s.values, w.speed_mps.abs().values, v_ss, 0.0)
        if tau is not None and tau < 3:
            fall.append(tau)
    return dict(rise=rise, fall=fall, cv=cv, yaw_wob=yaw_wob, slip=slip, speeds=speeds)


def drift_samples():
    """(fwd, left, twist_deg) per lie-down trial; same files the tolerance study uses."""
    out = {}
    p = first_existing([os.path.expanduser("~/a2_session_2026-11-02/drift_test_2026-11-02.csv"),
                        os.path.join(HERE, "..", "data", "drift", "drift_tape_2026-11-02.csv")])
    import dock_tolerance_study as dts          # reuse its exact parsing
    s = dts.drift_samples()
    for k, v in s.items():
        out[k] = np.asarray(v, dtype=float)
    # 14 Nov trip 6a on the taped bay (overhead photo): ~1 cm fwd, ~0.5 cm sideways, ~2 deg twist
    out["14 Nov bay photo (1 trial, signs not recorded)"] = np.array([[0.01, 0.005, 2.0]])
    return out


def summary(x):
    x = np.asarray(x, dtype=float)
    return {"median": round(float(np.median(x)), 4), "mean": round(float(x.mean()), 4),
            "sd": round(float(x.std(ddof=1)) if len(x) > 1 else 0.0, 4), "n": int(len(x))}


def main():
    log = first_existing(LOG_14NOV)
    d = pd.read_csv(log, usecols=["t_s", "speed_mps", "gyro_z", "yaw_deg", "pos_x", "pos_y"])
    m = motion_params(d)
    drifts = drift_samples()

    params = {
        "source_log": os.path.basename(log),
        "logged_speed_range_mps": [round(min(m["speeds"]), 3), round(max(m["speeds"]), 3)],
        "tau_start_s": summary(m["rise"]),
        "tau_stop_s": summary(m["fall"]),
        "speed_noise_cv": summary(m["cv"]),
        "heading_wobble_deg_s": summary(m["yaw_wob"]),
        "side_slip_ratio": summary(m["slip"]),
        "odometry_scale": {"value": 0.90, "note": "leg odometry read ~10 % short vs tape (31 Oct, 14 Nov)"},
        "pose_noise": {"xy_sd_m": 0.02, "yaw_sd_deg": 1.0,
                       "note": "FAST-LIO standing repeatability 0.3 cm, but 6.5 cm sideways disagreement vs tape on 2 Nov; 2 cm used as a middle value"},
        "lie_down_drift": {},
        "limits": "Docking runs at <= 0.1 m/s; logged walking was 0.13-0.55 m/s, so lag and wobble are extrapolated.",
    }
    for k, v in drifts.items():
        params["lie_down_drift"][k] = {
            "mean_fwd_left_twist": [round(float(a), 4) for a in v.mean(axis=0)],
            "sd_fwd_left_twist": [round(float(a), 4) for a in (v.std(axis=0, ddof=1) if len(v) > 1 else np.zeros(3))],
            "n": int(len(v))}

    # keep drift sets that come from other sources (e.g. "26 Nov real pad", added 1 Dec by hand)
    old_path = os.path.join(HERE, "sim_params.json")
    if os.path.exists(old_path):
        with open(old_path) as f:
            for k, v in json.load(f).get("lie_down_drift", {}).items():
                params["lie_down_drift"].setdefault(k, v)

    with open(old_path, "w") as f:
        json.dump(params, f, indent=1)

    print(f"Log: {params['source_log']}  ({len(m['speeds'])} walking stretches, "
          f"{params['logged_speed_range_mps'][0]}-{params['logged_speed_range_mps'][1]} m/s)\n")
    print(f"Start-up lag  tau = {params['tau_start_s']['median']:.2f} s   (n={params['tau_start_s']['n']})")
    print(f"Stop lag      tau = {params['tau_stop_s']['median']:.2f} s   (n={params['tau_stop_s']['n']})")
    print(f"Speed wobble      = {100 * params['speed_noise_cv']['median']:.0f} % of speed (SD)")
    print(f"Heading wobble    = {params['heading_wobble_deg_s']['median']:.1f} deg/s (SD)")
    print(f"Side slip         = {100 * params['side_slip_ratio']['median']:.0f} % of forward speed\n")
    print("Lie-down drift (fwd, left in m; twist in deg), mean / SD:")
    for k, v in params["lie_down_drift"].items():
        print(f"  {k:<45} {v['mean_fwd_left_twist']}  /  {v['sd_fwd_left_twist']}")
    print("\nSaved sim_params.json")


if __name__ == "__main__":
    main()
