#!/usr/bin/env python3
"""
T20 check (1 Dec 2026): does the simulator agree with the REAL pad?

Uses the 26 Nov Contact Charging Board trials (~/a2_session_2026-11-26/pad_trials.csv).
  Part 1 - contact: for each real lie-down, look up the sim tolerance map at the measured
           body offset and compare "sim says charge" with "real charged".
  Part 2 - drift:   compare the real slide when lying down with the drift the sim uses
           (T20 pass rule: sim drift within 1 cm of real).

Run:  .venv-rl/bin/python check_real_pad.py
"""
import csv
import json
import os
import statistics as st

from dock_env import ToleranceMap, load_params

HERE = os.path.dirname(os.path.abspath(__file__))
# where the 26 Nov trial sheet can be: team repo data folder, or the session folder on the laptop
CSV_PLACES = [os.path.join(HERE, "..", "data", "sessions", "2026-11-26_real_pad", "pad_trials.csv"),
              os.path.expanduser("~/a2_session_2026-11-26/pad_trials.csv")]
CSV = next((p for p in CSV_PLACES if os.path.exists(p)), None)
if CSV is None:
    raise SystemExit("pad_trials.csv (26 Nov) not found. It is in the team repo under "
                     "data/sessions/2026-11-26_real_pad/. Results are summarised in T20_RESULTS_2026-12-02.md.")
LENS_FWD, LENS_LEFT = 0.338, 0.034      # front camera lens from body centre (Unitree a2.urdf)
PLATE_CENTRE_FROM_WALL = 0.7655         # tape-measured 26 Nov (plates span 63.1-90.0 cm)

rows = [r for r in csv.DictReader(open(CSV)) if r["trial"].isdigit() and r["lying_lens_wall_cm"]]

# ---- Part 1: contact -------------------------------------------------------
# Robot lies head towards the wall. Body offset from plate-pair centre, in the sim frame:
#   x = forward (towards the wall), y = robot's left.
print("Part 1 - does the sim predict charging at the real lying positions?\n")
print(f"{'trial':>5} {'fwd cm':>7} {'left cm':>8} {'real':>6}   {'v2 map':>7}   {'v1 map (old)':>12}")
maps = {v: ToleranceMap(v) for v in ("v1", "v2")}
agree = {"v1": 0, "v2": 0}
for r in rows:
    lens_wall = float(r["lying_lens_wall_cm"]) / 100
    body_wall = lens_wall + LENS_FWD                      # body centre is behind the lens
    fwd = PLATE_CENTRE_FROM_WALL - body_wall               # + = body is closer to the wall than the plates
    left = -(float(r["lying_lens_side_cm"]) / 100) - LENS_LEFT   # csv side: + = robot's right
    real = r["charging"].strip().lower() == "yes"
    pred = {v: m.success(fwd, left, 0.0) for v, m in maps.items()}
    for v in agree:
        agree[v] += pred[v] == real
    yn = lambda b: "yes" if b else "NO"
    print(f"{r['trial']:>5} {100 * fwd:>7.1f} {100 * left:>8.1f} {yn(real):>6}   {yn(pred['v2']):>7}   {yn(pred['v1']):>12}")
n = len(rows)
print(f"\nAgreement with the real pad: v2 map {agree['v2']}/{n}, old v1 map {agree['v1']}/{n}")
print("(twist was not measured, so yaw = 0 is assumed; grid step is 1 cm, so +-1 cm at the edges)")

# ---- Part 2: drift ---------------------------------------------------------
print("\nPart 2 - lie-down slide: real pad vs what the sim uses (forward, cm; - = slides back)\n")
p = load_params()["lie_down_drift"]
real = p["26 Nov real pad (8 lie-downs)"]
real_mean = 100 * real["mean_fwd_left_twist"][0]
print(f"  real pad 26 Nov (n={real['n']}):  {real_mean:+.1f} cm  (sd {100 * real['sd_fwd_left_twist'][0]:.1f})")
for name, key in (("sim 'tape' (2 Nov)", "2 Nov tape (4 trials)"),
                  ("sim 'lio' (4 Nov)", "4 Nov FAST-LIO, stand-then-lie (11 trials)")):
    m = 100 * p[key]["mean_fwd_left_twist"][0]
    diff = abs(m - real_mean)
    print(f"  {name:<22} {m:+.1f} cm  -> difference {diff:.1f} cm  {'PASS (<= 1 cm)' if diff <= 1.0 else 'FAIL (> 1 cm)'}")
