#!/usr/bin/env python3
"""
Quick checks of the new robot-house options in dock_env.py (2 Dec 2026).

  1. Walls are solid: drive in, then sideways into a wall -> "hit wall".
  2. Docking mode inside the house: full speed asked, but speed stays <= 0.05 m/s, turning <= 0.10 rad/s.
  3. Camera vs FAST-LIO-like pose: how much the position reading jumps from step to step while standing still.

Run:  .venv-rl/bin/python check_house_env.py
"""
import numpy as np

from dock_env import DockEnv

env = DockEnv(pose="aruco", house=True)

# 1) walls
env.reset(seed=3)
env.s[:] = [-0.9, 0.0, 0.0]
for _ in range(600):
    a = [1, 0, 0, 0] if env.s[0] < -0.3 else [0, 1, 0, 0]      # forward into the house, then sideways
    obs, r, term, trunc, info = env.step(a)
    if term or trunc:
        break
print(f"1. sideways into the wall: {info['result']} at x {info['true_pose'][0]:.2f} m, "
      f"y {info['true_pose'][1]:.2f} m  (expect 'hit wall', y about 0.2 m)")

# 2) docking mode inside
env.reset(seed=4)
env.s[:] = [-0.2, 0.0, 0.0]
for _ in range(40):
    env.step([1, 0, 1, 0])                                      # ask for full speed + full turn
print(f"2. inside the house: speed {np.hypot(*env.v[:2]):.3f} m/s, turn {env.v[2]:.2f} rad/s  "
      f"(expect 0.050 and 0.10)")

# 3) position jitter while standing still
print("3. position reading while standing still (cm):")
for pose in ("lio", "aruco"):
    e = DockEnv(pose=pose)
    for x0 in (-1.0, -0.5, 0.0):
        e.reset(seed=1)
        e.s[:] = [x0, 0.03, 0.0]
        e.v[:] = 0
        xy = np.array([e.step([0, 0, 0, 0])[0][:2] for _ in range(50)]) * 100
        print(f"   {pose:<6} {abs(x0):.1f} m from pad: wobble sd x {xy[:, 0].std():.1f}, y {xy[:, 1].std():.1f}")
