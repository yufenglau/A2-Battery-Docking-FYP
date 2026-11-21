"""Open the A2 in the MuJoCo viewer WITH a floor and the charging pad.

Why this exists: Unitree's a2.xml has no floor, so opening it directly
(python -m mujoco.viewer --mjcf=a2.xml) makes the robot fall forever into
an empty black space. This script uses the same scene as the simulator
(dock_sim_common.build): floor + 457 x 330 mm pad at the origin.

Usage:
  .venv-rl/bin/python view_a2.py           # robot dropped above the pad, legs limp -> it collapses
  .venv-rl/bin/python view_a2.py --hold    # legs held at the REAL lying angles (12 Nov) -> lies on the pad
  .venv-rl/bin/python view_a2.py --hold --x 0.08   # lie 8 cm off-centre (forward) to compare
"""
import argparse
import time

import mujoco
import mujoco.viewer

from dock_sim_common import build, hold_step, joint_ids, place

ap = argparse.ArgumentParser()
ap.add_argument("--hold", action="store_true", help="hold the legs at the real lying pose")
ap.add_argument("--x", type=float, default=0.0, help="body offset forward (m)")
ap.add_argument("--y", type=float, default=0.0, help="body offset left (m)")
ap.add_argument("--yaw", type=float, default=0.0, help="heading (deg)")
a = ap.parse_args()

m, d = build(with_pad=True)
place(m, d, a.x, a.y, a.yaw * 3.14159265 / 180)
js = joint_ids(m)

with mujoco.viewer.launch_passive(m, d) as v:
    v.cam.distance, v.cam.elevation, v.cam.azimuth = 2.0, -25, 135
    v.cam.lookat[:] = [0, 0, 0.1]
    while v.is_running():
        t0 = time.time()
        with v.lock():
            if a.hold:
                hold_step(m, d, js)
            else:
                d.qfrc_applied[:] = 0
                mujoco.mj_step(m, d)
        v.sync()
        dt = m.opt.timestep - (time.time() - t0)
        if dt > 0:
            time.sleep(dt)
