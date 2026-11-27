#!/usr/bin/env python3
"""
view_house.py - open the dog-house docking scene in the MuJoCo viewer (you can rotate / zoom).

  .venv-rl/bin/python house/view_house.py                      # robot standing at PD
  .venv-rl/bin/python house/view_house.py --x 0 --lie          # robot lying on the pad
  .venv-rl/bin/python house/view_house.py --replay house/results/dock_house_aruco_tape_pad10mm_seed1000.json

  (run from ~/unitree_a2/docking_sim, WITHOUT MUJOCO_GL=egl: the viewer needs a window)

In the viewer: right panel -> Rendering -> Camera -> "front_cam" shows what the robot camera sees.
Group toggles: key 1 = robot body, key 4 = roof (hidden at start so you can look inside).
"""
import argparse
import json
import os
import sys
import time

import mujoco
import mujoco.viewer
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import house_scene as hs   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--x", type=float, default=hs.HOUSE["pd_x"])
ap.add_argument("--y", type=float, default=0.0)
ap.add_argument("--yaw", type=float, default=0.0, help="deg")
ap.add_argument("--lie", action="store_true")
ap.add_argument("--replay", help="trajectory .json written by dock_house_sim.py --video")
ap.add_argument("--speed", type=float, default=1.0, help="replay speed (2 = twice as fast)")
a = ap.parse_args()

m, d = hs.build()
hs.set_pose(m, d, a.x, a.y, np.radians(a.yaw), legs=0.0 if a.lie else 1.0)
traj = json.load(open(a.replay))["traj"] if a.replay else None

with mujoco.viewer.launch_passive(m, d) as v:
    v.cam.distance, v.cam.elevation, v.cam.azimuth = 3.2, -40, 25
    v.cam.lookat[:] = [-0.4, 0, 0.2]
    v.opt.geomgroup[4] = 0          # hide the roof
    v.opt.geomgroup[3] = 0          # hide Unitree's collision boxes
    i, t_wall0 = 0, time.time()
    while v.is_running():
        if traj:
            t_sim = (time.time() - t_wall0) * a.speed + traj[0][0]
            while i < len(traj) - 1 and traj[i + 1][0] <= t_sim:
                i += 1
            t, stage, x, y, yaw, legs = traj[i]
            with v.lock():
                hs.set_pose(m, d, x, y, yaw, legs=legs)
            if i == len(traj) - 1:          # loop the replay after 3 s
                if time.time() - t_wall0 > (traj[-1][0] - traj[0][0]) / a.speed + 3:
                    i, t_wall0 = 0, time.time()
        v.sync()
        time.sleep(0.02)
