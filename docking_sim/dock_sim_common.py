"""Shared helpers for the A2 docking tolerance study (MuJoCo, laptop only).

Model: Unitree's own A2 MJCF (~/unitree_a2/unitree_ros/robots/a2_description/a2.xml),
loaded unchanged and extended in memory with a floor and the charging pad.
The legs are held at the REAL lying joint angles read from the robot on
12 Nov 2026 (lying_pose_2026-11-12.json) with a stiff PD hold.
"""
import json
import os

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# Unitree's A2 description from github.com/unitreerobotics/unitree_ros (robots/a2_description)
A2_DIR = os.environ.get("A2_DESCRIPTION", os.path.expanduser("~/unitree_a2/unitree_ros/robots/a2_description"))
A2_XML = os.path.join(A2_DIR, "a2.xml")

# Unitree Contact Charging Board (from Unitree's drawing): 457 x 330 x 21.5 mm.
# Two electrode plates ~119.4 x 259.4 mm, centres 147 mm apart.
PAD_L, PAD_W, PAD_H = 0.457, 0.330, 0.0215
PLATE_W, PLATE_L, PLATE_PITCH = 0.1194, 0.2594, 0.147

# SDK motor order (FR, FL, RR, RL) x (hip, thigh, calf) -> MJCF joint names
SDK_ORDER = [f"{leg}_{j}_joint" for leg in ("FR", "FL", "RR", "RL") for j in ("hip", "thigh", "calf")]
KP, KD, TAU_MAX = 300.0, 8.0, 120.0


def lying_pose():
    with open(os.path.join(HERE, "lying_pose_2026-11-12.json")) as f:
        q = json.load(f)["q_mean"]
    return {f"{k}_joint": v for k, v in q.items()}


def build(with_pad=True, pad_x=0.0):
    spec = mujoco.MjSpec.from_file(A2_XML)
    spec.meshdir = os.path.join(A2_DIR, "meshes")
    spec.option.timestep = 0.002
    wb = spec.worldbody
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1], friction=[0.8, 0.02, 0.001])
    if with_pad:
        wb.add_geom(name="pad", type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[PAD_L / 2, PAD_W / 2, PAD_H / 2], pos=[pad_x, 0, PAD_H / 2],
                    rgba=[0.15, 0.15, 0.15, 1], friction=[0.8, 0.02, 0.001])
    m = spec.compile()
    return m, mujoco.MjData(m)


def joint_ids(m):
    pose = lying_pose()
    out = []
    for name, q in pose.items():
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
        out.append((jid, m.jnt_qposadr[jid], m.jnt_dofadr[jid], q))
    return out


def place(m, d, x, y, yaw, z=0.25):
    """Robot in the lying pose, body above (x, y) with heading yaw."""
    mujoco.mj_resetData(m, d)
    d.qpos[0:3] = [x, y, z]
    d.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    for jid, qa, da, q in joint_ids(m):
        d.qpos[qa] = q
    mujoco.mj_forward(m, d)


def hold_step(m, d, js):
    d.qfrc_applied[:] = 0
    for jid, qa, da, q in js:
        tau = KP * (q - d.qpos[qa]) - KD * d.qvel[da]
        d.qfrc_applied[da] = np.clip(tau, -TAU_MAX, TAU_MAX)
    mujoco.mj_step(m, d)


def settle(m, d, seconds=3.0):
    js = joint_ids(m)
    for _ in range(int(seconds / m.opt.timestep)):
        hold_step(m, d, js)


def rpy_deg(d):
    w, x, y, z = d.qpos[3:7]
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.degrees([roll, pitch, yaw])


def contacts(m, d, geom_name):
    """Robot bodies touching the given world geom."""
    gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
    bodies = set()
    for c in d.contact[:d.ncon]:
        if gid in (c.geom1, c.geom2):
            other = c.geom2 if c.geom1 == gid else c.geom1
            bodies.add(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[other]))
    return bodies


def belly_bottom_points(m, d, local_pts):
    """World positions of points given in the base_link frame."""
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    R = d.xmat[bid].reshape(3, 3)
    return np.array([d.xpos[bid] + R @ np.asarray(p) for p in local_pts])
