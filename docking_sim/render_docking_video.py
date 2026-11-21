#!/usr/bin/env python3
"""
Video 6: MuJoCo docking animation (laptop only, no robot needed).

Three lie-downs onto the Unitree Contact Charging Board, each from standing:
  A. centred                 -> both electrodes on their plates  (contact)
  B. 8 cm to the left        -> electrodes miss their plates     (no contact)
  C. 10 cm too far forward   -> still on the plates              (contact)
Left half: angled view. Right half: top view with the body see-through, so
the (assumed) electrodes can be seen over the copper plates.

Same model and rules as dock_tolerance_study.py: Unitree's A2 MJCF, the REAL
lying joint angles read on 12 Nov, electrodes ASSUMED centred 147 mm apart.

Run:  MUJOCO_GL=egl ~/unitree_a2/battery/.venv-ml/bin/python render_docking_video.py
Out:  results/docking_video_6.mp4 (1280 x 720, 30 fps)
"""
import os

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from dock_sim_common import (A2_XML, A2_DIR, PAD_L, PAD_W, PAD_H, PLATE_W, PLATE_L, PLATE_PITCH,
                             KP, KD, TAU_MAX, lying_pose, rpy_deg)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "docking_video_6.mp4")
W, H, FPS = 1280, 720, 30
ELEC_Y, ELEC_R, GAP_OK = PLATE_PITCH / 2, 0.010, 0.003
BELLY_Z = -0.078                     # bottom of the body collision box in the base frame
STAND = {"hip": 0.0, "thigh": 0.8, "calf": -1.55}

# aim points: the model slides back ~4 cm while lying down, so C is aimed 14.5 cm forward
CLIPS = [("A. Centred on the pad", 0.00, 0.00),
         ("B. 8 cm to the left (like the 4 Nov drift)", 0.00, 0.08),
         ("C. About 10 cm too far forward", 0.145, 0.00)]


def font(size, bold=False):
    for p in (f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf",):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def build_scene():
    spec = mujoco.MjSpec.from_file(A2_XML)
    spec.meshdir = os.path.join(A2_DIR, "meshes")
    spec.option.timestep = 0.002
    spec.visual.global_.offwidth = W
    spec.visual.global_.offheight = H
    wb = spec.worldbody
    wb.add_light(pos=[0, 0, 3], dir=[0, 0, -1], diffuse=[0.8, 0.8, 0.8])
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1],
                rgba=[0.85, 0.85, 0.82, 1], friction=[0.8, 0.02, 0.001])
    wb.add_geom(name="pad", type=mujoco.mjtGeom.mjGEOM_BOX, size=[PAD_L / 2, PAD_W / 2, PAD_H / 2],
                pos=[0, 0, PAD_H / 2], rgba=[0.18, 0.18, 0.2, 1], friction=[0.8, 0.02, 0.001])
    for side in (+1, -1):                             # copper plates, visual only
        wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[PLATE_L / 2, PLATE_W / 2, 0.0008],
                    pos=[0, side * PLATE_PITCH / 2, PAD_H + 0.0008], rgba=[0.62, 0.36, 0.16, 1],
                    contype=0, conaffinity=0)
    base = spec.body("base_link")
    for g in base.geoms:                              # see-through body
        g.rgba = [g.rgba[0], g.rgba[1], g.rgba[2], 0.28]
    for side in (+1, -1):                             # assumed electrodes, visual only
        base.add_geom(name=f"elec_{'L' if side > 0 else 'R'}", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                      size=[0.014, 0.004, 0], pos=[0, side * ELEC_Y, BELLY_Z + 0.004],
                      rgba=[0.1, 0.55, 1.0, 1], contype=0, conaffinity=0)
    m = spec.compile()
    return m, mujoco.MjData(m)


def joints(m):
    lie = lying_pose()
    out = []
    for name, q_lie in lie.items():
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
        q_st = STAND[name.split("_")[1]]
        out.append((m.jnt_qposadr[jid], m.jnt_dofadr[jid], q_st, q_lie))
    return out


def electrode_status(m, d):
    """[(name, on_plate)] using the same rule as the tolerance study."""
    res = []
    for side, nm in ((+1, "left"), (-1, "right")):
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"elec_{'L' if side > 0 else 'R'}")
        p = d.geom_xpos[gid].copy(); p[2] -= 0.004       # bottom face of the marker = belly surface
        cy = side * PLATE_PITCH / 2
        inside = abs(p[0]) <= PLATE_L / 2 - ELEC_R and abs(p[1] - cy) <= PLATE_W / 2 - ELEC_R
        res.append((nm, bool(inside and p[2] - PAD_H <= GAP_OK)))
    return res


def overlay(img, title, sub, status=None, final=None):
    im = Image.fromarray(img); dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, W, 64], fill=(20, 24, 32))
    dr.text((20, 10), title, font=font(30, True), fill=(255, 255, 255))
    dr.text((W - 20, 20), sub, font=font(20), fill=(200, 200, 200), anchor="ra")
    dr.text((20, H - 34), "angled view", font=font(18), fill=(60, 60, 60))
    dr.text((W // 2 + 16, H - 32), "top view (body see-through): blue = electrodes, copper = plates",
            font=font(16), fill=(60, 60, 60))
    if status is not None:
        ok = all(s for _, s in status)
        dr.rectangle([0, 64, W, 120], fill=(42, 157, 143) if ok else (200, 70, 50))
        bad = [n for n, s in status if not s]
        txt = ("CONTACT: both electrodes on their plates" if ok else
               "NO CONTACT: " + ("both electrodes miss their plates" if len(bad) == 2 else f"{bad[0]} electrode misses its plate"))
        dr.text((20, 78), txt, font=font(24, True), fill=(255, 255, 255))
        if final:
            dr.text((W - 20, 82), final, font=font(18), fill=(255, 255, 255), anchor="ra")
    return np.asarray(im)


def card(lines, sizes, colours=None, bg=(20, 24, 32), image=None):
    im = Image.new("RGB", (W, H), bg); dr = ImageDraw.Draw(im)
    y = 110 if image is None else 40
    for i, (t, s) in enumerate(zip(lines, sizes)):
        dr.text((W // 2, y), t, font=font(s, i == 0), fill=(colours or {}).get(i, (255, 255, 255)), anchor="ma")
        y += int(s * 1.7)
    if image is not None:
        pic = Image.open(image).convert("RGB")
        pic.thumbnail((W - 80, H - y - 20))
        im.paste(pic, ((W - pic.width) // 2, y + 5))
    return np.asarray(im)


def main():
    m, d = build_scene()
    js = joints(m)
    ren = mujoco.Renderer(m, H - 64, W // 2)
    cam_a = mujoco.MjvCamera(); cam_a.lookat[:] = [0, 0, 0.12]; cam_a.distance = 1.6
    cam_a.azimuth = 215; cam_a.elevation = -28
    cam_t = mujoco.MjvCamera(); cam_t.lookat[:] = [0, 0, 0.0]; cam_t.distance = 1.05
    cam_t.azimuth = 0; cam_t.elevation = -89.5          # top view: head up the image, robot's left on the left
    opt = mujoco.MjvOption()
    steps_per_frame = int(round(1 / FPS / m.opt.timestep))

    def frame():
        halves = []
        for cam in (cam_a, cam_t):
            ren.update_scene(d, camera=cam, scene_option=opt)
            halves.append(ren.render())
        body = np.concatenate(halves, axis=1)
        top = np.full((64, W, 3), 255, np.uint8)
        return np.concatenate([top, body], axis=0)

    writer = imageio.get_writer(OUT, fps=FPS, codec="libx264", quality=8, macro_block_size=8)
    title = card(["Docking on the charging pad: how precise must the robot be?",
                  "Unitree A2 PRO  |  MuJoCo simulation  |  real lying pose read from the robot (12 Nov 2026)",
                  "The robot lies down so two electrodes under its body touch the pad's metal plates.",
                  "In this simulation the robot slides back about 4 cm while lying down; the final offset is shown."],
                 [34, 20, 22, 18], {1: (180, 180, 180), 3: (180, 180, 180)})
    for _ in range(int(3.5 * FPS)):
        writer.append_data(title)

    for name, dx, dy in CLIPS:
        mujoco.mj_resetData(m, d)
        d.qpos[0:3] = [dx, dy, 0.45]; d.qpos[3:7] = [1, 0, 0, 0]
        for qa, da, q_st, _ in js:
            d.qpos[qa] = q_st
        mujoco.mj_forward(m, d)
        sub = f"aimed: forward {dx * 100:+.1f} cm, left {dy * 100:+.1f} cm"

        def run(seconds, target, label_status=False):
            n = int(seconds * FPS)
            for f in range(n):
                a = f / max(1, n - 1)
                for _ in range(steps_per_frame):
                    d.qfrc_applied[:] = 0
                    for qa, da, q_st, q_lie in js:
                        q = target(q_st, q_lie, a)
                        d.qfrc_applied[da] = np.clip(KP * (q - d.qpos[qa]) - KD * d.qvel[da], -TAU_MAX, TAU_MAX)
                    mujoco.mj_step(m, d)
                st = electrode_status(m, d) if label_status else None
                fin = (f"ended: fwd {d.qpos[0] * 100:+.1f} cm, left {d.qpos[1] * 100:+.1f} cm"
                       if label_status else None)
                writer.append_data(overlay(frame(), name, sub, st, fin))

        run(1.2, lambda s, l, a: s)                                              # standing
        run(2.8, lambda s, l, a: s + (l - s) * (0.5 - 0.5 * np.cos(np.pi * a)))  # lying down
        run(0.8, lambda s, l, a: l)                                              # settle
        run(2.6, lambda s, l, a: l, label_status=True)                           # result
        print(name, electrode_status(m, d), "final", d.qpos[:2].round(3), "rpy", rpy_deg(d).round(1))

    end_img = os.path.join(HERE, "results", "tolerance_map.png")
    end = card(["Result: about ±11 cm forward/back, but only ±4.5 cm sideways",
                "6,975 simulated lie-downs. Green = contact, yellow = electrode off its plate. Dots = real drift trials.",
                "So: line up sideways precisely before lying down. Electrode position is assumed until measured."],
               [30, 18, 18], {1: (190, 190, 190), 2: (233, 196, 106)}, image=end_img if os.path.exists(end_img) else None)
    for _ in range(int(6 * FPS)):
        writer.append_data(end)
    writer.close()
    print("saved", OUT)


if __name__ == "__main__":
    main()
