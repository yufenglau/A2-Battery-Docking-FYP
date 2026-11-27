"""
house_scene.py - MuJoCo scene of the docking bay: charging pad + dog house + 4 ArUco markers
+ the A2 with its FRONT CAMERA. Laptop only, nothing here talks to the robot.

PAD FRAME (same as dock_env.py): pad centre = (0, 0) on the floor, +x = the way the robot
walks INTO the house, +y = the robot's LEFT while walking in, z up.

                 back wall (x = +0.70)   [22]  [23]  <- markers on the inside face
            +------------------------------------+
            |                                    |
   y=+0.45  |              [ pad ]               |  y=-0.45     inner width 0.90 m
            |                                    |
   [20]=====+  entrance (x = -0.60)              +=====[21]    <- markers on the front face
                                                                  of the entrance panels
                       x  PD (x = -1.20)

Everything that is NOT measured yet is a number in HOUSE / CAMERA below, so one edit
updates the whole simulation. Values marked ASSUMED must be replaced after measuring:
  - house sizes (design proposal from docking_bay_layout.html, not built yet)
  - camera field of view and tilt (do the ChArUco calibration, then put the real numbers here)
  - electrode plate layout (same assumption as the 12 Nov tolerance study)

Robot model: Unitree's own a2.xml (unchanged), legs set to the REAL standing joint angles
read on 4 Nov 2026 (sport mode 2, robot still, 4,533 samples) or the REAL lying angles
from 12 Nov. Camera mount from Unitree's a2.urdf: camera_link at (0.3381, 0.0336, 0.0525) m
from base_link.
"""
import json
import os
import sys

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIM_DIR = os.path.dirname(HERE)
sys.path.insert(0, SIM_DIR)
from dock_sim_common import A2_DIR, A2_XML, PAD_H, PAD_L, PAD_W, PLATE_L, PLATE_PITCH, PLATE_W  # noqa: E402

TEX_DIR = os.path.join(HERE, "textures")

# ------------------------------------------------------------------ numbers to measure / tune
# Real standing angles (4 Nov 2026, mode 2, still). SDK order FR, FL, RR, RL.
STAND_Q = {"FR_hip": 0.050, "FR_thigh": 0.642, "FR_calf": -1.353,
           "FL_hip": -0.052, "FL_thigh": 0.649, "FL_calf": -1.349,
           "RR_hip": 0.047, "RR_thigh": 0.670, "RR_calf": -1.357,
           "RL_hip": -0.046, "RL_thigh": 0.669, "RL_calf": -1.362}
STAND_Z = 0.467          # base_link height when standing with STAND_Q (feet on the floor), from the model
LIE_Z = 0.12             # base_link height lying (Isaac test 0.121; MuJoCo settle ~0.12)

# Robot outline for the wall check (from the model's mesh vertices, standing): x -0.46..+0.39, y +-0.22
BODY_X = (-0.46, 0.39)
BODY_HALF_W = 0.22
ROBOT_TOP = 0.598        # floor to the highest point (top of the LiDAR cages), standing  -> "H"

HOUSE = {
    "inner_half_w": 0.45,     # ASSUMED: inner width 0.90 m (layout page: >= 0.85 m)
    "back_x": 0.70,           # ASSUMED: inside face of the back wall, from the pad centre
    "entrance_x": -0.60,      # ASSUMED: the entrance plane, from the pad centre
    "wall_t": 0.018,          # 18 mm plywood
    "roof_gap": 0.18,         # roof = H + 18 cm (user's decision 23 Nov: roof above standing height)
    "panel_w": 0.26,          # entrance panels beside the opening, carry markers 20/21
    "pd_x": -1.20,            # pre-dock spot (tape cross)
    "marker_mm": 150,         # black square
    "margin_mm": 20,          # white border around it
    "back_marker_y": 0.12,    # 22 at +y (robot's left), 23 at -y
}

CAMERA = {
    "pos": (0.3381, 0.0336, 0.0525),   # from Unitree's a2.urdf (camera_joint)
    "pitch_deg": 0.0,                  # ASSUMED: tilt down (+) of the lens. Measure!
    "hfov_deg": 100.0,                 # ASSUMED: horizontal field of view. Wide angle; calibrate!
    "width": 960, "height": 540,       # real stream is 1920x1080; half size keeps the sim fast
}

ARUCO_DICT = "DICT_4X4_50"
MARKER_IDS = {"left_entrance": 20, "right_entrance": 21, "left_back": 22, "right_back": 23}


def roof_z():
    return ROBOT_TOP + HOUSE["roof_gap"]


def marker_z():
    """Marker centres at the camera's height while standing (layout page rule)."""
    return STAND_Z + CAMERA["pos"][2]


def marker_layout():
    """id -> (centre xyz in the pad frame, outward normal). All markers face -x (towards PD)."""
    h, z = HOUSE, marker_z()
    t = h["wall_t"]
    panel_y = h["inner_half_w"] + t + h["panel_w"] / 2
    ent_face = h["entrance_x"] - 0.001                # front face of the entrance panels
    back_face = h["back_x"] - 0.001                   # inside face of the back wall
    return {
        MARKER_IDS["left_entrance"]: (np.array([ent_face, +panel_y, z]), np.array([-1.0, 0, 0])),
        MARKER_IDS["right_entrance"]: (np.array([ent_face, -panel_y, z]), np.array([-1.0, 0, 0])),
        MARKER_IDS["left_back"]: (np.array([back_face, +h["back_marker_y"], z]), np.array([-1.0, 0, 0])),
        MARKER_IDS["right_back"]: (np.array([back_face, -h["back_marker_y"], z]), np.array([-1.0, 0, 0])),
    }


def marker_corners_world():
    """id -> 4x3 corners of the BLACK square in OpenCV order (top-left, top-right, bottom-right,
    bottom-left) as seen by someone standing at PD looking at the marker (+x direction)."""
    s = HOUSE["marker_mm"] / 1000 / 2
    out = {}
    for mid, (c, _n) in marker_layout().items():
        # viewer looks along +x: their right = -y, up = +z
        right, up = np.array([0, -1.0, 0]), np.array([0, 0, 1.0])
        out[mid] = np.array([c - right * s + up * s, c + right * s + up * s,
                             c + right * s - up * s, c - right * s - up * s])
    return out


# ------------------------------------------------------------------ textures
def make_marker_textures():
    """PNG per marker id (black square + white margin), made with OpenCV's own generator."""
    import cv2
    os.makedirs(TEX_DIR, exist_ok=True)
    dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, ARUCO_DICT))
    px = 600
    margin = round(px * HOUSE["margin_mm"] / HOUSE["marker_mm"])
    paths = {}
    for mid in MARKER_IDS.values():
        img = cv2.aruco.generateImageMarker(dic, mid, px)
        img = cv2.copyMakeBorder(img, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=255)
        # MuJoCo shows a 2-D texture MIRRORED on a box face that points along -x (found by test:
        # the unflipped markers were not detected, flipped they were) -> flip it here once.
        rgb = cv2.flip(cv2.cvtColor(img, cv2.COLOR_GRAY2RGB), 1)
        p = os.path.join(TEX_DIR, f"aruco_{mid}.png")
        cv2.imwrite(p, rgb)
        paths[mid] = p
    return paths


def _floor_texture():
    """Light grey lab floor with faint 0.5 m tiles (helps judge distances in the overview video)."""
    p = os.path.join(TEX_DIR, "floor.png")
    if not os.path.exists(p):
        import cv2
        os.makedirs(TEX_DIR, exist_ok=True)
        img = np.full((512, 512, 3), 178, np.uint8)
        rng = np.random.default_rng(0)
        img = np.clip(img.astype(int) + rng.normal(0, 6, img.shape[:2])[..., None], 0, 255).astype(np.uint8)
        img[:3, :] = 150
        img[:, :3] = 150
        cv2.imwrite(p, img)
    return p


# ------------------------------------------------------------------ scene
def _quat_from_mat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=float).flatten())
    return q


def camera_rotation_in_body(pitch_deg=None):
    """Rotation (3x3, columns = MuJoCo camera x, y, z axes in the base_link frame).
    MuJoCo cameras look along their -z with +y up. Pitch > 0 tilts the lens down."""
    th = np.radians(CAMERA["pitch_deg"] if pitch_deg is None else pitch_deg)
    R0 = np.array([[0, 0, -1],          # cam x = body -y (right),  cam y = body +z (up),  cam z = body -x
                   [-1, 0, 0],
                   [0, 1, 0]], dtype=float)
    c, s = np.cos(th), np.sin(th)
    Ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])   # about body y: +th turns +x towards -z (nose down)
    return Ry @ R0


def fovy_deg():
    w, h = CAMERA["width"], CAMERA["height"]
    return float(np.degrees(2 * np.arctan(np.tan(np.radians(CAMERA["hfov_deg"]) / 2) * h / w)))


def intrinsics():
    """Pinhole K matrix that matches the MuJoCo render exactly (no lens distortion in the sim)."""
    w, h = CAMERA["width"], CAMERA["height"]
    f = (h / 2) / np.tan(np.radians(fovy_deg()) / 2)
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])


def build(house=True, robot=True):
    spec = mujoco.MjSpec.from_file(A2_XML) if robot else mujoco.MjSpec()
    if robot:
        spec.meshdir = os.path.join(A2_DIR, "meshes")
    spec.option.timestep = 0.002
    spec.visual.global_.offwidth = 1920
    spec.visual.global_.offheight = 1080
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.45, 0.45, 0.45]
    wb = spec.worldbody
    tex = make_marker_textures()

    # floor
    spec.add_texture(name="floor_tex", type=mujoco.mjtTexture.mjTEXTURE_2D, file=_floor_texture())
    spec.add_material(name="floor_mat", texrepeat=[2, 2], texuniform=True,
                      textures=["", "floor_tex"] + [""] * 8)
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[4, 4, 0.1], material="floor_mat",
                friction=[0.8, 0.02, 0.001])
    wb.add_light(name="room", pos=[-1.0, 0, 2.6], dir=[0.3, 0, -1], diffuse=[0.55, 0.55, 0.55],
                 castshadow=False)

    # pad + electrode plates (plates are visual only; layout ASSUMED, same as the tolerance study)
    wb.add_geom(name="pad", type=mujoco.mjtGeom.mjGEOM_BOX, size=[PAD_L / 2, PAD_W / 2, PAD_H / 2],
                pos=[0, 0, PAD_H / 2], rgba=[0.12, 0.12, 0.13, 1], friction=[0.8, 0.02, 0.001])
    for side in (+1, -1):
        wb.add_geom(name=f"plate_{'L' if side > 0 else 'R'}", type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[PLATE_L / 2, PLATE_W / 2, 0.0006], pos=[0, side * PLATE_PITCH / 2, PAD_H + 0.0006],
                    rgba=[0.72, 0.45, 0.2, 1], contype=0, conaffinity=0)

    # PD tape cross (orange, visual only)
    pdx = HOUSE["pd_x"]
    for sx, sy in ((0.15, 0.012), (0.012, 0.15)):
        wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[sx, sy, 0.0005], pos=[pdx, 0, 0.0006],
                    rgba=[0.95, 0.45, 0.1, 1], contype=0, conaffinity=0)
    # centre line tape from PD to the pad (helps people see the path; the robot does NOT use it)
    wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[(0 - pdx) / 2 - PAD_L / 2 / 2, 0.006, 0.0004],
                pos=[(pdx - PAD_L / 2) / 2, 0, 0.0005], rgba=[0.95, 0.45, 0.1, 0.6], contype=0, conaffinity=0)

    if house:
        _add_house(spec, wb, tex)

    if robot:
        base = spec.body("base_link")
        R = camera_rotation_in_body()
        base.add_camera(name="front_cam", pos=list(CAMERA["pos"]), quat=list(_quat_from_mat(R)),
                        fovy=fovy_deg())
        # small marker so the camera position is visible in the overview
        base.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.012, 0, 0], pos=list(CAMERA["pos"]),
                      rgba=[0.1, 0.6, 1.0, 1], contype=0, conaffinity=0, group=2)
    m = spec.compile()
    return m, mujoco.MjData(m)


def _add_house(spec, wb, tex):
    h = HOUSE
    t, hw, bx, ex, rz = h["wall_t"], h["inner_half_w"], h["back_x"], h["entrance_x"], roof_z()
    wood = [0.80, 0.70, 0.55, 1]
    L = bx - ex
    # side walls (from the entrance to the back wall)
    for side in (+1, -1):
        wb.add_geom(name=f"wall_side_{'L' if side > 0 else 'R'}", type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[L / 2, t / 2, rz / 2], pos=[ex + L / 2, side * (hw + t / 2), rz / 2], rgba=wood)
        # entrance panel beside the opening (marker 20 / 21 on its front face)
        wb.add_geom(name=f"panel_{'L' if side > 0 else 'R'}", type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[t / 2, h["panel_w"] / 2, rz / 2],
                    pos=[ex + t / 2, side * (hw + t + h["panel_w"] / 2), rz / 2], rgba=wood)
    # back wall
    wb.add_geom(name="wall_back", type=mujoco.mjtGeom.mjGEOM_BOX, size=[t / 2, hw + t, rz / 2],
                pos=[bx + t / 2, 0, rz / 2], rgba=wood)
    # roof (group 4 so the overview camera can hide it; the robot camera always sees it.
    # Not group 3: Unitree's model uses group 3 for its collision boxes.)
    wb.add_geom(name="roof", type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[L / 2 + t, hw + t + h["panel_w"], t / 2], pos=[ex + L / 2, 0, rz + t / 2],
                rgba=[0.55, 0.42, 0.3, 1], group=4)
    # light under the roof (a real house would be darker; vary this later for robustness tests)
    wb.add_light(name="house", pos=[0.0, 0, rz - 0.05], dir=[0, 0, -1], diffuse=[0.35, 0.35, 0.35],
                 castshadow=False)
    # markers: thin textured boxes, white margin included
    full = (h["marker_mm"] + 2 * h["margin_mm"]) / 1000
    for mid, (c, _n) in marker_layout().items():
        spec.add_texture(name=f"tex_{mid}", type=mujoco.mjtTexture.mjTEXTURE_2D, file=tex[mid])
        spec.add_material(name=f"mat_{mid}", textures=["", f"tex_{mid}"] + [""] * 8, texuniform=False,
                          texrepeat=[1, 1], emission=0.35)
        # A box face that points along -x shows the 2D texture; the plate sits 1 mm in front of the wall
        wb.add_geom(name=f"aruco_{mid}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.0005, full / 2, full / 2],
                    pos=list(c), material=f"mat_{mid}", contype=0, conaffinity=0)


def robot_cam_option():
    """What the robot camera renders: world (0) + roof (4). The robot's own body is hidden
    (self-occlusion of the real lens is unknown; check on a real frame)."""
    o = mujoco.MjvOption()
    o.geomgroup[:] = [1, 0, 0, 0, 1, 0]
    return o


def overview_option(roof=False):
    o = mujoco.MjvOption()
    o.geomgroup[:] = [1, 1, 1, 0, 1 if roof else 0, 0]
    return o


# ------------------------------------------------------------------ robot pose helpers
def joint_qpos_adr(m, names):
    return {n: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n + "_joint")] for n in names}


def lying_q():
    with open(os.path.join(SIM_DIR, "lying_pose_2026-11-12.json")) as f:
        return json.load(f)["q_mean"]


def set_pose(m, d, x, y, yaw, legs=1.0, z=None):
    """Kinematic placement: legs = 1 standing ... 0 lying (blends joint angles and body height)."""
    lq = lying_q()
    adr = joint_qpos_adr(m, STAND_Q.keys())
    for n, a in adr.items():
        d.qpos[a] = legs * STAND_Q[n] + (1 - legs) * lq[n]
    d.qpos[0:3] = [x, y, z if z is not None else LIE_Z + legs * (STAND_Z - LIE_Z)]
    d.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)


def body_hits_house(x, y, yaw, margin=0.0):
    """True if the standing robot outline (rectangle) crosses a house wall. 2-D check, fast."""
    h = HOUSE
    c, s = np.cos(yaw), np.sin(yaw)
    pts = []
    for bx in np.linspace(BODY_X[0] - margin, BODY_X[1] + margin, 9):
        for by in (-BODY_HALF_W - margin, BODY_HALF_W + margin):
            pts.append((x + c * bx - s * by, y + s * bx + c * by))
    for by in np.linspace(-BODY_HALF_W, BODY_HALF_W, 5):
        for bx in (BODY_X[0] - margin, BODY_X[1] + margin):
            pts.append((x + c * bx - s * by, y + s * bx + c * by))
    pts = np.array(pts)
    ex, bxw, hw, t, pw = h["entrance_x"], h["back_x"], h["inner_half_w"], h["wall_t"], h["panel_w"]
    inside_len = (pts[:, 0] > ex) & (pts[:, 0] < bxw + t)
    hit_side = inside_len & (np.abs(pts[:, 1]) > hw) & (np.abs(pts[:, 1]) < hw + t)
    hit_back = (pts[:, 0] > bxw) & (pts[:, 0] < bxw + t) & (np.abs(pts[:, 1]) < hw + t)
    hit_panel = (pts[:, 0] > ex) & (pts[:, 0] < ex + t) & (np.abs(pts[:, 1]) > hw) & \
                (np.abs(pts[:, 1]) < hw + t + pw)
    # a body point beyond the side wall while the robot is partly inside = it went through the wall
    return bool(np.any(hit_side | hit_back | hit_panel))


if __name__ == "__main__":
    m, d = build()
    print(f"scene OK: {m.nbody} bodies, {m.ngeom} geoms, camera fovy {fovy_deg():.1f} deg "
          f"(hfov {CAMERA['hfov_deg']}), roof underside {roof_z():.3f} m, marker centres z {marker_z():.3f} m")
    for mid, (c, _n) in marker_layout().items():
        print(f"  marker {mid}: centre {np.round(c, 3)}")
