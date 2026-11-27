# Dog-house docking simulation (MuJoCo, laptop only)

Built 23 Nov 2026. It simulates the plan agreed that day: a dog house over the charging pad, with
4 ArUco markers. The robot uses its **front camera** to line up and walk in, then lies down on the
electrodes. Nothing here talks to the real robot.

## What is in the scene

| Part | Where (pad frame: x = into the house, y = robot's left) | Source |
|---|---|---|
| Charging pad 457 × 330 × 21.5 mm | centre (0, 0) | Unitree drawing |
| Electrode plates | along x, ±73.5 mm | **assumed** (same as the 12 Nov tolerance study) |
| House inside | x −0.60 … +0.70 m, y ±0.45 m (0.90 m wide) | **design proposal**, not built yet |
| Roof | 0.78 m = robot height 0.60 m + 18 cm | user's decision 23 Nov (roof above standing height) |
| Markers 20 / 21 | front of the entrance panels, y ±0.60 m | layout page |
| Markers 22 / 23 | inside the back wall, y ±0.12 m | layout page |
| Marker size | 150 mm black + 20 mm white border, DICT_4X4_50, centres at camera height 0.52 m | make_markers.py |
| PD (tape cross) | x −1.20 m | layout page |
| Robot | Unitree a2.xml, **real** standing angles (4 Nov) / lying angles (12 Nov) | recorded data |
| Front camera | (0.338, 0.034, 0.053) m from base_link | Unitree a2.urdf |
| Camera field of view | 100° horizontal, no tilt | **assumed**: calibrate the real one |

All the numbers live at the top of `house_scene.py` (`HOUSE`, `CAMERA`). Change them there and
every script follows.

## Files

| File | What it does |
|---|---|
| `house_scene.py` | builds the MuJoCo scene (floor, pad, house, markers, robot + camera) |
| `aruco_pose.py` | image → robot pose (x, y, yaw) from the markers. **No MuJoCo inside**, so the same file can run on PC2 with the real camera |
| `test_vision.py` | renders the camera at 7 known spots and checks the pose answer against the truth |
| `dock_house_sim.py` | the full sequence: arrive near PD → line up → walk in → stop → wait → lie → charging check → retry (max 3) |
| `coverage_map.py` | which markers the camera sees from each spot, and how accurate the pose is there |
| `view_house.py` | opens the scene in the MuJoCo window, or replays a docking run in 3D |

## How to run (from `~/unitree_a2/docking_sim`)

Check the camera + markers:

    MUJOCO_GL=egl .venv-rl/bin/python house/test_vision.py

300 docking attempts (about 10 min, 8 CPU workers):

    MUJOCO_GL=egl .venv-rl/bin/python house/dock_house_sim.py --episodes 300 --workers 8

The same starts, but with a FAST-LIO-like pose instead of the camera:

    MUJOCO_GL=egl .venv-rl/bin/python house/dock_house_sim.py --episodes 300 --pose lio

Make videos of 3 runs (left = overview, right = robot camera with the markers it found):

    MUJOCO_GL=egl .venv-rl/bin/python house/dock_house_sim.py --video 3

Look around in 3D or replay a run (no `MUJOCO_GL=egl` here, it needs a window):

    .venv-rl/bin/python house/view_house.py --replay house/results/dock_house_aruco_tape_pad10mm_seed1000.json

## What is made imperfect on purpose (each run draws new values)

- Walking: lag, speed wobble, heading wobble and side slip, from the 14 Nov log.
- Camera image: noise, JPEG like the real stream, blur while turning, room light 50–120 %.
- Calibration errors: focal length ±2 %, tilt ±1°, mount ±5 mm.
- Building errors: each marker ±5 mm. Pad placed up to 1 cm off where the markers say (`--pad-err`).
- Lie-down slide: drawn from the real drift tests (`--drift tape` = 2 Nov, `--drift lio` = 4 Nov).

## What it does NOT simulate yet (be honest about these in the report)

- **Legs are not walking.** The body is moved with the measured motion model (the same as
  `dock_env.py`). Feet, bumps and the pad edge under a foot are not simulated.
- **No fisheye distortion.** The real lens is wide-angle; after ChArUco calibration that is
  removed in software, so a pinhole camera is a fair stand-in.
- **The robot's own body is hidden from its camera.** If the real camera sees part of the
  LiDAR cage, check that on a real frame.
- Electrode layout, camera field of view, camera tilt and house size are all **assumed** until measured.
- The FAST-LIO comparison uses a well-behaved FAST-LIO (2 cm offset). On 23 Nov the real one
  diverged on the pad, so the real gap is likely bigger than the sim shows.
