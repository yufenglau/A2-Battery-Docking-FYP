# AI-Based Battery Management and Autonomous Docking for a Quadruped Inspection Robot

Final-year individual project (BEng Robotics and AI, University of Hertfordshire / PSB Academy) on the **Unitree A2 PRO** quadruped, done with an industry partner.

The robot carries a 360° camera around construction sites. This project covers what keeps it running: **measuring its battery, predicting how long it can keep working, deciding when it must go back to charge, and lining it up on its charging pad.**

*Last updated: 3 Dec 2026 (break: T20 docking simulator done; T21 aim point, PPO with a curriculum and the G4 comparison, 3 Dec). Work in progress. Everything here was measured on the real robot unless it says otherwise.*

---

## 1. The idea

A fixed rule like "go back at 25 %" ignores how far away the charger is and what the robot is doing. The plan is instead:

```
go back when:  energy left  ≤  energy needed to reach the pad  +  safety margin
```

To make that work, the robot needs:

1. **Real battery data** with what the robot was doing at each moment (lying, standing, walking, turning).
2. **An energy model**: how many watts each activity and each sensor costs.
3. **An AI model** that predicts the energy to get back and the remaining working time, compared against simple baselines.
4. **A decision (state machine)**: MISSION → RETURNING → DOCKING → CHARGING.
5. **Docking**: the robot lies down on Unitree's **Contact Charging Board**, so two electrodes under its body touch two plates on the pad. Unitree only documents placing the robot by hand, so **automating this alignment is the main engineering contribution.**

Navigation around the site, sound-based safety alarms and the 360° camera are teammates' projects on the same robot. This project uses their outputs (route to the pad, alarm events, camera power draw).

---

## 2. Progress so far

| Stage | Status | Result |
|---|---|---|
| Robot set-up, interfaces, risk assessment | ✅ Done | Battery, joints, IMU, camera, microphone, speaker, 4G and both LiDARs read from the laptop and the robot's own computer (PC2) |
| LiDAR safety layer for driving | ✅ Done | Two Hesai JT128 LiDARs on PC2; a LiDAR brake and safety perimeter inside the teleop |
| **Battery logger (T7)** | ✅ Passed 20 Oct | 1 hour, 0 gaps, 98.6 Wh measured; about 900 Wh pack, matching Unitree's 907 Wh spec. Runs on PC2 every session |
| **Energy model (T14)** | ✅ v1, 12 Nov | 7 sessions, 16.6 h. **Base load 93 W** (lying), + 27 W standing, + about 80 W walking, + 17–23 W for the LiDAR navigation stack. Predicts a whole unseen session's energy within **3.6 %** on average ([summary](results/t14/T14_SUMMARY.md)) |
| **Walking speed vs energy** | ✅ 14 Nov | Walking power stays about 200 W from 0.14 to 0.6 m/s, so **faster is cheaper per metre**: 0.40 Wh/m at 0.14 m/s → 0.10 Wh/m at 0.6 m/s |
| **AI prediction models (T17)** | ✅ v1 + v2, 12 Nov | Trained on real logs only, tested by leaving one whole session out. Best: a **hybrid** (T14 table when the robot is still + **Random Forest** when moving). Energy to walk back: **0.69 Wh error**, vs 3.01 Wh for a simple 0.10 Wh/m rule (which underestimates by 72 %). Time remaining: 93 % of predictions within 10 % ([summary](results/t17/T17_SUMMARY.md)) |
| **Lie-down drift test** | ✅ 4 Nov | When the robot lies down it slides about 9 cm. Standing still first cuts the backward slide to 2.7 cm, but about 8 cm to the left remains ([report](results/2026-11-04_drift_report.md)) |
| **Docking tolerance (simulation)** | ✅ v2, 26 Nov | MuJoCo with Unitree's A2 model and the real lying joint angles from the robot. The real pad showed the two plates sit **front and back** under the belly, so the window is **±4 cm forward/back and ±11 cm sideways** (`dock_tolerance_study_v2.py`). The first version ([report](docking_sim/DOCKING_TOLERANCE_2026-11-12.md)) assumed side-by-side plates |
| **Docking simulator + reinforcement learning** | ✅ v1, 16–18 Nov | The robot starts about 1 m from the pad and must walk on and lie down with the electrodes on the plates. Motion noise and lie-down drift are fitted from real logs. **Rule-based controller vs PPO** (RL, trained for 10 min on a laptop CPU), 1,000 attempts each: **88.2 % in 12.5 s vs 88.0 % in 10.3 s** (same success, RL about 18 % faster) |
| Closed-loop slow move | 🟡 First test 18 Nov | Heading held within 1°, but at slow forward speed the robot crabs to the left (about 25°); a line-hold correction cut the side drift to about 4 cm |
| **First charge on the real pad** | ✅ 23 Nov | Placed with the remote and laid down: **charging starts in under 1 s**, about 260 W, packs up to 40 °C ([results](results/real_pad_2026-11-26/REAL_PAD_RESULTS.md)) |
| **Real-pad tolerance test** | ✅ 26 Nov | **8 of 9 lie-downs charged**, −4.8 to +5.2 cm forward/back, up to 11.8 cm sideways, matching the simulation. The robot slides back about 2.2 cm when lying, so it aims about 2 cm forward ([results](results/real_pad_2026-11-26/REAL_PAD_RESULTS.md)) |
| **Robot-house docking simulation** | ✅ 23 Nov | An open-front house over the pad with **4 ArUco markers**, seen by the front camera: line up, walk straight in, stop, lie down, check charging, retry. **300 of 300 runs charged within 3 tries** (97 % first try) ([guide](docking_sim/house/README.md)) |
| **Docking simulator with the robot house (T20)** | ✅ **1–2 Dec** | Simulation only. The fast simulator now uses the real plate layout (v2), the **camera/marker position** (errors from 4,509 rendered camera views), solid **house walls**, the pre-dock start and docking-mode speed inside. T20 checks passed: lie-down slide in the sim within 0.5 cm of the real pad, about 1.2 million episodes/h. **Rule-based: 98.4 %** in the most realistic world (camera + house + 1 cm pad error); full camera simulator 99.3 % first try (300 runs). Finding: the best aim depends on approach speed. PPO smoke tests learn only with a lucky seed, so T22 needs a curriculum and several seeds ([results](docking_sim/T20_RESULTS_2026-12-02.md)) |
| **Aim point, PPO with a curriculum, G4 comparison (T21/T22)** | ✅ **3 Dec** | Simulation only. **Best aim depends on speed:** +0.5 cm at 0.10 m/s, **+2 cm** in the house at 0.05 m/s (matches the 2 cm used on the real pad). **PPO with a curriculum** (start near the pad, move back as it improves) learns in about 1 min where plain PPO scored 0 %. **G4, 5 seeds × 1,000 tests:** realistic world rules **98.4 %** vs PPO 96.6 ± 1.4 % (PPO 25 wall touches in 5,000, rules 0); no camera 90.3 vs 90.1 ± 0.8 % (tie); one marker hidden 0.9 vs 85.0 ± 6.8 %, but with a two-line **blind mode** (correct odometry when no camera fix) the rules reach **91.1 %**. Both fail if the odometry error is 4–5 % off, so the house needs ≥ 2 markers in view all the way in. Rules stay the main controller; PPO is about 2 s faster ([results](docking_sim/T21_T22_G4_RESULTS_2026-12-03.md)) |
| **Camera calibration + real marker check** | 🟡 25–26 Nov | Front camera calibrated with a printed ChArUco board; with 4 markers on a wall it measured distance within about 1 cm and sideways to about ±2.7 cm. To redo with the robot standing |
| Pre-dock navigation | 🟡 First runs 26 Nov | With the navigation teammate's system: relocalisation in about 5 s every time; stops 17–33 cm from the pre-dock spot (target ≤ 20 cm) |
| Temperature logger | ✅ 23 Nov | Packs, 12 leg motors and the robot computer every 10 s; packs ≤ 40 °C while charging |
| Return decision, "decision-only" demo | ⏳ Planned | Decides when to return; does not walk the robot yet |

### Energy numbers (both packs together, real robot)

| Robot state | Power |
|---|---|
| Lying, nothing extra running | about 93 W |
| Standing still | about 120 W |
| Walking (0.14–0.6 m/s) | about 200 W |
| Standing up | short peaks up to about 350 W |
| Charging on the pad (into the packs) | about 260–300 W, tapering above about 96 % |
| + LiDAR driver | about +7 W |
| + LiDAR navigation stack (driver + position tracking + obstacle detection) | about +17 to +23 W |
| + battery logger on PC2 | about +3 W |

Rough runtime on a full pack (907 Wh): lying about **10 h**, walking about **4.5 h**.

---

## 3. What's in this repository

```
battery/       battery logger, power report, energy model (T14), AI models (T17), live power display
docking_sim/   MuJoCo docking: tolerance study (v1 + v2), Gymnasium docking environment, rule-based baseline, PPO training
  house/       robot-house docking simulation with the front camera and ArUco markers
docking_markers/  printable ArUco markers + calibration board, camera calibration, marker pose check
lidar/         LiDAR obstacle detection, safety perimeter, set-up checks, live maps
teleop/        Wi-Fi teleop window with camera, LiDAR brake, link-loss guard; closed-loop slow move
recorder/      all-sensor recorder: 12 leg motors, IMUs, motion state, UWB, camera snapshots
drift/         lie-down / turning drift test tools
results/       write-ups and figures: drift test, T14 energy model, T17 AI models, real-pad results
docs/          obstacle-detection guide
```

| File | What it does |
|---|---|
| `battery/battery_logger.py` | Records both battery packs and the robot's state 10 times a second to CSV, adds up energy, labels each row (lying / standing / walking / turning / charging), checks for gaps |
| `battery/power_report.py` | Average power per activity or per time block from a log, with an optional plot |
| `battery/fake_bms_publisher.py` | A pretend robot for laptop tests |
| `battery/t14_energy_model.py` | **T14 energy model**: power per activity, base load, sensor add-ons, walking power vs speed, Wh per metre, leave-one-session-out check |
| `battery/t17_ml_models.py` | **T17 AI models**: lookup-table baseline vs linear model, Random Forest, gradient boosting and the hybrid; predicts return energy and remaining time |
| `battery/live_power_display.py` | Live window: power, battery %, activity, direction and speed (read-only; `--demo` for fake data) |
| `battery/temp_logger.py` | Read-only temperature logger: both packs, 12 leg motors, robot computer, every 10 s, with a max / rise-per-hour summary |
| `docking_sim/dock_tolerance_study.py`, `dock_sim_common.py` | Lies the A2 model down on the pad at 6,975 positions and angles, checks electrode contact |
| `docking_sim/fit_motion_params.py` → `sim_params.json` | Fits the simulator's motion noise and drift from real logs |
| `docking_sim/dock_env.py` | The docking environment (Gymnasium): 8 inputs (position and angle to the pad, speed, time), 4 actions (forward, sideways, turn, lie down). Options (2 Dec): `pose="aruco"` (marker position, 9th input = markers seen), `house=True` (walls, pre-dock start, ≤ 0.05 m/s inside), `pad_err`, `tol="v1"/"v2"`; (3 Dec) `hide` (covered markers), training-only `start_scale`, `stop_bonus`, test-only `odom_scale` |
| `docking_sim/check_real_pad.py`, `docking_sim/check_house_env.py` | Simulator vs the 26 Nov real-pad trials; checks of walls, docking-mode speed and camera wobble |
| `docking_sim/run_baseline.py` | Rule-based docking controller, 1,000 test attempts |
| `docking_sim/train_ppo_curriculum.py`, `docking_sim/run_g4.py` | PPO with a curriculum and a one-off "stop near the pad" hint (training only); `run_g4.py` runs 5 seeds × 3 worlds and builds `results/t22/G4_SUMMARY.md` |
| `docking_sim/t21_aim_sweep.py` | Rule-based forward aim 0–3 cm, plain vs house world → `results/t21/` |
| `docking_sim/t22_blind_mode.py` | Rule-based blind mode vs PPO with a covered marker, and with a wrong odometry error (`odom_scale`) → `results/t22/BLIND_MODE.md` |
| `docking_sim/train_ppo_smoke.py`, `train_ppo_snapshots.py` | PPO training (Stable-Baselines3, small 2 × 64 neural network, CPU only) |
| `docking_sim/spot_check_physics.py` | Checks the fast lookup against full physics lie-downs |
| `docking_sim/dock_tolerance_study_v2.py` | Tolerance study with the real plate layout (plates front and back); results in `results/v2_plates_front_back/` |
| `docking_sim/house/` | Robot-house simulation: scene (pad, house, 4 markers, A2 front camera), marker → pose (`aruco_pose.py`, no MuJoCo inside so it can run on the robot), full docking sequence with retries, camera coverage map. See its README |
| `docking_markers/` | `make_markers.py` (A4 PDFs: ArUco IDs 20–23, 150 mm, and a ChArUco board; print at 100 %), `calibrate_camera.py`, `marker_check.py` (distance, sideways offset and yaw from wall markers in real photos) |
| `docking_sim/results/` | Tolerance map, baseline and PPO results, the trained PPO policy (`ppo_smoke_tape.zip`), learning curve |
| `teleop/a2_teleop_wifi_gui.py` + `a2_teleop_server.py` | Teleop window and robot-side server (speed caps, LiDAR brake, link-loss guard, light video for 4G) |
| `teleop/slow_move_closed.py` | Closed-loop slow move: heading hold, line hold, turn by measured angle, LiDAR stop |
| `lidar/obstacle_sectors.py` | Finds the nearest obstacle in each direction from both LiDARs and checks the safety perimeter |
| `recorder/sensor_recorder.py` | Records every body sensor, same clock as the battery logger. Read-only |
| `drift/` | Reads the robot's LiDAR-based position before and after a lie-down and builds the results table |

**Data:** the raw robot logs are kept in the team's private repository, so scripts that rebuild results from logs (T14, T17, `fit_motion_params.py`) need that data. The docking simulator itself runs without it, using `sim_params.json` and `results/tolerance_grid.json`. The A2 robot model comes from Unitree's `unitree_ros` repository (set `A2_DESCRIPTION` to its `robots/a2_description` folder).

---

## 4. Safety features

The LiDAR safety layer runs on the robot (PC2), so a laptop or Wi-Fi problem cannot make the robot run away. It can only **slow or stop** motion, never add any.

| Situation | What happens |
|---|---|
| Object 0.45 → 0.25 m in front | Forward speed slowed |
| Object ≤ 0.25 m in front | Forward blocked; turning and reversing still work |
| Object inside the safety perimeter | Only motions **toward** the object are blocked |
| No LiDAR data | All motion frozen |
| Connection problem over 1.6 s | Robot stops and an alarm plays; after 5 min it lies down |

Every robot test has a spotter holding the remote as the emergency stop.

---

## 5. How to run

**Platform:** Ubuntu 22.04, ROS 2 Humble, CycloneDDS, Python 3.10. Robot messages from Unitree's `unitree_ros2`.

**Battery logger, laptop test without the robot:**

```bash
python3 battery/fake_bms_publisher.py
```

```bash
python3 battery/battery_logger.py
```

**Docking simulator** (laptop, CPU only; `pip install mujoco gymnasium stable-baselines3`):

```bash
python3 docking_sim/run_baseline.py
```

```bash
python3 docking_sim/train_ppo_smoke.py --minutes 10
```

**Teleop dry run** (sends no motion):

```bash
python3 teleop/a2_teleop_wifi_gui.py --dry-run
```

---

## 6. Plan

| When | Work |
|---|---|
| Week 11 (to 27 Nov) | ✅ First charge on the real pad; ✅ real tolerance 8/9; ✅ robot-house simulation; Logbook 4 and final project outline |
| Break (30 Nov 2026 – 11 Jan 2027) | Laptop only: ✅ simulator with the robot house and markers (T20, 2 Dec), ✅ rule-based baseline and aim point (T21, 3 Dec), ✅ RL docking policy with a curriculum + G4 comparison (T22, 3 Dec, simulation), optional RL agent for the return decision vs the 25 % rule |
| Part B (from 12 Jan 2027) | Build the robot house, calibrate the camera standing, marker-based docking on the real pad; full mission → return → dock → resume; test campaigns; report and viva (about late April, date to be confirmed) |

---

## 7. References

- Unitree A2 SDK Development Guide: https://support.unitree.com/home/en/A2_SDK_Development_Guide
- Unitree Contact Charging Board: https://support.unitree.com/home/en/A2_SDK_Development_Guide/a2_charge_pad
- Unitree ROS 2 messages: https://github.com/unitreerobotics/unitree_ros2
- Unitree A2 robot description (MJCF): https://github.com/unitreerobotics/unitree_ros
- Hesai LiDAR ROS 2 driver: https://github.com/HesaiTechnology/HesaiLidar_ROS_2.0
- MuJoCo: https://mujoco.org
- OpenCV ArUco / ChArUco: https://docs.opencv.org/4.x/d5/dae/tutorial_aruco_detection.html
- Stable-Baselines3: https://github.com/DLR-RM/stable-baselines3
- Gymnasium: https://gymnasium.farama.org
- Three.js (bundled in `lidar/web/`, MIT licence): https://threejs.org
