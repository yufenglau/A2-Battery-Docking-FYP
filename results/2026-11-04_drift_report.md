# Lie-down and turning drift, 4 Nov 2026

**Why:** for docking, the A2 has to lie down so that the two electrodes under its body land on the Contact Charging Board's plates. This test measures how far the robot moves *while* it lies down, and how far it moves when it turns on the spot.

**Where / how:** school lab, robot on a taped 457 × 330 mm box (the pad's size), operator with the RC, no autonomous walking. Position from the navigation teammate's FAST-LIO (`/Odometry`, front-LiDAR point), read with `drift/a2snap.py` (2-s averages) before and after each lie-down. The robot's own leg odometry and mode came from `recorder/sensor_recorder.py` running on PC2.

## Method

| Group | Steps | Robot mode when measured |
|---|---|---|
| **A** | position with the RC sticks → measure → lie down straight away | 3 (walking mode). Lie-down = walking → stand → lie in ~2 s |
| **B** | position with the RC sticks → lie down → stand up again → wait ≥ 10 s → measure → lie down | 2 (stand). Lie-down = stand → lie only |
| Control | standing still, measure twice 1 min apart, don't touch | 2 |

Mode numbers (1 lying, 2 stand, 3 walking mode) are read from the data, not from Unitree's documentation.

Quality checks: standing height 36–40 cm and lying height about 0 (±3 cm) in every reading; FAST-LIO restarted every 2 trials with the robot lying still (its height crept +3 to +9 cm after 15–20 min); readings that wobbled > 3 cm were repeated.

## Results

![drift per trial](drift_2026-11-04.png)

Centre of the body (mean of the front and rear LiDAR dome points); back = +, robot's left = +, in the standing robot's heading.

| Group | n | Back cm | Left cm | Total cm | Range | Twist | Leg odometry moved |
|---|---|---|---|---|---|---|---|
| Control | 1 | 0.3 | −0.1 | **0.3** | | 0.0° | 0.0 cm |
| **A** (trials 6, 10–15) | 7 | **6.9** (sd 2.1) | 6.0 (sd 2.2) | **9.5** (sd 2.0) | 7.5–12.7 | 4.0° (sd 4.0) | **4.0 cm** |
| **B** (trials 17–23) | 7 | **2.7** (sd 1.5) | 8.1 (sd 2.5) | **8.7** (sd 2.1) | 5.4–11.6 | 3.2° (sd 0.9) | **1.8 cm** |
| Stood ~60 s first (5, 7–9) | 4 | 2.3 | 4.4 | 5.5 | 2.3–8.7 | 4.0° | 1.9 cm |

A vs B, Welch t-test: back **p = 0.001**; left p = 0.12; total p = 0.52.

**Turning on the spot** (standing, 10 × 180° by RC, no corrections; one trial each):

| Trial | Moved | Front/back | Sideways |
|---|---|---|---|
| 30, left turns | 13.8 cm | 5.8 back | 12.6 left |
| 31, right turns | 19.9 cm | 7.2 forward | 18.6 left |

All per-trial numbers: `drift_results_2026-11-04.csv` (made with `drift/drift_results.py`). Raw readings are in the team repository. Robot mode and leg odometry: the sensor recordings (in the team repository).

## What it shows

1. **Letting the robot settle in stand before lying down cuts the backward drift from about 7 cm to about 3 cm.** The leg odometry agrees (feet moved 4.0 → 1.8 cm), so the extra backward movement in Group A comes from the quick walking → stand switch.
2. **The leftward drift (about 6–8 cm) happens either way**, so it comes from the lie-down movement itself.
3. **The robot also moves left when it turns, in both directions.** Robot bias or floor slope: not separated yet.
4. **Docking consequence** (plate sizes from Unitree's drawing, not yet checked on the real pad): a contact aimed at the middle of its plate has about ±6 cm sideways and ±13 cm front/back. Back drift fits; **left drift is at or over the sideways limit** → stop, stand, wait, then lie down, aiming about 8 cm right and 3 cm forward; the remaining spread (sd ≈ 2.5 cm) fits.

## Limits

- **FAST-LIO only.** Standing-still repeatability is 0.3 cm, but its accuracy *through* the lie-down was not checked against an independent measurement today. On 2 Nov, against tape, it was 6.5 cm off sideways in one trial.
- Leg odometry reads 1–6 cm less than FAST-LIO in every trial (it cannot see feet slipping).
- 2 Nov tape trials (4 trials, mean 2.6 back / 1.5 left) were smaller; different day, method and handling.
- 7 trials per group; turning n = 1 per direction; one floor area.

## Next

- Same tests with the robot facing the opposite way (robot bias vs floor slope).
- One tape cross-check under Group B.
- Repeat on the real pad when it arrives.
