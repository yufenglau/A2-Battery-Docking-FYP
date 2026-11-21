# Docking tolerance study v1 (MuJoCo, 12 Nov 2026)

**Question:** when the robot lies down on the Contact Charging Board, how far off can it be and still make electrical contact?
**Files:**
- `dock_tolerance_study.py`, `dock_sim_common.py` (scripts)
- `results/` (`tolerance_map.png`, `summary.json`, `tolerance_grid.json`)
- `lying_pose_2026-11-12.json` (real joint angles)

## Inputs

| Input | Value | Source |
|---|---|---|
| Robot model | Unitree's A2 MJCF, 40.1 kg | `unitree_ros/robots/a2_description/a2.xml` |
| Lying joint angles | hips ±0.43–0.49 rad (**legs splayed out ~26°**), thighs 1.23 front / 1.33 rear, calves −2.69 to −2.71 | **Read from the real robot, 12 Nov** (`/lowstate`, 3 s, still) |
| Pad | 457 × 330 × 21.5 mm, plates 119.4 × 259.4 mm, centres 147 mm apart | Unitree drawing |
| Lie-down drift | 2 Nov tape (4 trials), 4 Nov FAST-LIO "stand then lie" (11 trials) | My drift tests |

**Assumptions (not yet known):**
- Two electrodes under the belly, centred, 147 mm apart left/right.
- Plates run along the robot's length.
- Contact margin 10 mm. "Touching" means within 3 mm.
- Fine-positioning error before lying: 2 cm / 1° SD.

## Findings

1. **With the real lying pose, the belly rests on the floor and the legs land outside the pad.** The calves touch at about ±0.24 m sideways and ±0.26 m fore/aft. The pad reaches only ±0.165 m and ±0.229 m. So the legs don't lift the body off the pad, and the body stayed level (< 0.1°) in all 6,975 trials. My 10 Nov guessed pose (body hanging 12 mm above the pad) was wrong. **Checked on the real robot (12 Nov):** a sheet of paper would not slide under the lying body, so the body does touch the floor.
2. **Tolerance (all twists 0–15°):**

   | Direction | Tolerance |
   |---|---|
   | Forward/back | **±11 cm** (±10 cm at 10–15° twist) |
   | **Sideways** | **±4.5 cm**: the bottleneck |
   | Twist | Up to 15° makes little difference, because the electrodes are near the body centre |

   Sideways is limited by the plate width (119 mm) minus the contact margin.
3. **Chance of contact using real drift** (Monte Carlo, 4,000 tries):

   | Drift data | Aim at pad centre | Aim corrected for mean drift |
   |---|---|---|
   | 2 Nov tape (mean 2.6 cm back, 1.5 cm left) | **88 %** | **92 %** |
   | 4 Nov FAST-LIO (mean 2.6 cm back, **6.8 cm left**, 3.5° twist) | 28 % | 74 % |

   Outline target (T24): contact in ≥ 8 of 10 trials (80 %).
4. **The open question is sideways drift.** Tape says about 1.5 cm left. FAST-LIO says about 7 cm left. On 2 Nov, FAST-LIO disagreed with tape sideways by about 6.5 cm, so the FAST-LIO value may be partly a measurement error. With tape-level drift, the 80 % target is reachable. With FAST-LIO-level drift, it's reachable only with aim correction, and only barely.

## What this means for docking (T24)
- Line up **sideways** precisely: within about ±2 cm before lying down. Fore/aft can be looser (±5 cm).
- Correct the aim for the mean drift: stop about 2.6 cm forward of the target, and to the right by the measured sideways drift.
- Use **plumb line + tape** for the drift trials at the 14 Nov gym session (already in the plan, block 6), to settle the sideways question.

## Limits
- Electrode position and plate orientation are **assumed**. Check them: photograph the robot's belly, and the pad when it arrives. The tolerance numbers change with them.
- The legs are held stiff at the lying angles. On the real robot the motors may be soft when lying.
- Rigid contact only. Pad springs, contact force and resistance aren't modelled. The electrical side needs the real pad.
- The drift samples are small: 4 and 11 trials.

## How to run

Laptop only. Python packages from `battery/requirements-analysis.txt`, plus Unitree's `unitree_ros` repository for the A2 model (`export A2_DESCRIPTION=<path>/unitree_ros/robots/a2_description` if it isn't in the default place):

```bash
python3 docking_sim/dock_tolerance_study.py
```

It takes about 1 minute on 20 cores and writes `docking_sim/results/`. The drift data comes from `data/drift/`.
