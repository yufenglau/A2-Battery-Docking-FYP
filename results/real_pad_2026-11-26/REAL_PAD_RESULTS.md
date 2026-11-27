# Real Contact Charging Board: first charges and tolerance test (23 and 26 Nov 2026)

## First charge (23 Nov)

The robot was placed on the pad with the remote and laid down.

- **Charging started less than 1 s after lying down.** The pad only switches on after its electrode handshake, so this also confirms the electrodes touch.
- About **260 W into the packs** until about 96 %, then tapering (64 → 99 % in about 2 h).
- Battery packs peaked at **40 °C**, leg motors stayed below 40 °C.
- The LiDAR position tracking (FAST-LIO) lost itself while the robot lay on the pad, so the final alignment cannot rely on it alone.

## Tolerance test (26 Nov)

Nine lie-downs at measured offsets from the plate centre (tape measure; + = away from the wall / robot's right).

![Real pad trials](fig_pad_trials_2026-11-26.png)

| Trial | Forward/back (cm) | Sideways (cm) | Charging |
|---|---|---|---|
| 3 | −7.2 | −0.1 | **no** |
| 5 | −4.8 | −4.1 | yes |
| 4 | −2.8 | +0.9 | yes |
| 1 | −1.8 | +4.4 | yes |
| 9 | −1.2 | +11.8 | yes |
| 2 | −0.8 | +3.4 | yes |
| 8 | −0.6 | +7.2 | yes |
| 6 | +4.0 | −3.1 | yes |
| 10 | +5.2 | −0.1 | yes |

- **8 of 9 charged**, from −4.8 to +5.2 cm forward/back and up to 11.8 cm sideways. The only miss was −7.2 cm.
- This matches the updated simulation (`docking_sim/dock_tolerance_study_v2.py`): with the plates front and back under the belly, the window is about **±4 cm forward/back and ±11 cm sideways**. The first simulation (12 Nov) had assumed the plates side by side and got the two directions swapped.
- The robot **slides back about 2.2 cm** while lying down (0.5–5 cm, 8 trials), so the controller should aim about 2 cm forward of the plate centre.
- Charging power 280–300 W.

## What this means

Forward/back accuracy of a few centimetres is the hard part, and the measured lie-down slide uses about half of the window. The plan is a small open-front **robot house** over the pad with ArUco markers seen by the front camera (`docking_sim/house/`, `docking_markers/`). In simulation this docked 300 of 300 times within three tries.
