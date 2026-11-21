# T14 Energy characterisation + baseline power model (12 Nov 2026)

**Data:** 7 robot sessions (19 Oct – 4 Nov 2026), 16.6 h, 1849 Wh. Logged at 10 Hz by `battery_logger.py`.
**Tool:** `battery/t14_energy_model.py`. Full tables are in `T14_RESULTS.md`, raw numbers in `t14_results.json`, figures are `fig1`–`fig3`.

## 1. The model in one line

Battery power = **hotel load** + **posture** + **locomotion** + **PC2 add-ons**

| Part | Watts | What it is | Evidence |
|---|---|---|---|
| Hotel load | **93** (87–98 by day) | Robot switched on and lying. Computers, motor drivers and sensors only | 6 sessions, 396 min |
| Posture (standing up) | **+27** (14–41) | Motors holding the body up | 4 sessions, same-day pairs |
| Locomotion (walking at ~0.5 m/s) | **+80** (41–117) | Legs moving | 3 sessions |
| LiDAR driver only | **+8** | Hesai driver on PC2 | 22 Oct block test |
| Full LiDAR stack (driver + FAST-LIO + sectors) | **+17 to +23** | Mostly FAST-LIO computing on PC2 | 31 Oct, 2 Nov |

Typical totals: lying 93 W, standing 118 W (132 W with stack), walking 201 W (222 W with stack).

## 2. Cost of moving

| Speed | Wh per metre | Cost of transport (37 kg) |
|---|---|---|
| 0.13 m/s (stack on) | 0.49 | 4.8 |
| 0.19 m/s (stack on, autonomous slow) | 0.33 | 3.2 |
| 0.30 m/s (stack on) | 0.20 | 2.0 |
| 0.50 m/s (stack on) | 0.14 | 1.4 |
| 0.52–0.57 m/s (stack off, RC) | **0.10–0.11** | **1.0–1.1** |

**Main finding:** between 0.1 and 0.6 m/s, power rises only a little with speed (about 220 → 275 W). So **walking faster is cheaper per metre**. The fixed cost (hotel + posture + stack, about 130 W) is paid every second, however slowly the robot moves. Slow autonomous walking costs about **3× more per metre** than normal RC walking.

Cost of transport = P / (m·g·v). It has no units: lower means more efficient. Net CoT removes the standing cost first.

## 3. Does the model work? (leave one session out)

For each session, I built the model from the *other* sessions only, then predicted that session's energy from its activity minutes.
**Mean error 3.6 %, worst 7.1 %** (7 sessions). This is good enough for a first return-to-dock energy budget.

## 4. Battery numbers

- **About 8.6–9.2 Wh per 1 % SoC** in most sessions, which matches the 907 Wh pack. 22 Oct (56 → 30 %) gave only 7.9 Wh/%: the SoC reading may not be linear at lower charge. Check this with the controlled low-battery test.
- Runtime from full to 15 %: lying ~8.3 h, standing with stack ~5.8 h, walking with stack ~3.5 h.

## 5. Limits (be honest about these in the report)

1. **Little walking data:** 13 min stack off and 19 min stack on. The stack-off data only covers 0.45–0.65 m/s. The straight-line fit P = a + b·v is weak (R² 0.01–0.20), so use the speed-bin table, not the fit.
2. Speed comes from **leg odometry**, which read 5–10 % short on 31 Oct. Wh/m is therefore slightly too high.
3. **Mass not measured.** Sellers list 37 kg, one cites the manual as 42 kg. Both are in `T14_RESULTS.md`.
4. Standing power varies by day (107–133 W). Other programs on PC2 (sensor_recorder, logger, ~3 W) and battery voltage both affect it.
5. Turning has only 3 min of data, and the 2 Nov block included some side-stepping.
6. No charging data and no data below 26 % SoC.

## 6. What the 14 Nov gym session should add

- Stack-off walking at **0.3 / 0.5 / 0.8 / 1.0 m/s**, 2–3 min each, on a measured straight line (fills the speed curve).
- 3 full minutes of standing with the stack off (cleaner posture number).
- Turning on the spot, 3 min, without walking.
- If time allows, a controlled discharge to about 15 % (checks Wh per % at low SoC).
