# Lie-down drift test: FAST-LIO reading (`a2snap`)

Read-only. Never moves the robot. Needs the navigation teammate's FAST-LIO stack running on PC2 (FAST-LIO container `a2_lio`).

| Step | You do | Type |
|---|---|---|
| 1 | Robot standing still over the taped box, hands off | `a2snap S5` |
| 2 | Plumb S5F / S5R | |
| 3 | Lie down, wait until still, hands off | `a2snap L5` → prints trial 5 drift |
| 4 | Plumb L5F / L5R, measure with tape, compare | |

`a2snap list` shows all of today's trials (`a2snap list 2026-11-02` for another day).

- Same signs as the tape: **back = +**, **robot's left = +**, in the standing robot's heading.
- Front point = FAST-LIO's point = front LiDAR (front dome). Rear = 0.62 m behind it (rear dome).
- Uses the cable (`a2-pc2`) if plugged in, otherwise Tailscale (`a2-pc2-ts`).
- Warnings: **FAST-LIO LOST** (no result; restart it with the robot lying still), **few readings** or **wobble** (caution only; take it again if someone touched the robot).
- 2 Nov 2026 finding: FAST-LIO is not reliable while lying (trial 3: 6.5 cm off sideways vs tape; trial 4: lost). Tape stays the main measurement.
- 4 Nov 2026: FAST-LIO-only session (21 trials). With a restart every 2 trials it did not get lost; standing-still repeatability 0.3 cm. See below.

Files: `a2snap.py` (laptop), `odom_snap.py` (runs inside the container, averages /Odometry over 2 s), `data/odom_snaps_<date>.jsonl`.
Shortcut in `~/.bashrc` (backup `~/.bashrc.bak_a2snap_20261102`).

## FAST-LIO-only method (4 Nov 2026)

Quality checks on every trial:
- Standing height should read **36–40 cm**, lying height about **0 (±3 cm)**. If it creeps (it did by +3 to +9 cm after 15–20 min), FAST-LIO is drifting.
- **Restart FAST-LIO every 2 trials** with the robot lying still: `a2lio restart`.
- `wobbled` warning → take the reading again (a repeated label keeps the newest).
- **Do-nothing trial** once per session: standing still, `a2snap S0`, wait 1 min without touching, `a2snap L0` → FAST-LIO's own noise (4 Nov: 0.3 cm).

Two ways of lying down (robot `mode` from the recorder's `sport.csv`: 1 lying, 2 stand, 3 walking mode; inferred from the data):

| Group | Steps | Mode at `a2snap S` |
|---|---|---|
| A | position with the RC sticks → `a2snap S` → lie down straight away (robot goes 3 → 2 → 1 in ~2 s) | 3 |
| B | position with the RC sticks → lie down → stand up again (no sticks) → wait ≥ 10 s → `a2snap S` → lie down | 2 |

Results table + plot (adds the robot's own leg-odometry movement and the mode at S from the recorder):

```bash
python3 drift_results.py data/odom_snaps_2026-11-04.jsonl --sport <session>/sport.csv ... --group A=6,10 --group B=17,18 --out results.csv --plot drift.png
```

Turning test: robot standing, `a2snap S30` → 10 × 180° turns on the spot by RC, no corrections → `a2snap L30` (ignore the height warning; the "twist" is mostly how the operator stopped the last turn).
