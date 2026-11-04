#!/usr/bin/env python3
"""a2snap: read FAST-LIO's position for the lie-down drift test (READ-ONLY, never moves the robot).

    a2snap S5      robot standing still, hands off  -> saves the standing position for trial 5
    a2snap L5      robot lying still, hands off     -> saves the lying position, then prints trial 5's drift
    a2snap list    all trials of today (or: a2snap list 2026-11-02)
    a2snap help

How it works: SSH to PC2 (cable `a2-pc2` if reachable, else Tailscale `a2-pc2-ts`), run odom_snap.py inside
the navigation teammate's FAST-LIO container (a2_lio), which averages /Odometry over 2 s. /Odometry is the pose of the front
LiDAR's IMU (REP-103: x forward, y left), i.e. the front dome; the rear dome is 0.62 m behind it.
Drift is given like the tape: back = +, robot's left = +, in the STANDING robot's heading.

Needs the navigation teammate's FAST-LIO stack running (bash ~/s2/kit/pc2_up.sh on PC2). Data: ~/unitree_a2/drift/data/odom_snaps_<date>.jsonl
"""
import json
import math
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
REAR_OFFSET_M = -0.62          # rear LiDAR centre, along body x from the front LiDAR
MIN_MSGS = 15                  # 2 s at 10 Hz = ~20; fewer means FAST-LIO is struggling
MAX_SPREAD_M = 0.03            # x wobble within the 2 s window
LOST_M = 50.0                  # a position this far from the origin = FAST-LIO lost (indoor test)
REMOTE = ('docker exec -i a2_lio bash -c '
          '"source /opt/a2_ws/install/setup.bash 2>/dev/null; python3 - 2.0"')


def today():
    return time.strftime("%Y-%m-%d")


def data_file(date=None):
    os.makedirs(DATA, exist_ok=True)
    return os.path.join(DATA, f"odom_snaps_{date or today()}.jsonl")


def pick_host():
    ok = subprocess.run(["ping", "-c", "1", "-W", "1", "192.168.123.162"],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
    return "a2-pc2" if ok else "a2-pc2-ts"


def read_odom():
    host = pick_host()
    with open(os.path.join(HERE, "odom_snap.py")) as f:
        r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", host, REMOTE],
                           stdin=f, capture_output=True, text=True, timeout=40)
    lines = [ln for ln in r.stdout.splitlines() if ln.strip().startswith("{")]
    if not lines:
        err = (r.stderr.strip().splitlines() or ["no output"])[-1]
        if "No such container" in r.stderr or "is not running" in r.stderr:
            err = "FAST-LIO container a2_lio is not running. Start the FAST-LIO stack: ssh a2-pc2 'bash ~/s2/kit/pc2_up.sh'"
        sys.exit(f"!! could not read FAST-LIO via {host}: {err}")
    return host, json.loads(lines[-1])


def rot(q, v):
    w, x, y, z = q
    vx, vy, vz = v
    tx, ty, tz = 2 * (y * vz - z * vy), 2 * (z * vx - x * vz), 2 * (x * vy - y * vx)
    return (vx + w * tx + y * tz - z * ty, vy + w * ty + z * tx - x * tz, vz + w * tz + x * ty - y * tx)


def load(date=None):
    snaps = {}
    path = data_file(date)
    if os.path.exists(path):
        for line in open(path):
            d = json.loads(line)
            snaps[d["label"]] = d          # a repeated label keeps the newest reading
    return snaps


def drift(S, L):
    ys = math.radians(S["yaw_deg"])
    fwd, left = (math.cos(ys), math.sin(ys)), (-math.sin(ys), math.cos(ys))
    res = {}
    for name, off in (("front", (0.0, 0.0, 0.0)), ("rear", (REAR_OFFSET_M, 0.0, 0.0))):
        ps = [S[k] + d for k, d in zip("xyz", rot(S["q"], off))]
        pl = [L[k] + d for k, d in zip("xyz", rot(L["q"], off))]
        dx, dy = pl[0] - ps[0], pl[1] - ps[1]
        res[name] = (-100 * (dx * fwd[0] + dy * fwd[1]), 100 * (dx * left[0] + dy * left[1]))
    cb = (res["front"][0] + res["rear"][0]) / 2
    cl = (res["front"][1] + res["rear"][1]) / 2
    return res, cb, cl, L["yaw_deg"] - S["yaw_deg"], 100 * (L["z"] - S["z"])


def lr(v):
    return f"{abs(v):.1f} {'left' if v >= 0 else 'right'}"


def fb(v):
    return f"{abs(v):.1f} {'back' if v >= 0 else 'forward'}"


def print_trial(t, S, L):
    res, cb, cl, dyaw, dz = drift(S, L)
    print(f"trial {t}:  front {fb(res['front'][0])}, {lr(res['front'][1])}   "
          f"rear {fb(res['rear'][0])}, {lr(res['rear'][1])}   (cm)")
    print(f"          centre {fb(cb)}, {lr(cl)} = {math.hypot(cb, cl):.1f} cm   twist {dyaw:+.1f} deg   "
          f"height change {dz:+.0f} cm")
    if not -45 <= dz <= -25:
        print("          !! height change is not the usual -30..-40 cm: check the robot really stood/lay, or FAST-LIO is off")


def check(s):
    """Returns (hard, soft): hard = no usable reading (no data / FAST-LIO lost); soft = caution only."""
    hard, soft = [], []
    if not s.get("ok"):
        return [s.get("err", "no data")], soft
    if math.hypot(s["x"], s["y"]) > LOST_M or abs(s["z"]) > LOST_M:
        hard.append(f"FAST-LIO looks LOST (position {s['x']:.0f}, {s['y']:.0f}, {s['z']:.0f} m). "
                    "Restart it with the robot lying still: ssh a2-pc2 'docker rm -f a2_lio; sleep 3; bash ~/s2/kit/pc2_up.sh'")
    if s["n"] < MIN_MSGS:
        soft.append(f"only {s['n']} readings in 2 s (normal ~20): FAST-LIO is struggling")
    if s["x_spread_m"] > MAX_SPREAD_M:
        soft.append(f"position wobbled {100 * s['x_spread_m']:.1f} cm during the 2 s (lying normally wobbles 1.5-3 cm): "
                    "if the robot was moving or touched, take it again")
    return hard, soft


def cmd_list(date=None):
    snaps = load(date)
    trials = sorted({k[1:] for k in snaps if k[:1] in "SL" and k[1:].isdigit()}, key=int)
    done = [t for t in trials if "S" + t in snaps and "L" + t in snaps]
    if not done:
        print(f"no complete trials in {data_file(date)}")
    for t in done:
        S, L = snaps["S" + t]["snap"], snaps["L" + t]["snap"]
        if check(S)[0] or check(L)[0]:
            print(f"trial {t}:  (no result: FAST-LIO was lost in S{t} or L{t})")
            continue
        print_trial(t, S, L)
        if check(S)[1] or check(L)[1]:
            print("          (caution: a reading wobbled or had few readings)")


def main():
    a = sys.argv[1:]
    if not a or a[0] in ("help", "-h", "--help"):
        print(__doc__)
        return
    if a[0] == "list":
        cmd_list(a[1] if len(a) > 1 else None)
        return
    label = a[0]
    host, s = read_odom()
    rec = {"label": label, "laptop": time.strftime("%H:%M:%S"), "host": host, "snap": s}
    with open(data_file(), "a") as f:
        f.write(json.dumps(rec) + "\n")
    if s.get("ok"):
        print(f"{label} saved {rec['laptop']} via {host}: x {s['x']:+.3f}  y {s['y']:+.3f}  z {s['z']:+.3f} m  "
              f"yaw {s['yaw_deg']:+.1f} deg  ({s['n']} readings)")
    hard, soft = check(s)
    for w in hard + soft:
        print("!! " + w)
    if label[:1] == "L" and label[1:].isdigit():
        snaps = load()
        S = snaps.get("S" + label[1:])
        if not S:
            print(f"(no S{label[1:]} reading yet, so no drift result)")
        elif hard or check(S["snap"])[0]:
            print(f"(no drift result: FAST-LIO was lost in S{label[1:]} or {label})")
        else:
            print_trial(label[1:], S["snap"], s)
    elif label[:1] == "S" and not hard:
        print("OK, plumb now. Then lie down, wait until still, hands off, and run:  a2snap L" + label[1:])


if __name__ == "__main__":
    main()
