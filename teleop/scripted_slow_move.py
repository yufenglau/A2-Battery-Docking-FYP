#!/usr/bin/env python3
"""
Scripted SLOW-MOVE test for the A2 (runs ON PC2, no laptop link needed while it runs).

Purpose: measure how the real robot moves at DOCKING speeds (<= 0.10 m/s forward, 0.08 m/s
sideways, 0.20 rad/s turning), to replace the extrapolated numbers in the docking simulator
(docking_sim/sim_params.json came from walks at >= 0.13 m/s). Run the battery logger at the same
time; it records odometry, speed and gyro at 10 Hz. This script writes the start/end time of every
segment to ~/a2_wireless/slow_move_segments_<time>.csv (PC2 clock, same as the logger).

Hallway plan (10.47 x 3.48 m): start at one END, CENTRED across the width, FACING ALONG the hallway.
Max distance from the start line ~5.2 m; max sideways offset 0.8 m from the centre line.

SAFETY
  - Spotter with the remote, hallway clear (2 m around the robot). The remote overrides at any time.
  - Hard caps in this script: |vx| <= 0.10 m/s, |vy| <= 0.08 m/s, |wz| <= 0.20 rad/s.
  - Ctrl+C (or `pkill -INT -f scripted_slow_move` from another terminal) -> StopMove, then lie down.
  - If the SSH link drops, the script KEEPS GOING to the end of the plan (it is short and bounded),
    then stops and lies down. The spotter's remote is the emergency stop.
  - 3 failed Move calls in a row -> StopMove + lie down.
  - No LiDAR brake: the path must be clear.

Run on PC2 (needs a terminal for the "go" prompt):
    cd ~/a2_wireless && PYTHONPATH=~/a2_wireless python3 -u scripted_slow_move.py --dry-run
    cd ~/a2_wireless && PYTHONPATH=~/a2_wireless python3 -u scripted_slow_move.py
"""
import argparse
import os
import signal
import sys
import time

VX_MAX, VY_MAX, WZ_MAX = 0.10, 0.08, 0.20
RATE_HZ = 20                    # Move commands per second while moving (like the teleop server)
TURN_180_S = 3.14159 / 0.20     # 15.7 s at 0.20 rad/s (time-based; a few degrees short is fine)

# (name, vx m/s, vy m/s (+ = left), wz rad/s (+ = left), seconds)
PLAN = [
    ("settle",          0.00,  0.00, 0.00, 10),
    ("F1_fwd_0.10",     0.10,  0.00, 0.00, 50),     # ~5 m
    ("still",           0.00,  0.00, 0.00, 10),
    ("T1_turn_left",    0.00,  0.00, 0.20, TURN_180_S),
    ("still",           0.00,  0.00, 0.00, 10),
    ("F2_fwd_0.10",     0.10,  0.00, 0.00, 50),     # ~5 m back
    ("still",           0.00,  0.00, 0.00, 10),
    ("T2_turn_left",    0.00,  0.00, 0.20, TURN_180_S),
    ("still",           0.00,  0.00, 0.00, 10),
    ("S1_left_0.08",    0.00,  0.08, 0.00, 10),     # 0.8 m left of centre
    ("still",           0.00,  0.00, 0.00, 10),
    ("S2_right_0.08",   0.00, -0.08, 0.00, 20),     # 1.6 m right (ends 0.8 m right of centre)
    ("still",           0.00,  0.00, 0.00, 10),
    ("S3_left_0.08",    0.00,  0.08, 0.00, 10),     # back to the centre
    ("still",           0.00,  0.00, 0.00, 10),
    ("F3_fwd_0.05",     0.05,  0.00, 0.00, 40),     # ~2 m at half speed
    ("still",           0.00,  0.00, 0.00, 10),
    ("T3_turn_left",    0.00,  0.00, 0.20, TURN_180_S),
    ("still",           0.00,  0.00, 0.00, 10),
    ("F4_fwd_0.05",     0.05,  0.00, 0.00, 40),     # ~2 m back
    ("still",           0.00,  0.00, 0.00, 10),
]

STOP = False
LOG_F = None


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    if LOG_F:
        LOG_F.write(line + "\n"); LOG_F.flush()
    try:
        print(line, flush=True)
    except OSError:              # SSH gone: keep running, the file log still works
        pass


def on_stop(*_):
    global STOP
    STOP = True


class DrySport:
    def __getattr__(self, name):
        def f(*a):
            if name != "Move":
                log(f"[dry-run] would send {name}{a if a else '()'}")
            return 0
        return f


def main():
    global LOG_F
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="no robot commands; runs the plan 50x faster")
    ap.add_argument("--iface", default="eth0")
    a = ap.parse_args()

    for name, vx, vy, wz, sec in PLAN:     # hard caps, checked before anything moves
        assert abs(vx) <= VX_MAX + 1e-9 and abs(vy) <= VY_MAX + 1e-9 and abs(wz) <= WZ_MAX + 1e-9, name
    total = sum(p[4] for p in PLAN)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    here = os.path.dirname(os.path.abspath(__file__))
    LOG_F = open(os.path.join(here, f"slow_move_{stamp}.log"), "w")
    seg_path = os.path.join(here, f"slow_move_segments_{stamp}{'_dry' if a.dry_run else ''}.csv")

    log(f"Slow-move test: {len(PLAN)} segments, {total / 60:.1f} min" + (" (DRY RUN)" if a.dry_run else ""))
    for name, vx, vy, wz, sec in PLAN:
        if name != "still":
            log(f"   {name:15s} vx {vx:+.2f}  vy {vy:+.2f}  wz {wz:+.2f}  {sec:5.1f} s")

    signal.signal(signal.SIGINT, on_stop)
    signal.signal(signal.SIGTERM, on_stop)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)       # SSH dropping must NOT leave the robot mid-command

    if a.dry_run:
        sport, scale = DrySport(), 0.02
    else:
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize
        from unitree_sdk2py.a2.sport.sport_client import SportClient
        ChannelFactoryInitialize(0, a.iface)
        sport = SportClient()
        sport.SetTimeout(5.0)
        sport.Init()
        state = {}
        code = sport.GetState(state)
        log(f"Robot state: {state.get('fsm_name', '?') if code == 0 else f'GetState failed ({code})'}")
        scale = 1.0
        try:
            ans = input("Spotter has the remote, hallway clear, robot at the start line? Type 'go': ")
        except EOFError:
            ans = ""
        if ans.strip().lower() != "go":
            log("Not 'go'. Nothing was sent.")
            return

    stood = False
    seg = open(seg_path, "w")
    seg.write("segment,vx,vy,wz,start_pc2,end_pc2,start_unix,end_unix\n")
    try:
        log("Standing up ...")
        stood = True
        code = sport.StandUp()
        if code == 0:
            time.sleep(3.0 * scale)
            code = sport.BalanceStand()
        if code != 0:
            log(f"Stand failed (code {code}). Lying down.")
            return
        sport.SetTimeout(1.0)
        for name, vx, vy, wz, sec in PLAN:
            if STOP:
                break
            t0 = time.time()
            log(f"-> {name} ({sec:.0f} s)")
            fails, moving = 0, (vx, vy, wz) != (0, 0, 0)
            if not moving:
                sport.StopMove()
            while not STOP and time.time() - t0 < sec * scale:
                if moving:
                    code = sport.Move(vx, vy, wz)
                    fails = 0 if code == 0 else fails + 1
                    if fails >= 3:
                        log(f"Move failed 3x (code {code}). Stopping.")
                        on_stop()
                        break
                time.sleep(1.0 / RATE_HZ * scale)
            if moving:
                sport.StopMove()
            t1 = time.time()
            seg.write(f"{name},{vx},{vy},{wz},{time.strftime('%H:%M:%S', time.localtime(t0))},"
                      f"{time.strftime('%H:%M:%S', time.localtime(t1))},{t0:.2f},{t1:.2f}\n")
            seg.flush()
        log("Stopped by Ctrl+C / pkill." if STOP else "Plan finished.")
    finally:
        try:
            sport.SetTimeout(5.0)
            sport.StopMove()
            if stood:
                time.sleep(1.0 * scale)
                log("Lying down (StandDown).")
                sport.StandDown()
        finally:
            seg.close()
            log(f"Segments saved: {seg_path}")


if __name__ == "__main__":
    main()
