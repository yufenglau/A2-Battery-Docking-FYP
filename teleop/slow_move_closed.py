#!/usr/bin/env python3
"""
CLOSED-LOOP slow-move test for the A2 (runs ON PC2; the laptop link is not needed while it runs).

Why: the open-loop test (scripted_slow_move.py, 18 Nov) drifted 12 deg right in 45 s and turned only
135 deg for a timed "180", so it headed for the wall. This version uses feedback:
  - HEADING HOLD: keeps the heading it had at the start of each straight segment (IMU yaw from
    rt/lf/sportmodestate) by adding a small turn command (wz = K * heading error, capped).
  - TURN BY ANGLE: turns until the measured yaw has changed by 180 deg (not by time).
  - DISTANCE BY ODOMETRY: each move ends after a set distance (leg odometry) or a time cap.
  - OBSTACLE STOP (LiDAR): reads obstacle_sectors.py packets on UDP 127.0.0.1:9600
    {"ok", "front", "left", "right"}. Moving forward and front < STOP_M, or sideways towards a side
    closer than STOP_M -> stop and end the plan (lie down). No fresh LiDAR packet -> it does not move.
    (--no-lidar turns this off; then the spotter is the only obstacle check.)
  - LINE HOLD (v2, 18 Nov): the real robot slid ~0.45 m LEFT per metre forward with its heading held,
    so straight moves also command a small sideways correction back to the start line.
  - ANY side closer than 0.30 m while moving or turning -> stop. Before starting, every side must be
    at least 0.50 m clear (v1 started against the wall).
  - Stale robot state (> 0.5 s) -> stop and end.
  - Ctrl+C / pkill -INT -> StopMove, lie down. SSH dropping does NOT stop it (plan is short and bounded).

Every 0.1 s it logs commanded vs measured (vx, vy, wz, yaw, x, y) to slow_closed_<time>.csv, the data the
docking simulator needs (real speed at crawl commands, heading drift, turn rate).

Hallway (10.47 x 3.48 m): start at one END, centred across the width, FACING ALONG the hallway.
Max 3 m from the start line; max 0.8 m sideways from the centre line.

Run on PC2 (needs a terminal for the "go" prompt):
    cd ~/a2_wireless && PYTHONPATH=~/a2_wireless python3 -u slow_move_closed.py --dry-run   # fake robot
    cd ~/a2_wireless && PYTHONPATH=~/a2_wireless python3 -u slow_move_closed.py             # real
"""
import argparse
import json
import math
import os
import signal
import socket
import threading
import time

VX_MAX, VY_MAX, WZ_MAX = 0.10, 0.08, 0.20
RATE_HZ = 20
K_HEAD = 1.0                    # 1/s: turn command per rad of heading error (straight segments)
WZ_HOLD_MAX = 0.10              # rad/s: max correction while going straight
TURN_TOL = math.radians(4)      # stop turning within 4 deg of the target
STOP_M = 0.45                   # m: obstacle closer than this in the direction of travel -> stop
SIDE_STOP_M = 0.30              # m: ANY side closer than this while moving -> stop (side-slip into a wall)
START_CLEAR_M = 0.50            # m: all sides must be at least this clear before the plan starts
K_LINE = 1.0                    # 1/s: sideways command per m of drift off the start line (move_x)
VY_LINE_MAX = 0.06              # m/s: max line-hold sideways command
K_LINE_X = 1.0                  # 1/s: forward/back command per m of drift along the line (move_y)
VX_LINE_MAX = 0.06              # m/s
STATE_STALE = 0.5               # s
LIDAR_STALE = 0.5               # s

# kind, name, value, speed, time cap (s)
#   move_x: forward distance (m) at speed (m/s), heading hold
#   move_y: sideways distance (m, + = left) at speed, heading hold
#   turn:   angle (deg, + = left) at speed (rad/s)
#   still:  seconds
PLAN = [
    ("still",  "settle",          0,    0,    10),
    ("move_x", "F1_fwd_0.10",     3.0,  0.10, 100),
    ("still",  "still",           0,    0,    10),
    ("turn",   "T1_left_180",     180,  0.20, 30),
    ("still",  "still",           0,    0,    10),
    ("move_x", "F2_fwd_0.10",     3.0,  0.10, 100),
    ("still",  "still",           0,    0,    10),
    ("turn",   "T2_left_180",     180,  0.20, 30),
    ("still",  "still",           0,    0,    10),
    ("move_y", "S1_left_0.08",    0.8,  0.08, 30),
    ("still",  "still",           0,    0,    10),
    ("move_y", "S2_right_0.08",  -1.6,  0.08, 50),
    ("still",  "still",           0,    0,    10),
    ("move_y", "S3_left_0.08",    0.8,  0.08, 30),
    ("still",  "still",           0,    0,    10),
    ("move_x", "F3_fwd_0.05",     1.5,  0.05, 60),
    ("still",  "still",           0,    0,    10),
    ("turn",   "T3_left_180",     180,  0.20, 30),
    ("still",  "still",           0,    0,    10),
    ("move_x", "F4_fwd_0.05",     1.5,  0.05, 60),
    ("still",  "still",           0,    0,    10),
]

STOP = threading.Event()
LOG_F = None


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    if LOG_F:
        LOG_F.write(line + "\n"); LOG_F.flush()
    try:
        print(line, flush=True)
    except OSError:
        pass


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def clip(v, m):
    return max(-m, min(m, v))


# ------------------------------------------------------------------ robot state + LiDAR
class State:
    """Latest robot pose from rt/lf/sportmodestate (or the fake robot)."""
    def __init__(self):
        self.lock = threading.Lock()
        self.t = 0.0
        self.yaw = self.x = self.y = 0.0
        self.vx = self.vy = self.wz = 0.0

    def set(self, yaw, x, y, vx, vy, wz):
        with self.lock:
            self.t, self.yaw, self.x, self.y, self.vx, self.vy, self.wz = time.time(), yaw, x, y, vx, vy, wz

    def get(self):
        with self.lock:
            return self.t, self.yaw, self.x, self.y, self.vx, self.vy, self.wz


class Lidar:
    def __init__(self, enabled, port=9600):
        self.enabled, self.t, self.msg = enabled, 0.0, {}
        if enabled:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.bind(("127.0.0.1", port))
            self.sock.settimeout(0.2)
            threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while not STOP.is_set():
            try:
                data, _ = self.sock.recvfrom(65536)
                self.msg, self.t = json.loads(data.decode()), time.time()
            except (socket.timeout, ValueError):
                pass

    def blocked(self, vx, vy):
        """Reason string if moving (vx, vy) is not allowed, else ''."""
        if not self.enabled:
            return ""
        if time.time() - self.t > LIDAR_STALE or not self.msg.get("ok", False):
            return "no fresh LiDAR data"
        m = self.msg
        near = min(m.get("front", 9), m.get("left", 9), m.get("right", 9))
        if near < SIDE_STOP_M:
            return f"too close: front {m.get('front')} left {m.get('left')} right {m.get('right')} m"
        if vx > 0 and m.get("front", 9) < STOP_M:
            return f"obstacle ahead {m['front']:.2f} m"
        if vy > 0 and m.get("left", 9) < STOP_M:
            return f"obstacle left {m['left']:.2f} m"
        if vy < 0 and m.get("right", 9) < STOP_M:
            return f"obstacle right {m['right']:.2f} m"
        return ""


class FakeRobot:
    """Dry run: simple robot with today's measured quirks (half speed, right drift, 75 % turn rate)."""
    def __init__(self, state):
        self.state, self.cmd = state, (0.0, 0.0, 0.0)
        self.yaw = self.x = self.y = 0.0
        self.v = [0.0, 0.0, 0.0]
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        dt = 0.02
        while not STOP.is_set():
            vx, vy, wz = self.cmd
            tgt = (0.45 * vx, 0.45 * vy + 0.45 * 0.45 * vx,      # real robot 18 Nov: slides ~0.45 m left per m
                   0.75 * wz - (math.radians(0.27) if abs(vx) + abs(vy) > 0 else 0))
            self.v = [v + (t - v) * (1 - math.exp(-dt / 0.4)) for v, t in zip(self.v, tgt)]
            c, s = math.cos(self.yaw), math.sin(self.yaw)
            self.x += (c * self.v[0] - s * self.v[1]) * dt * SPEEDUP
            self.y += (s * self.v[0] + c * self.v[1]) * dt * SPEEDUP
            self.yaw = wrap(self.yaw + self.v[2] * dt * SPEEDUP)
            self.state.set(self.yaw, self.x, self.y, self.v[0], self.v[1], self.v[2])
            time.sleep(dt)

    def Move(self, vx, vy, wz):
        self.cmd = (vx, vy, wz); return 0

    def StopMove(self):
        self.cmd = (0.0, 0.0, 0.0); return 0

    def __getattr__(self, name):
        def f(*a):
            log(f"[dry-run] {name}{a if a else '()'}"); return 0
        return f


SPEEDUP = 1.0


# ------------------------------------------------------------------ main
def main():
    global LOG_F, SPEEDUP
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="fake robot with today's drift, 10x faster, no SDK")
    ap.add_argument("--no-lidar", action="store_true", help="no LiDAR obstacle stop (spotter only)")
    ap.add_argument("--iface", default="eth0")
    a = ap.parse_args()

    for kind, name, val, sp, cap in PLAN:
        assert sp <= max(VX_MAX, VY_MAX, WZ_MAX) + 1e-9, name
        if kind == "move_x":
            assert 0 < sp <= VX_MAX + 1e-9 and 0 < val <= 3.0, name
        if kind == "move_y":
            assert 0 < sp <= VY_MAX + 1e-9 and abs(val) <= 1.6, name
        if kind == "turn":
            assert 0 < sp <= WZ_MAX + 1e-9, name

    here = os.path.dirname(os.path.abspath(__file__))
    stamp = time.strftime("%Y%m%d_%H%M%S") + ("_dry" if a.dry_run else "")
    LOG_F = open(os.path.join(here, f"slow_closed_{stamp}.log"), "w")
    data = open(os.path.join(here, f"slow_closed_{stamp}.csv"), "w")
    data.write("t_unix,time_pc2,segment,cmd_vx,cmd_vy,cmd_wz,yaw_deg,x,y,meas_vx,meas_vy,meas_wz,lidar_front,lidar_left,lidar_right\n")

    signal.signal(signal.SIGINT, lambda *_: STOP.set())
    signal.signal(signal.SIGTERM, lambda *_: STOP.set())
    signal.signal(signal.SIGHUP, signal.SIG_IGN)

    state = State()
    lidar = Lidar(enabled=not a.no_lidar and not a.dry_run)
    if a.dry_run:
        SPEEDUP = 10.0
        sport = FakeRobot(state)
    else:
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
        from unitree_sdk2py.a2.sport.sport_client import SportClient
        ChannelFactoryInitialize(0, a.iface)

        def on_state(m):
            w, x, y, z = m.imu_state.quaternion          # w-first on our robot (battery_logger)
            yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            state.set(yaw, m.position[0], m.position[1], m.velocity[0], m.velocity[1], m.imu_state.gyroscope[2])

        sub = ChannelSubscriber("rt/lf/sportmodestate", SportModeState_)
        sub.Init(on_state, 10)
        sport = SportClient()
        sport.SetTimeout(5.0)
        sport.Init()

    log(f"Closed-loop slow-move test{' (DRY RUN, fake robot 10x)' if a.dry_run else ''}"
        f" | LiDAR stop {'OFF' if lidar.enabled is False else 'ON'} at {STOP_M} m")
    for kind, name, val, sp, cap in PLAN:
        if kind != "still":
            log(f"   {name:15s} {kind:6s} {val:+5.1f} {'deg' if kind == 'turn' else 'm'} at {sp:.2f}")
    t_wait = time.time()
    while time.time() - state.get()[0] > STATE_STALE and time.time() - t_wait < 5:
        time.sleep(0.1)
    if time.time() - state.get()[0] > STATE_STALE:
        log("No robot state on rt/lf/sportmodestate. Nothing was sent."); return
    if lidar.enabled:
        t_wait = time.time()
        while lidar.blocked(0, 0) and time.time() - t_wait < 3:
            time.sleep(0.1)
        if lidar.blocked(0, 0):
            log("No LiDAR packets on UDP 9600 (start obstacle_sectors.py / a2lio start, or use --no-lidar). Nothing was sent.")
            return
        m = lidar.msg
        log(f"LiDAR OK: front {m.get('front')} left {m.get('left')} right {m.get('right')}")
        if min(m.get("front", 9), m.get("left", 9), m.get("right", 9)) < START_CLEAR_M:
            log(f"Too close to something (need >= {START_CLEAR_M} m on every side). Move the robot to the "
                f"middle of the hallway. Nothing was sent."); return
    if not a.dry_run:
        try:
            ans = input("Spotter has the remote, hallway clear, robot at the start line? Type 'go': ")
        except EOFError:
            ans = ""
        if ans.strip().lower() != "go":
            log("Not 'go'. Nothing was sent."); return

    period = 1.0 / RATE_HZ / SPEEDUP
    stood = False
    last_row = 0.0

    def row(seg, cmd):
        nonlocal last_row
        if time.time() - last_row < 0.1 / SPEEDUP:
            return
        last_row = time.time()
        t, yaw, x, y, vx, vy, wz = state.get()
        m = lidar.msg if lidar.enabled else {}
        data.write(f"{time.time():.2f},{time.strftime('%H:%M:%S')},{seg},{cmd[0]:.3f},{cmd[1]:.3f},{cmd[2]:.3f},"
                   f"{math.degrees(yaw):.2f},{x:.3f},{y:.3f},{vx:.3f},{vy:.3f},{wz:.3f},"
                   f"{m.get('front', '')},{m.get('left', '')},{m.get('right', '')}\n")

    def check():
        if time.time() - state.get()[0] > STATE_STALE:
            log("Robot state stale. Stopping."); STOP.set()
        return not STOP.is_set()

    try:
        log("Standing up ...")
        stood = True
        code = sport.StandUp()
        if code == 0:
            time.sleep(3.0 / SPEEDUP)
            code = sport.BalanceStand()
        if code != 0:
            log(f"Stand failed (code {code})."); return
        sport.SetTimeout(1.0)
        fails = 0
        for kind, name, val, sp, cap in PLAN:
            if STOP.is_set():
                break
            t0 = time.time()
            _, yaw0, x0, y0, *_ = state.get()
            log(f"-> {name}")
            result = "time cap"
            if kind == "still":
                sport.StopMove()
                while check() and time.time() - t0 < cap / SPEEDUP:
                    row(name, (0, 0, 0)); time.sleep(period)
                continue
            target = yaw0                                          # heading to hold on straight moves
            turned, prev_yaw = 0.0, yaw0                           # turns: angle actually turned so far
            while check() and time.time() - t0 < cap / SPEEDUP:
                _, yaw, x, y, *_ = state.get()
                turned += wrap(yaw - prev_yaw); prev_yaw = yaw
                err = wrap(target - yaw)
                c, s = math.cos(yaw0), math.sin(yaw0)
                fwd = c * (x - x0) + s * (y - y0)                   # progress in the segment's start frame
                side = -s * (x - x0) + c * (y - y0)
                if kind == "turn":
                    left = math.radians(val) - turned
                    if abs(left) < TURN_TOL:
                        result = f"reached (turned {math.degrees(turned):+.0f} deg)"; break
                    cmd = (0.0, 0.0, math.copysign(sp, left))
                    why = lidar.blocked(0.0, 0.0)
                    if why:
                        sport.StopMove()
                        log(f"LiDAR STOP while turning: {why}. Ending the plan."); STOP.set(); break
                else:
                    done = fwd >= val if kind == "move_x" else (side >= val if val > 0 else side <= val)
                    if done:
                        result = f"reached (fwd {fwd:+.2f} m, side {side:+.2f} m)"; break
                    if kind == "move_x":      # forward + hold the start line (cancel side-slip)
                        vx, vy = sp, clip(-K_LINE * side, VY_LINE_MAX)
                    else:                     # sideways + hold position along the line
                        vx, vy = clip(-K_LINE_X * fwd, VX_LINE_MAX), math.copysign(sp, val)
                    cmd = (vx, vy, clip(K_HEAD * err, WZ_HOLD_MAX))
                    why = lidar.blocked(vx, vy)
                    if why:
                        sport.StopMove()
                        log(f"LiDAR STOP: {why}. Ending the plan."); STOP.set(); break
                code = sport.Move(*cmd)
                fails = 0 if code == 0 else fails + 1
                if fails >= 3:
                    log(f"Move failed 3x (code {code}). Stopping."); STOP.set(); break
                row(name, cmd)
                time.sleep(period)
            sport.StopMove()
            _, yaw, x, y, *_ = state.get()
            log(f"   {name}: {result} | heading change {math.degrees(wrap(yaw - yaw0)):+.1f} deg | "
                f"moved {math.hypot(x - x0, y - y0):.2f} m in {(time.time() - t0) * SPEEDUP:.0f} s")
        log("Stopped early." if STOP.is_set() else "Plan finished.")
    finally:
        try:
            sport.SetTimeout(5.0)
            sport.StopMove()
            if stood:
                time.sleep(1.0 / SPEEDUP)
                log("Lying down (StandDown).")
                sport.StandDown()
        finally:
            STOP.set()
            data.close()
            log(f"Data saved: {data.name}")


if __name__ == "__main__":
    main()
