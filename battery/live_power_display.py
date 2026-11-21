#!/usr/bin/env python3
"""
Live battery power display for demo videos (laptop, read-only).

Shows, updated 5x a second:
  * battery power now (both packs, V x I, same maths as battery_logger.py)
  * what the robot is doing, with direction: walking forward/backward,
    stepping left/right, turning left/right (or lying / standing)
  * its speed (m/s) and turn rate (deg/s)
  * what the T14 energy model expects for that activity
  * time left at this power, down to the 15 % reserve
  * a scrolling 2-minute graph of power (and speed) with the T14 reference lines

How direction is worked out (checked on real logs, 12 Nov 2026):
  * forward/backward and left/right = the change in the robot's position over
    0.5 s, turned into the robot's own frame with its heading. On 31 Oct, the
    walking direction matched the heading within 2 deg (614 one-second windows,
    all headings).
  * turning left/right = IMU gyro z: positive = heading increasing = LEFT
    (100 % of 326 turning samples, 2 Nov).

It only SUBSCRIBES to topics. It never sends anything to the robot.

Run (laptop, cable to the robot):
    a2ros
    python3 ~/unitree_a2/battery/live_power_display.py
Options: --window 120 (seconds shown), --flip-current (if the sign is ever wrong),
         --demo (fake data, no robot: for testing / rehearsing the video).
"""
import argparse
import math
import os
import random
import threading
import time
from collections import deque

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# T14 v1 (12 Nov 2026, 7 sessions, nothing extra running on PC2)
T14_W = {"lying": 93, "standing": 118, "turning": 197, "walking": 201}
WH_PER_PCT = 9.0          # measured, T14
RESERVE_PCT = 15
MOVE_V = 0.05             # m/s: below this the robot is not translating (same as the logger)
TURN_W = 0.10             # rad/s: below this it is not turning (same as the logger)
VEL_WINDOW = 0.5          # s of position history used for the body-frame velocity
COLOURS = {"lying": "#2a6f97", "standing": "#6a994e", "turning": "#e9a23b",
           "walking": "#e76f51", "charging": "#2a9d8f", "-": "#999999"}


class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.packs = [None, None]       # (volts, amps, soc)
        self.mode, self.gyro, self.speed_norm = None, 0.0, 0.0
        self.pos, self.yaw = None, 0.0  # (x, y) odometry, heading (rad)
        self.poses = deque()            # (t, x, y, yaw)
        self.t0 = time.monotonic()
        self.hist = deque()             # dict per 0.1 s sample
        self.energy_wh = 0.0
        self.last_t = None


def label_activity(mode, speed, turn_rate, current_a):
    # same rule as battery_logger.py
    if current_a is not None and current_a > 0.5:
        return "charging"
    if mode == 1:
        return "lying"
    if speed > MOVE_V:
        return "walking"
    if abs(turn_rate) > TURN_W:
        return "turning"
    return "standing"


def body_velocity(poses):
    """Forward and left speed (m/s) in the robot's own frame from 0.5 s of odometry."""
    if len(poses) < 2:
        return 0.0, 0.0
    t1, x1, y1, yaw1 = poses[-1]
    t0, x0, y0, yaw0 = poses[0]
    dt = t1 - t0
    if dt < 0.2:
        return 0.0, 0.0
    vx, vy = (x1 - x0) / dt, (y1 - y0) / dt
    yaw = math.atan2(math.sin(yaw0) + math.sin(yaw1), math.cos(yaw0) + math.cos(yaw1))
    fwd = math.cos(yaw) * vx + math.sin(yaw) * vy
    left = -math.sin(yaw) * vx + math.cos(yaw) * vy
    return fwd, left


def describe(act, fwd, left, gyro):
    """e.g. 'WALKING FORWARD', 'TURNING LEFT', 'WALKING BACKWARD + TURNING RIGHT'."""
    if act in ("lying", "charging", "-"):
        return act.upper()
    parts = []
    if abs(fwd) >= MOVE_V and abs(fwd) >= abs(left):
        parts.append("WALKING FORWARD" if fwd > 0 else "WALKING BACKWARD")
    elif abs(left) >= MOVE_V:
        parts.append("STEPPING LEFT" if left > 0 else "STEPPING RIGHT")
    if abs(gyro) > TURN_W:
        parts.append("TURNING LEFT" if gyro > 0 else "TURNING RIGHT")
    return " + ".join(parts) if parts else "STANDING"


def sample(st, window):
    """Called at 10 Hz: combine the newest pack + body messages into one sample."""
    with st.lock:
        if None in st.packs:
            return
        now = time.monotonic() - st.t0
        watts = sum(-v * a for v, a, _ in st.packs)
        act = "-" if st.mode is None else label_activity(st.mode, st.speed_norm, st.gyro,
                                                         sum(a for _, a, _ in st.packs))
        if st.pos is not None:
            st.poses.append((now, st.pos[0], st.pos[1], st.yaw))
        while st.poses and st.poses[0][0] < now - VEL_WINDOW:
            st.poses.popleft()
        fwd, left = (0.0, 0.0) if act == "lying" else body_velocity(st.poses)
        if st.last_t is not None:
            st.energy_wh += watts * (now - st.last_t) / 3600
        st.last_t = now
        st.hist.append({"t": now, "w": watts, "act": act, "fwd": fwd, "left": left,
                        "gyro": 0.0 if act == "lying" else st.gyro,
                        "speed": math.hypot(fwd, left)})
        while st.hist and st.hist[0]["t"] < now - window - 5:
            st.hist.popleft()


def ros_thread(st, sign):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from unitree_go.msg import SportModeState
    from unitree_hg.msg import BmsState

    rclpy.init()
    node = Node("a2_live_power_display")

    def on_bms(i):
        def cb(m):
            with st.lock:
                st.packs[i] = (m.bmsvoltage[0] / 1000.0, sign * m.current / 1000.0, m.soc)
        return cb

    def on_sport(m):
        w, x, y, z = m.imu_state.quaternion            # w-first on our robot
        with st.lock:
            st.mode = m.mode
            st.speed_norm = math.hypot(m.velocity[0], m.velocity[1])
            st.gyro = m.imu_state.gyroscope[2]
            st.pos = (m.position[0], m.position[1])
            st.yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    node.create_subscription(BmsState, "/lf/bmsstate", on_bms(0), qos_profile_sensor_data)
    node.create_subscription(BmsState, "/lf/secondary_bmsstate", on_bms(1), qos_profile_sensor_data)
    node.create_subscription(SportModeState, "/lf/sportmodestate", on_sport, qos_profile_sensor_data)
    rclpy.spin(node)


def demo_thread(st):
    """Fake robot, 10 s per phase: lie, stand, forward, turn left, backward, turn right."""
    phases = [("lie", 92, 0, 0, 0), ("stand", 118, 0, 0, 0), ("fwd", 205, 0.5, 0, 0),
              ("left", 190, 0, 0, 0.5), ("back", 200, -0.3, 0, 0), ("right", 190, 0, 0, -0.5)]
    t0 = time.monotonic(); x = y = yaw = 0.0; last = t0
    while True:
        now = time.monotonic(); dt = now - last; last = now
        name, base, vf, vl, wz = phases[int((now - t0) // 10) % len(phases)]
        yaw += wz * dt
        x += (math.cos(yaw) * vf - math.sin(yaw) * vl) * dt
        y += (math.sin(yaw) * vf + math.cos(yaw) * vl) * dt
        w = base + random.gauss(0, 4 if base < 150 else 20)
        with st.lock:
            st.packs = [(57.0, -w / 2 / 57.0, 84), (57.0, -w / 2 / 57.0, 84)]
            st.mode = 1 if name == "lie" else 3
            st.speed_norm = abs(vf) + abs(vl)
            st.gyro = wz
            st.pos = (x, y); st.yaw = yaw
        time.sleep(0.05)


def fmt_hm(hours):
    if hours is None or hours <= 0 or hours > 99:
        return "--"
    total_min = int(round(hours * 60))          # round once, so 2 h 59.6 min -> 3 h 00 min (not "2 h 60 min")
    return f"{total_min // 60} h {total_min % 60:02d} min"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=float, default=120.0)
    ap.add_argument("--flip-current", action="store_true")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--snapshot", help="test: save one frame to this PNG after --after s, then exit")
    ap.add_argument("--after", type=float, default=10.0)
    a = ap.parse_args()
    if a.snapshot:
        matplotlib.use("Agg")

    st = State()
    threading.Thread(target=demo_thread if a.demo else ros_thread,
                     args=(st,) if a.demo else (st, -1 if a.flip_current else 1), daemon=True).start()

    def sampler():
        while True:
            sample(st, a.window)
            time.sleep(0.1)
    threading.Thread(target=sampler, daemon=True).start()

    matplotlib.rcParams["toolbar"] = "None"
    fig = plt.figure(figsize=(12.8, 7.2), facecolor="white")
    try:
        fig.canvas.manager.set_window_title("A2 live battery power")
    except Exception:
        pass
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.55], hspace=0.38, wspace=0.15,
                          left=0.06, right=0.93, top=0.92, bottom=0.08)
    fig.suptitle("Unitree A2 PRO: live battery power" + ("  [DEMO DATA]" if a.demo else ""),
                 fontsize=18, fontweight="bold")

    cards = []
    for i, title in enumerate(("Battery power now", "Robot is", "Speed", "Time left at this power")):
        cax = fig.add_subplot(gs[0, i]); cax.axis("off")
        cax.text(0.5, 0.95, title, ha="center", va="top", fontsize=13, color="#555", transform=cax.transAxes)
        big = cax.text(0.5, 0.55, "--", ha="center", va="center", fontsize=34, fontweight="bold",
                       transform=cax.transAxes)
        small = cax.text(0.5, 0.13, "", ha="center", va="center", fontsize=11, color="#444",
                         transform=cax.transAxes)
        cards.append((big, small))

    ax = fig.add_subplot(gs[1, :])
    ax2 = ax.twinx()
    line, = ax.plot([], [], color="#222", lw=1.6, label="power (W)")
    sline, = ax2.plot([], [], color="#7b2cbf", lw=1.2, alpha=0.8, label="speed (m/s)")
    for act in ("lying", "standing", "walking"):
        ax.axhline(T14_W[act], color=COLOURS[act], ls="--", lw=1)
        ax.text(0.005, T14_W[act] + 3, f"{act} {T14_W[act]} W", transform=ax.get_yaxis_transform(),
                fontsize=10, color=COLOURS[act], va="bottom")
    ax.set_xlim(-a.window, 0); ax.set_ylim(0, 350); ax2.set_ylim(0, 1.5)
    ax.set_xlabel("seconds ago"); ax.set_ylabel("Power (W)")
    ax2.set_ylabel("Speed (m/s)", color="#7b2cbf"); ax2.tick_params(axis="y", colors="#7b2cbf")
    ax.set_title("Dashed lines = what the energy model (T14) expects  |  purple = speed", fontsize=11, color="#555")
    ax.grid(alpha=0.3)
    shade = []

    def update(_):
        with st.lock:
            hist = list(st.hist)
            packs = list(st.packs)
            used = st.energy_wh
        if not hist:
            cards[0][0].set_text("waiting"); cards[0][1].set_text("no battery data yet")
            return
        h = hist[-1]; now = h["t"]
        r1 = [x["w"] for x in hist if x["t"] >= now - 1.0]
        p_now = sum(r1) / len(r1)
        r30 = [x["w"] for x in hist if x["t"] >= now - 30.0]
        p30 = sum(r30) / len(r30)
        soc = sum(p[2] for p in packs) / 2
        act = h["act"]
        text = describe(act, h["fwd"], h["left"], h["gyro"])

        cards[0][0].set_text(f"{p_now:.0f} W")
        cards[0][1].set_text(f"30-s avg {p30:.0f} W | used {used:.1f} Wh")
        cards[1][0].set_text(text.replace(" + ", "\n+ "))
        cards[1][0].set_fontsize(30 if len(text) <= 9 else (18 if " + " not in text else 15))
        cards[1][0].set_color(COLOURS.get(act, "#222"))
        exp = T14_W.get(act)
        cards[1][1].set_text(f"model expects ~{exp} W" if exp else "")
        cards[2][0].set_text(f"{h['speed']:.2f} m/s")
        cards[2][1].set_text(f"fwd {h['fwd']:+.2f}  left {h['left']:+.2f} m/s\n"
                             f"turn {math.degrees(h['gyro']):+.0f} deg/s (+ = left)")
        hours = (soc - RESERVE_PCT) * WH_PER_PCT / p30 if p30 > 5 else None
        cards[3][0].set_text(fmt_hm(hours))
        cards[3][1].set_text(f"battery {packs[0][2]} / {packs[1][2]} %\n(to {RESERVE_PCT} % reserve)")

        xs = [x["t"] - now for x in hist]
        ys = [x["w"] for x in hist]
        line.set_data(xs, ys)
        sline.set_data(xs, [x["speed"] for x in hist])
        top = max(350, max(ys) * 1.1)
        if ax.get_ylim()[1] != top:
            ax.set_ylim(0, top)
        for s in shade:
            s.remove()
        shade.clear()
        start = 0
        for i in range(1, len(hist) + 1):
            if i == len(hist) or hist[i]["act"] != hist[start]["act"]:
                shade.append(ax.axvspan(xs[start], xs[i - 1], color=COLOURS.get(hist[start]["act"], "#999"),
                                        alpha=0.12, lw=0))
                start = i

    if a.snapshot:
        time.sleep(a.after)
        update(0)
        fig.savefig(a.snapshot, dpi=100)
        print("saved", a.snapshot)
        os._exit(0)
    _anim = FuncAnimation(fig, update, interval=200, cache_frame_data=False)
    plt.show()
    os._exit(0)          # window closed: end at once (the ROS thread has no clean stop)


if __name__ == "__main__":
    main()
