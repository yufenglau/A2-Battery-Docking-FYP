#!/usr/bin/env python3
"""
A2 PRO all-sensor recorder (T10 / T14 data campaign).

Records the robot's body sensors into one folder per session, one CSV per
stream, so a session says: "during this activity, the joints, IMUs, feet and
UWB did this". Run the battery logger next to it for the battery side; both
write the same wall-clock time_iso column, so the files line up.

    stream      topic                type                       rate on robot   saved at
    joints      /lowstate            unitree_hg/LowState        ~1050 Hz        --joint-hz (50)
    imu         /lowstate            (its imu_state)            ~1050 Hz        --joint-hz (50)
    sport       /lf/sportmodestate   unitree_go/SportModeState  20 Hz           every message
    imu2        /lf/secondary_imu    unitree_hg/IMUState        ?               --imu-hz (50)
    lidar_imu_a /lidar_a/imu         sensor_msgs/Imu            ~200 Hz         --imu-hz (50)
    lidar_imu_b /lidar_b/imu         sensor_msgs/Imu            ~200 Hz         --imu-hz (50)
    uwb         /uwbstate            unitree_go/UwbState        2 Hz            every message

The LiDAR IMUs only exist while the Hesai driver runs; a silent stream just
ends up with 0 rows. Camera frames (camera_snap.py) and LiDAR point clouds
(ros2 bag) are separate, see record_session.sh.

Joints: 12 motors in motor_state[0..11] (slots 12-34 are unused; the hg
message is sized for humanoids). Order is PROBABLY FR, FL, RR, RL x
(hip, thigh, calf), like the Go2 (inferred from the joint signs on 1 Oct 2026,
not confirmed), so the
columns are named m0..m11, not by leg. mech_w = sum(tau x dq) over the 12
motors: positive = motors doing work, a first look at where walking power goes.

Run (ROS env with unitree_go + unitree_hg; on PC2: source ~/a2_battery/env.sh):
    python3 sensor_recorder.py --label lying --duration 120
    python3 sensor_recorder.py --label walking --out-dir ~/a2_recorder/sessions
"""

import argparse
import csv
import os
import time
from datetime import datetime

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Imu
from unitree_go.msg import SportModeState, UwbState
from unitree_hg.msg import IMUState, LowState

GAP_LIMIT_S = 1.0        # a stream silent for longer than this counts as a gap
N_MOTORS = 12


def r(x, n=4):
    return round(float(x), n)


# ---------- one function per stream: header + row from a message ----------
def joints_header():
    cols = ["tick"]
    for i in range(N_MOTORS):
        cols += [f"m{i}_q", f"m{i}_dq", f"m{i}_tau", f"m{i}_temp_c", f"m{i}_mode"]
    return cols + ["mech_w"]


def joints_row(m):
    row, mech = [m.tick], 0.0
    for ms in m.motor_state[:N_MOTORS]:
        row += [r(ms.q), r(ms.dq), r(ms.tau_est), ms.temperature[0], ms.mode]
        mech += ms.tau_est * ms.dq
    return row + [r(mech, 2)]


IMU_COLS = ["qw", "qx", "qy", "qz", "gyro_x", "gyro_y", "gyro_z",
            "acc_x", "acc_y", "acc_z", "roll", "pitch", "yaw", "temp_c"]


def hg_imu_row(s):
    """unitree_hg IMUState. Quaternion is w-first on our robot."""
    return ([r(v) for v in s.quaternion] + [r(v) for v in s.gyroscope]
            + [r(v) for v in s.accelerometer] + [r(v) for v in s.rpy] + [s.temperature])


def sport_header():
    cols = ["mode", "gait_type", "progress", "error_code", "body_height",
            "pos_x", "pos_y", "pos_z", "vel_x", "vel_y", "vel_z", "yaw_speed",
            "roll", "pitch", "yaw", "gyro_z"]
    cols += [f"foot_force_{i}" for i in range(4)]
    cols += [f"range_obstacle_{i}" for i in range(4)]
    cols += [f"foot_pos_{i}" for i in range(12)] + [f"foot_vel_{i}" for i in range(12)]
    return cols


def sport_row(s):
    return ([s.mode, s.gait_type, r(s.progress), s.error_code, r(s.body_height)]
            + [r(v) for v in s.position] + [r(v) for v in s.velocity] + [r(s.yaw_speed)]
            + [r(v) for v in s.imu_state.rpy] + [r(s.imu_state.gyroscope[2])]
            + list(s.foot_force) + [r(v, 3) for v in s.range_obstacle]
            + [r(v) for v in s.foot_position_body] + [r(v) for v in s.foot_speed_body])


ROS_IMU_COLS = ["qx", "qy", "qz", "qw", "gyro_x", "gyro_y", "gyro_z", "acc_x", "acc_y", "acc_z"]


def ros_imu_row(m):
    o, w, a = m.orientation, m.angular_velocity, m.linear_acceleration
    return [r(o.x), r(o.y), r(o.z), r(o.w), r(w.x), r(w.y), r(w.z), r(a.x), r(a.y), r(a.z)]


UWB_COLS = ["channel", "joy_mode", "orientation_est", "pitch_est", "distance_est", "yaw_est",
            "tag_roll", "tag_pitch", "tag_yaw", "base_roll", "base_pitch", "base_yaw",
            "joy_x", "joy_y", "error_state", "buttons", "enabled_from_app"]


def uwb_row(u):
    return ([u.channel, u.joy_mode] + [r(v) for v in (
        u.orientation_est, u.pitch_est, u.distance_est, u.yaw_est, u.tag_roll, u.tag_pitch,
        u.tag_yaw, u.base_roll, u.base_pitch, u.base_yaw)]
        + [r(v) for v in u.joystick] + [u.error_state, u.buttons, u.enabled_from_app])


class Stream:
    """One CSV file fed from one topic, at most max_hz rows per second, with gap watch."""

    def __init__(self, folder, name, topic, header, row_fn, max_hz):
        self.name, self.topic, self.row_fn = name, topic, row_fn
        self.period = 1.0 / max_hz if max_hz else 0.0
        self.path = os.path.join(folder, f"{name}.csv")
        self.file = None                 # opened on the first message: silent streams leave no file
        self.header = ["time_iso", "t_s"] + header
        self.count = self.rows = 0
        self.first_rx = self.last_rx = self.last_row = None
        self.gaps, self.in_gap = [], False

    def received(self, get_msg, now, t0):
        # get_msg() returns the message. It is only called when a row is written,
        # so the messages we skip are never unpacked (that unpacking was the CPU cost).
        if self.in_gap:
            self.gaps.append(now - self.last_rx)
            self.in_gap = False
            print(f"[recorder] {self.topic}: back after a {self.gaps[-1]:.2f} s gap")
        if self.first_rx is None:
            self.first_rx = now
        self.last_rx = now
        self.count += 1
        if self.last_row is not None and now - self.last_row < self.period:
            return                       # downsample: only the newest message per period is kept
        if self.file is None:
            self.file = open(self.path, "w", newline="", buffering=1)  # line-buffered: a crash loses at most 1 row
            self.writer = csv.writer(self.file)
            self.writer.writerow(self.header)
        self.writer.writerow([datetime.now().isoformat(timespec="milliseconds"), round(now - t0, 3)]
                             + self.row_fn(get_msg()))
        self.rows += 1
        self.last_row = now

    def check_gap(self, now):
        if self.last_rx is not None and not self.in_gap and now - self.last_rx > GAP_LIMIT_S:
            self.in_gap = True
            print(f"[recorder] WARNING {self.topic}: no message for > {GAP_LIMIT_S:.0f} s")

    def rate_hz(self):
        if self.count < 2:
            return 0.0
        return (self.count - 1) / (self.last_rx - self.first_rx)


class SensorRecorder(Node):
    def __init__(self, args):
        super().__init__("a2_sensor_recorder")
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.folder = os.path.join(args.out_dir, f"{stamp}_{args.label}")
        os.makedirs(self.folder, exist_ok=True)
        self.label, self.t0 = args.label, time.monotonic()
        self.deadline = self.t0 + args.duration if args.duration > 0 else None
        self.done = False

        f = self.folder
        self.joints = Stream(f, "joints", args.lowstate_topic, joints_header(), joints_row, args.joint_hz)
        self.imu = Stream(f, "imu", args.lowstate_topic, IMU_COLS, lambda m: hg_imu_row(m.imu_state),
                          args.joint_hz)
        self.streams = [
            self.joints, self.imu,
            Stream(f, "sport", "/lf/sportmodestate", sport_header(), sport_row, 0),
            Stream(f, "imu2", "/lf/secondary_imu", IMU_COLS, hg_imu_row, args.imu_hz),
            Stream(f, "lidar_imu_a", "/lidar_a/imu", ROS_IMU_COLS, ros_imu_row, args.imu_hz),
            Stream(f, "lidar_imu_b", "/lidar_b/imu", ROS_IMU_COLS, ros_imu_row, args.imu_hz),
            Stream(f, "uwb", "/uwbstate", UWB_COLS, uwb_row, 0),
        ]
        types = {"sport": SportModeState, "imu2": IMUState, "lidar_imu_a": Imu, "lidar_imu_b": Imu,
                 "uwb": UwbState}

        # Best-effort QoS: matches the robot's publishers whatever their setting.
        # One subscription feeds both joints.csv and imu.csv (same LowState message).
        # Light mode (default): raw=True hands us the message still packed (bytes), and we
        # unpack only the ones we save (50 of ~1050 per second for /lowstate). Same idea as
        # the navigation teammate's web-server fix (2 Nov). --decode-all = the old way, for a CPU comparison.
        self.raw = not args.decode_all
        self.create_subscription(LowState, args.lowstate_topic, self.on_lowstate, qos_profile_sensor_data,
                                 raw=self.raw)
        for s in self.streams[2:]:
            self.create_subscription(types[s.name], s.topic,
                                     lambda m, s=s, t=types[s.name]:
                                         s.received(self.lazy(m, t), time.monotonic(), self.t0),
                                     qos_profile_sensor_data, raw=self.raw)
        self.create_timer(0.5, self.tick)
        self.get_logger().info(f"recording '{args.label}' to {self.folder}"
                               + (f" for {args.duration:.0f} s" if self.deadline else " until Ctrl+C"))

    def lazy(self, data, msg_type):
        """A function that unpacks the message the first time it is asked, then reuses it."""
        if not self.raw:
            return lambda: data          # --decode-all: rclpy already unpacked it
        box = []

        def get():
            if not box:
                box.append(deserialize_message(data, msg_type))
            return box[0]
        return get

    def on_lowstate(self, m):
        now = time.monotonic()
        get = self.lazy(m, LowState)     # joints.csv and imu.csv share one unpack
        self.joints.received(get, now, self.t0)
        self.imu.received(get, now, self.t0)

    def tick(self):
        now = time.monotonic()
        for s in self.streams:
            s.check_gap(now)
        if int(now - self.t0) % 10 == 0 and now - self.t0 > 1:      # a short status line every ~10 s
            self.get_logger().info(" | ".join(f"{s.name} {s.rows}" for s in self.streams if s.count),
                                   throttle_duration_sec=9.0)
        if self.deadline and now >= self.deadline:
            self.done = True

    # ---------- end of session ----------
    def summary(self):
        dur = time.monotonic() - self.t0
        lines = [f"Sensor recording summary  {os.path.basename(self.folder)}",
                 f"label {self.label}, duration {dur:.1f} s",
                 f"{'stream':<12} {'topic':<20} {'msgs':>8} {'rate Hz':>8} {'rows':>7} {'gaps>1s':>7}"]
        for s in self.streams:
            if s.file:
                s.file.close()
            gaps = f"{len(s.gaps)}" + (" +open" if s.in_gap else "")
            lines.append(f"{s.name:<12} {s.topic:<20} {s.count:>8} {s.rate_hz():>8.1f} {s.rows:>7} {gaps:>7}")
        silent = [s.name for s in self.streams if s.count == 0]
        if silent:
            lines.append("no data (not published, or driver not running): " + ", ".join(silent))
        text = "\n".join(lines)
        with open(os.path.join(self.folder, "summary.txt"), "w") as f:
            f.write(text + "\n")
        print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", default="session", help="what the robot is doing, e.g. lying / walking")
    ap.add_argument("--duration", type=float, default=0, help="seconds to record (0 = until Ctrl+C)")
    ap.add_argument("--out-dir", default=os.path.expanduser("~/unitree_a2/recorder/sessions"))
    ap.add_argument("--joint-hz", type=float, default=50, help="rows per second for joints.csv / imu.csv")
    ap.add_argument("--imu-hz", type=float, default=50, help="rows per second for the other IMUs")
    ap.add_argument("--decode-all", action="store_true",
                    help="old behaviour: unpack every message (uses much more CPU; for comparison only)")
    ap.add_argument("--lowstate-topic", default="/lowstate", help="LowState topic (unitree_hg type)")
    args = ap.parse_args()

    rclpy.init()
    node = SensorRecorder(args)
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        node.summary()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
