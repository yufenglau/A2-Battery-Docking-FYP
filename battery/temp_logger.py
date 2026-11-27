#!/usr/bin/env python3
"""
temp_logger.py - record the A2's temperatures over time (READ-ONLY, never moves the robot).

What it records, once every --interval seconds (default 10 s):
    battery pack 1 + 2   5 temperature sensors each, SoC, current   (/lf/bmsstate, /lf/secondary_bmsstate)
    12 leg motors        temperature of each motor                  (/lowstate, unitree_hg)
    body IMU             raw "temperature" field (unit UNKNOWN, reads ~80)
    PC2 computer         CPU package temperature                    (/sys/class/thermal)
    robot state          charging / discharging / idle, sport mode  (from battery current + /lf/sportmodestate)

Why slow sampling: temperatures change over minutes, not milliseconds. /lowstate arrives ~1050
times a second, so we take it "still packed" (raw=True) and only unpack ONE message per sample.
Same trick as recorder/sensor_recorder.py, keeps PC2 CPU low.

Motor order m0..m11 is PROBABLY FR, FL, RR, RL x (hip, thigh, calf), like the Go2 (inferred, not
confirmed), so the columns are named m0..m11, not by leg.

Output (in --out-dir):
    temps_YYYYMMDD_HHMMSS.csv            one row per sample
    temps_YYYYMMDD_HHMMSS_summary.txt    written when you stop it: start / end / max / rise per hour

Every minute it prints one status line. It prints WARN if a battery sensor goes above --warn-batt
(45 C) or a motor above --warn-motor (60 C). These are OUR provisional limits, not Unitree's.

Run on PC2 (robot computer):
    source ~/a2_battery/env.sh
    cd ~/a2_battery
    python3 -u temp_logger.py --out-dir ~/a2_battery/logs
Stop with Ctrl+C (or: pkill -INT -f "[t]emp_logger.py"). The summary is written on stop.
"""
import argparse
import csv
import glob
import os
import signal
import time
from datetime import datetime

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.serialization import deserialize_message
from unitree_go.msg import SportModeState
from unitree_hg.msg import BmsState, LowState

PACK_TOPICS = ("/lf/bmsstate", "/lf/secondary_bmsstate")
N_PACK_SENSORS = 5        # pack temperature array has 12 slots; only the first 5 are used (rest read 0)
N_MOTORS = 12
STALE_S = 5.0             # data older than this counts as "no data" (blank cell)
CHARGE_A = 0.5            # total current above +0.5 A = charging, below -0.5 A = discharging


def is_batt(col):
    """Battery temperature column, e.g. p1_t3_c. (Bug fix 23 Nov: "pc2_cpu_c" also starts with "p".)"""
    return col.startswith(("p1_t", "p2_t"))


def is_motor(col):
    """Motor temperature column, e.g. m7_c."""
    return col.startswith("m") and col[1].isdigit()


def find_cpu_sensor():
    """Path of the CPU package temperature file on PC2 (x86_pkg_temp), or None."""
    for zone in glob.glob("/sys/class/thermal/thermal_zone*"):
        try:
            with open(os.path.join(zone, "type")) as f:
                if f.read().strip() == "x86_pkg_temp":
                    return os.path.join(zone, "temp")
        except OSError:
            pass
    return None


def read_cpu_c(path):
    if not path:
        return ""
    try:
        with open(path) as f:
            return round(int(f.read().strip()) / 1000.0, 1)
    except (OSError, ValueError):
        return ""


class TempLogger(Node):
    def __init__(self, args):
        super().__init__("a2_temp_logger")
        self.args = args
        self.t0 = time.monotonic()
        self.packs = [None, None]           # (time received, BmsState)
        self.low_raw = None                 # (time received, packed bytes)
        self.sport = None                   # (time received, SportModeState)
        self.cpu_path = find_cpu_sensor()
        self.rows = 0
        self.stats = {}                     # column -> dict(first, last, max, max_t)
        self.warned = set()

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        os.makedirs(args.out_dir, exist_ok=True)
        self.csv_path = os.path.join(args.out_dir, f"temps_{stamp}.csv")
        self.f = open(self.csv_path, "w", newline="")
        self.w = csv.writer(self.f)
        self.cols = (["time_iso", "t_s", "status", "sport_mode"]
                     + [f"p{p}_{x}" for p in (1, 2) for x in
                        ["soc", "i_a"] + [f"t{k}_c" for k in range(1, N_PACK_SENSORS + 1)]]
                     + [f"m{k}_c" for k in range(N_MOTORS)]
                     + ["imu_temp_raw", "pc2_cpu_c"])
        self.w.writerow(self.cols)

        for i, topic in enumerate(PACK_TOPICS):
            self.create_subscription(BmsState, topic,
                                     lambda m, i=i: self.packs.__setitem__(i, (time.monotonic(), m)), 10)
        # raw=True: keep /lowstate packed; we unpack only the newest one when we take a sample.
        self.create_subscription(LowState, "/lowstate",
                                 lambda b: setattr(self, "low_raw", (time.monotonic(), b)),
                                 qos_profile_sensor_data, raw=True)
        self.create_subscription(SportModeState, "/lf/sportmodestate",
                                 lambda m: setattr(self, "sport", (time.monotonic(), m)),
                                 qos_profile_sensor_data)

        self.create_timer(args.interval, self.sample)
        self.create_timer(60.0, self.status_line)
        self.get_logger().info(f"logging temperatures every {args.interval:.0f} s to {self.csv_path}"
                               + ("" if self.cpu_path else " (PC2 CPU sensor not found)"))

    # ---------- helpers ----------
    def fresh(self, item):
        """The message if it arrived in the last STALE_S seconds, else None."""
        if item is None or time.monotonic() - item[0] > STALE_S:
            return None
        return item[1]

    def track(self, col, value, t_s):
        """Remember first / last / max of a temperature column for the summary."""
        if value == "" or value is None:
            return
        s = self.stats.setdefault(col, dict(first=value, first_t=t_s, last=value, last_t=t_s,
                                            max=value, max_t=t_s))
        s["last"], s["last_t"] = value, t_s
        if value > s["max"]:
            s["max"], s["max_t"] = value, t_s

    # ---------- one sample ----------
    def sample(self):
        t_s = round(time.monotonic() - self.t0, 1)
        row = {"time_iso": datetime.now().isoformat(timespec="seconds"), "t_s": t_s}

        total_a, have_current = 0.0, False
        for p in (0, 1):
            m = self.fresh(self.packs[p])
            n = p + 1
            if m is None:
                for x in ["soc", "i_a"] + [f"t{k}_c" for k in range(1, N_PACK_SENSORS + 1)]:
                    row[f"p{n}_{x}"] = ""
                continue
            amps = m.current / 1000.0                    # mA -> A, NEGATIVE = discharging (T7 verified)
            total_a += amps
            have_current = True
            row[f"p{n}_soc"] = m.soc
            row[f"p{n}_i_a"] = round(amps, 2)
            for k in range(N_PACK_SENSORS):
                v = m.temperature[k]
                row[f"p{n}_t{k + 1}_c"] = v if v != 0 else ""   # 0 = empty slot, not 0 C

        if not have_current:
            row["status"] = "no_battery_data"
        elif total_a > CHARGE_A:
            row["status"] = "charging"
        elif total_a < -CHARGE_A:
            row["status"] = "discharging"
        else:
            row["status"] = "idle"

        sport = self.fresh(self.sport)
        row["sport_mode"] = sport.mode if sport is not None else ""

        raw = self.fresh(self.low_raw)
        if raw is not None:
            low = deserialize_message(raw, LowState)      # unpack just this one message
            for k in range(N_MOTORS):
                row[f"m{k}_c"] = low.motor_state[k].temperature[0]
            row["imu_temp_raw"] = low.imu_state.temperature
        else:
            for k in range(N_MOTORS):
                row[f"m{k}_c"] = ""
            row["imu_temp_raw"] = ""

        row["pc2_cpu_c"] = read_cpu_c(self.cpu_path)

        self.w.writerow([row[c] for c in self.cols])
        self.f.flush()                                   # data is safe on disk even if PC2 loses power
        self.rows += 1

        for c in self.cols:
            if c.endswith("_c"):
                self.track(c, row[c], t_s)
        self.check_limits(row)

    def check_limits(self, row):
        for c in self.cols:
            v = row.get(c, "")
            if v == "" or not c.endswith("_c"):
                continue
            limit = self.args.warn_batt if is_batt(c) else (
                self.args.warn_motor if is_motor(c) else None)
            if limit is not None and v >= limit and c not in self.warned:
                self.warned.add(c)                       # warn once per sensor
                self.get_logger().warn(f"WARN {c} = {v} C (limit {limit} C, status {row['status']})")

    def group_max(self, is_group):
        vals = [s["last"] for c, s in self.stats.items() if is_group(c)]
        return max(vals) if vals else None

    def group_rise(self, is_group):
        vals = [s["last"] - s["first"] for c, s in self.stats.items() if is_group(c)]
        return max(vals) if vals else None

    def status_line(self):
        if not self.stats:
            self.get_logger().info("no temperature data yet (is the robot on and the env sourced?)")
            return
        b, m, cpu = self.group_max(is_batt), self.group_max(is_motor), self.stats.get("pc2_cpu_c", {}).get("last")
        br, mr = self.group_rise(is_batt), self.group_rise(is_motor)
        fmt = lambda v, r: "?" if v is None else f"{v:.0f} C ({r:+.0f})"
        self.get_logger().info(f"{self.rows} rows | battery max {fmt(b, br)} | motors max {fmt(m, mr)} | "
                               f"PC2 CPU {cpu if cpu is not None else '?'} C   (change since start in brackets)")

    # ---------- end ----------
    def write_summary(self):
        self.f.close()
        dur = time.monotonic() - self.t0
        lines = [f"Temperature log summary  {os.path.basename(self.csv_path)}",
                 f"duration {dur / 60:.1f} min, {self.rows} samples every {self.args.interval:.0f} s",
                 "", f"{'sensor':<14}{'start':>7}{'end':>7}{'max':>7}{'max at':>9}{'rise C/h':>10}"]
        for c in self.cols:
            s = self.stats.get(c)
            if not s:
                continue
            hours = (s["last_t"] - s["first_t"]) / 3600.0
            rate = f"{(s['last'] - s['first']) / hours:+.1f}" if hours > 0.05 else "-"
            lines.append(f"{c:<14}{s['first']:>7}{s['last']:>7}{s['max']:>7}"
                         f"{s['max_t'] / 60:>7.1f} m{rate:>10}")
        lines += ["", "Motor order m0..m11 PROBABLY FR, FL, RR, RL x (hip, thigh, calf) - inferred.",
                  "imu_temp_raw: unit unknown (reads ~80), not a Celsius value we trust.",
                  f"Warnings: {', '.join(sorted(self.warned)) if self.warned else 'none'} "
                  f"(limits battery {self.args.warn_batt} C, motor {self.args.warn_motor} C, provisional)"]
        text = "\n".join(lines)
        with open(self.csv_path.replace(".csv", "_summary.txt"), "w") as f:
            f.write(text + "\n")
        print("\n" + text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--interval", type=float, default=10.0, help="seconds between samples (default 10)")
    ap.add_argument("--out-dir", default=os.path.expanduser("~/a2_battery/logs"))
    ap.add_argument("--duration", type=float, default=0.0, help="stop after this many minutes (0 = until Ctrl+C)")
    ap.add_argument("--warn-batt", type=float, default=45.0, help="battery warning, C (provisional)")
    ap.add_argument("--warn-motor", type=float, default=60.0, help="motor warning, C (provisional)")
    args = ap.parse_args()

    # Make "kill" behave like Ctrl+C so the summary is always written.
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))

    rclpy.init()
    node = TempLogger(args)
    deadline = time.monotonic() + args.duration * 60 if args.duration > 0 else None
    try:
        while rclpy.ok() and (deadline is None or time.monotonic() < deadline):
            rclpy.spin_once(node, timeout_sec=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        node.write_summary()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
