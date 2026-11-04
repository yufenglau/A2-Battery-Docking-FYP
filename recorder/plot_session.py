#!/usr/bin/env python3
"""
Overview plot for one sensor_recorder.py session (no ROS needed).

Four panels on one time axis: motor mechanical power (sum of tau x dq),
hottest motor temperature, foot forces, and body speed + vertical
acceleration. Saves <session>/overview.png unless --out is given.

Run:
    python3 plot_session.py ~/a2_recorder/sessions/20261029_170000_walking
"""

import argparse
import csv
import math
import os
from datetime import datetime


def read(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def times(rows):
    return [datetime.fromisoformat(r["time_iso"]) for r in rows]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("--out")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    joints, sport, imu = (read(os.path.join(args.session, f"{n}.csv")) for n in ("joints", "sport", "imu"))
    fig, ax = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
    if joints:
        t = times(joints)
        ax[0].plot(t, [float(r["mech_w"]) for r in joints], lw=0.8)
        temps = [max(float(r[f"m{i}_temp_c"]) for i in range(12)) for r in joints]
        ax[1].plot(t, temps, lw=1.2)
    ax[0].set_ylabel("motor power\nsum tau*dq (W)")
    ax[1].set_ylabel("hottest motor\n(°C)")
    if sport:
        t = times(sport)
        for i in range(4):
            ax[2].plot(t, [float(r[f"foot_force_{i}"]) for r in sport], lw=0.8, label=f"foot {i}")
        ax[2].legend(loc="upper right", fontsize=8, ncol=4)
        ax[3].plot(t, [math.hypot(float(r["vel_x"]), float(r["vel_y"])) for r in sport], lw=1.2,
                   label="speed (m/s)")
    ax[2].set_ylabel("foot force\n(raw)")
    if imu:
        ax3b = ax[3].twinx()
        ax3b.plot(times(imu), [float(r["acc_z"]) for r in imu], lw=0.6, color="tab:orange",
                  label="vertical acc (m/s²)")
        ax3b.set_ylabel("vertical acc\n(m/s²)")
    ax[3].set_ylabel("speed (m/s)")
    ax[3].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
    ax[0].set_title(os.path.basename(os.path.normpath(args.session)))
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    out = args.out or os.path.join(args.session, "overview.png")
    fig.savefig(out, dpi=110)
    print(f"plot saved: {out}")


if __name__ == "__main__":
    main()
