#!/usr/bin/env python3
"""
Lie-down / turning drift results from a2snap readings (+ the robot's leg odometry).

Reads the a2snap file (odom_snaps_<date>.jsonl) and, if given, the sensor recorder's
sport.csv files from the same session. For every trial with both an S and an L reading:

    FAST-LIO drift      the same numbers a2snap prints (back = +, robot's left = +,
                        in the standing robot's heading; centre = mean of front and rear dome)
    leg odometry        how far the robot's own leg-odometry position moved between the
                        S and L moments (straight-line, cm). It cannot see feet slipping.
    mode at S           robot mode in sport.csv at the S reading (1 lying, 2 stand,
                        3 walking mode: meanings read from the data, not confirmed)
    stand time          seconds in mode 2 just before the lie-down (Group B check)

Groups are given with --group NAME=trial,trial,... (any trial not listed = "other").

    python3 drift_results.py data/odom_snaps_2026-11-04.jsonl \\
        --sport ~/a2_session_2026-11-04/from_pc2/recorder/*/sport.csv \\
        --group control=0 --group A=6,10,11,12,13,14,15 --group B=17,18,19,20,21,22,23 \\
        --group turn_left=30 --group turn_right=31 --out results_2026-11-04.csv --plot drift_2026-11-04.png
"""
import argparse
import bisect
import csv
import datetime as dt
import json
import math
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a2snap import drift  # noqa: E402  (same maths as the live tool)

PC2_UTC_OFFSET_H = 8  # snap "t" is PC2's clock in UTC; sport.csv time_iso is PC2 local (SGT)


def load_snaps(path):
    snaps = {}
    for line in open(path):
        d = json.loads(line)
        if d["snap"].get("ok"):
            snaps[d["label"]] = d  # a repeated label keeps the newest reading, like a2snap
    return snaps


def load_sport(paths):
    rows = []
    for p in paths:
        with open(p) as f:
            for r in csv.DictReader(f):
                rows.append((dt.datetime.fromisoformat(r["time_iso"]), r))
    rows.sort(key=lambda x: x[0])
    return [t for t, _ in rows], [r for _, r in rows]


def snap_time(day, snap):
    t = dt.datetime.strptime(f"{day} {snap['snap']['t']}", "%Y-%m-%d %H:%M:%S")
    return t + dt.timedelta(hours=PC2_UTC_OFFSET_H)


def row_at(T, R, t):
    i = bisect.bisect_left(T, t)
    if i >= len(T) or abs((T[min(i, len(T) - 1)] - t).total_seconds()) > 2:
        return None, None
    return i, R[i]


def stand_time_before_lie(T, R, i_s, i_l):
    """Seconds the robot stayed in mode 2 right before it went to mode 1, between S and L."""
    for j in range(i_s, i_l + 1):
        if R[j]["mode"] == "1" and j > 0 and R[j - 1]["mode"] == "2":
            k = j - 1
            while k > 0 and R[k - 1]["mode"] == "2":
                k -= 1
            return (T[j - 1] - T[k]).total_seconds()
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("snaps")
    ap.add_argument("--sport", nargs="*", default=[])
    ap.add_argument("--group", action="append", default=[], help="NAME=trial,trial,...")
    ap.add_argument("--out", default=None, help="CSV with one row per trial")
    ap.add_argument("--plot", default=None, help="PNG: drift of each trial, coloured by group")
    a = ap.parse_args()

    day = os.path.basename(a.snaps).replace("odom_snaps_", "").replace(".jsonl", "")
    snaps = load_snaps(a.snaps)
    group_of = {}
    for g in a.group:
        name, trials = g.split("=", 1)
        for t in trials.split(","):
            group_of[t.strip()] = name
    T, R = load_sport(a.sport) if a.sport else ([], [])

    trials = sorted({k[1:] for k in snaps if k[:1] in "SL" and k[1:].isdigit()}, key=int)
    rows = []
    for t in trials:
        if "S" + t not in snaps or "L" + t not in snaps:
            continue
        S, L = snaps["S" + t]["snap"], snaps["L" + t]["snap"]
        res, cb, cl, dyaw, dz = drift(S, L)
        row = {"trial": int(t), "group": group_of.get(t, "other"),
               "laptop_S": snaps["S" + t]["laptop"], "laptop_L": snaps["L" + t]["laptop"],
               "front_back_cm": round(res["front"][0], 1), "front_left_cm": round(res["front"][1], 1),
               "rear_back_cm": round(res["rear"][0], 1), "rear_left_cm": round(res["rear"][1], 1),
               "back_cm": round(cb, 1), "left_cm": round(cl, 1), "total_cm": round(math.hypot(cb, cl), 1),
               "twist_deg": round(dyaw, 1), "height_change_cm": round(dz, 1),
               "lying_height_cm": round(100 * L["z"], 1), "standing_height_cm": round(100 * S["z"], 1),
               "wobble_cm": round(100 * max(S["x_spread_m"], L["x_spread_m"]), 1),
               "leg_odom_moved_cm": "", "mode_at_S": "", "stand_s_before_lie": ""}
        if T:
            i_s, rs = row_at(T, R, snap_time(day, snaps["S" + t]))
            i_l, rl = row_at(T, R, snap_time(day, snaps["L" + t]))
            if rs and rl:
                row["leg_odom_moved_cm"] = round(100 * math.hypot(float(rl["pos_x"]) - float(rs["pos_x"]),
                                                                  float(rl["pos_y"]) - float(rs["pos_y"])), 1)
                row["mode_at_S"] = rs["mode"]
                s = stand_time_before_lie(T, R, i_s, i_l)
                row["stand_s_before_lie"] = "" if s is None else round(s, 1)
        rows.append(row)

    if not rows:
        sys.exit("no complete trials")
    cols = list(rows[0])
    w = csv.DictWriter(sys.stdout if not a.out else open(a.out, "w", newline=""), fieldnames=cols)
    w.writeheader()
    w.writerows(rows)

    print("\ngroup        n  back cm (sd)   left cm (sd)   total cm (sd)  range         twist deg  leg odom cm",
          file=sys.stderr)
    for g in dict.fromkeys(r["group"] for r in rows):
        G = [r for r in rows if r["group"] == g]

        def ms(k):
            v = [r[k] for r in G]
            return f"{st.mean(v):5.1f} ({st.stdev(v):.1f})" if len(v) > 1 else f"{v[0]:5.1f}      "
        leg = [r["leg_odom_moved_cm"] for r in G if r["leg_odom_moved_cm"] != ""]
        legs = f"{st.mean(leg):.1f}" if leg else "-"
        rng = f"{min(r['total_cm'] for r in G):.1f}-{max(r['total_cm'] for r in G):.1f}"
        print(f"{g:<11} {len(G):2d}  {ms('back_cm')}   {ms('left_cm')}   {ms('total_cm')}   {rng:<12}  "
              f"{ms('twist_deg')}   {legs}", file=sys.stderr)

    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.5, 6))
        marks = {"A": ("o", "#d95f02"), "B": ("s", "#1b9e77"), "control": ("*", "#444444")}
        for g in dict.fromkeys(r["group"] for r in rows):
            if g.startswith("turn"):
                continue
            G = [r for r in rows if r["group"] == g]
            m, c = marks.get(g, ("^", "#7570b3"))
            ax.scatter([r["left_cm"] for r in G], [r["back_cm"] for r in G], marker=m, s=60, color=c,
                       label=f"{g} (n={len(G)})", zorder=3)
            for r in G:
                ax.annotate(str(r["trial"]), (r["left_cm"], r["back_cm"]), textcoords="offset points",
                            xytext=(5, 4), fontsize=8, color=c)
        # pad room for a contact aimed at the middle of its plate: about ±6 cm sideways, ±13 cm front/back
        ax.add_patch(plt.Rectangle((-6, -13), 12, 26, fill=False, ls="--", color="#888888",
                                   label="plate room (±6 × ±13 cm, from drawing)"))
        ax.axhline(0, color="#bbbbbb", lw=0.8)
        ax.axvline(0, color="#bbbbbb", lw=0.8)
        ax.set_xlabel("sideways drift, cm (+ = robot's left)")
        ax.set_ylabel("front/back drift, cm (+ = back)")
        ax.set_title(f"A2 lie-down drift, {day} (FAST-LIO, centre of body)")
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")
        fig.tight_layout()
        fig.savefig(a.plot, dpi=130)
        print(f"plot -> {a.plot}", file=sys.stderr)


if __name__ == "__main__":
    main()
