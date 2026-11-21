#!/usr/bin/env python3
"""
T14: energy characterisation + baseline power model for the A2 PRO.

Uses every real battery log (19 Oct - 4 Nov 2026) and works out:
  1. Power per activity (lying / standing / turning / walking), split by what
     was running on PC2 (nothing / LiDAR driver only / full LiDAR stack with
     FAST-LIO).
  2. Hotel load: what the robot burns just by being switched on (lying, nothing
     extra running), plus what standing up and the LiDAR stack add on top.
  3. Walking: power vs speed, energy per metre (Wh/m) and cost of transport.
  4. A check of the simple model: leave one session out, predict that
     session's energy from the other sessions' numbers, compare with what
     the battery actually measured.

Only needs numpy + matplotlib (no ROS, no pandas). Run:
    python3 t14_energy_model.py            # writes everything into ./t14/
"""

import csv
import gzip
import json
import math
import os
from collections import defaultdict
from datetime import datetime, time as dtime

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HOME = os.path.expanduser("~")
HERE = os.path.dirname(os.path.abspath(__file__))
REPO_DATA = os.path.join(HERE, "..", "data", "battery")       # layout of the shared GitHub folder
OUT = os.environ.get("T14_OUT") or (os.path.join(REPO_DATA, "t14") if os.path.isdir(REPO_DATA)
                                    else os.path.join(HERE, "t14"))


def open_log(f):
    """Open a battery log on the laptop (logs/, ~/a2_session_*) or, in the shared
    GitHub folder, its gzip copy in data/battery/laptop or data/battery/pc2."""
    path = f if os.path.isabs(f) else os.path.join(HERE, f)
    if os.path.exists(path):
        return open(path)
    name = os.path.basename(f)
    for sub in ("laptop", "pc2"):
        gz = os.path.join(REPO_DATA, sub, name + ".gz")
        if os.path.exists(gz):
            return gzip.open(gz, "rt")
    raise FileNotFoundError(f"battery log {name} not found (laptop logs/ or {REPO_DATA}/laptop|pc2)")

# Mass for cost of transport. Retailers list ~37 kg with both batteries,
# one quotes the A2 user manual as ~42 kg. Not weighed by us yet -> both shown.
MASS_KG = 37.0
MASS_KG_ALT = 42.0
G = 9.81
PACK_WH = 907.2          # 2 x 453.6 Wh (Unitree spec, matches ~9 Wh per 1 % SoC)
RESERVE_SOC = 15         # never plan to go below this

# One entry per robot session. Overlapping laptop/PC2 logs of the same period
# are NOT both listed (that would count the same minutes twice).
# windows: (start, end, condition) in the log's own clock; outside = "off".
#   off   = nothing of ours on PC2 except the logger/recorder
#   light = Hesai LiDAR driver (+ obstacle_sectors), no FAST-LIO
#   stack = Hesai driver + FAST-LIO + obstacle_sectors (+ the navigation teammate's web)
#   excl  = mixed / not written down -> left out of the model
SESSIONS = [
    ("19 Oct", ["logs/battery_20261019_151227.csv",
                "logs/battery_20261019_153010.csv"], []),
    ("20 Oct", ["logs/battery_20261020_150544.csv"], []),
    ("22 Oct", ["logs/battery_20261022_152118.csv"],
     [("15:50", "16:40", "light"), ("17:00", "17:45", "excl")]),   # 17:00+ = LiDAR + teleop camera tests, mixed
    ("27 Oct", ["logs/pc2/battery_20261027_161055.csv",
                "logs/battery_20261027_164056.csv"], []),
    ("31 Oct", [HOME + "/a2_session_2026-10-31/battery_20261031_131544.csv"],
     [("14:48", "23:59", "stack")]),
    ("2 Nov", [HOME + "/a2_session_2026-11-02/from_pc2/battery/battery_20261102_124750.csv"],
     [("14:59", "23:59", "stack")]),
    ("4 Nov", ["logs/pc2/battery_20261104_121512.csv"],
     [("12:16", "14:47", "stack")]),
]

ACTIVITIES = ["lying", "standing", "turning", "walking"]
CONDITIONS = ["off", "light", "stack"]
MIN_SECONDS = 60         # ignore an (activity, condition) cell with less data than this


def hm(s):
    h, m = s.split(":")
    return dtime(int(h), int(m))


def condition_at(t, windows):
    for a, b, c in windows:
        if hm(a) <= t.time() < hm(b):
            return c
    return "off"


def load_session(name, files, windows):
    """Rows as dicts; dt = time to next row (capped), gap rows dropped."""
    rows = []
    for f in files:
        raw = []
        with open_log(f) as fh:
            for r in csv.DictReader(fh):
                if r.get("gap") == "1" or not r.get("load_w"):
                    continue
                raw.append(r)
        for i, r in enumerate(raw):
            t = datetime.fromisoformat(r["time_iso"])
            if i + 1 < len(raw):
                dt = (datetime.fromisoformat(raw[i + 1]["time_iso"]) - t).total_seconds()
                dt = dt if 0 < dt <= 0.5 else 0.1      # a jump = the gap itself, don't count it
            else:
                dt = 0.1
            rows.append({
                "t": t, "dt": dt, "w": float(r["load_w"]),
                "act": r["activity"], "v": abs(float(r["speed_mps"] or 0)),
                "soc": (float(r["p1_soc"]) + float(r["p2_soc"])) / 2,
                "cond": condition_at(t, windows), "session": name,
            })
    return rows


def cell_stats(rows):
    w = np.array([r["w"] for r in rows])
    dt = np.array([r["dt"] for r in rows])
    secs = dt.sum()
    return {"minutes": secs / 60, "mean_w": float((w * dt).sum() / secs),
            "median_w": float(np.median(w)), "std_w": float(w.std()),
            "wh": float((w * dt).sum() / 3600)}


def per_cell(rows):
    groups = defaultdict(list)
    for r in rows:
        if r["act"] in ACTIVITIES and r["cond"] != "excl":
            groups[(r["act"], r["cond"])].append(r)
    return {k: cell_stats(v) for k, v in groups.items() if sum(x["dt"] for x in v) >= MIN_SECONDS}


def pooled_model(sessions, names):
    """Time-weighted mean power per (activity, condition), plus the spread of
    the per-session means (the honest uncertainty: day-to-day variation)."""
    acc = defaultdict(lambda: [0.0, 0.0, []])        # wsum (W*s), secs, session means
    for n in names:
        for k, s in sessions[n]["cells"].items():
            acc[k][0] += s["mean_w"] * s["minutes"] * 60
            acc[k][1] += s["minutes"] * 60
            acc[k][2].append(s["mean_w"])
    model = {}
    for k, (ws, secs, means) in acc.items():
        model[k] = {"mean_w": ws / secs, "minutes": secs / 60, "n_sessions": len(means),
                    "session_min_w": min(means), "session_max_w": max(means),
                    "session_sd_w": float(np.std(means, ddof=1)) if len(means) > 1 else None}
    return model


def predict_power(model, act, cond):
    if (act, cond) in model:
        return model[(act, cond)]["mean_w"]
    # fall back: same activity, any condition (time-weighted)
    c = [(m["mean_w"], m["minutes"]) for (a, _), m in model.items() if a == act]
    if c:
        return sum(w * n for w, n in c) / sum(n for _, n in c)
    return None


def one_second_windows(rows):
    """Average 10 Hz rows into 1-s windows (smooths speed-sensor noise).
    A window counts only if every row in it is the same activity + condition."""
    out, buf = [], []
    for r in rows:
        if buf and (r["t"] - buf[0]["t"]).total_seconds() >= 1.0:
            if len({(b["act"], b["cond"]) for b in buf}) == 1:
                out.append({"act": buf[0]["act"], "cond": buf[0]["cond"],
                            "w": np.mean([b["w"] for b in buf]),
                            "v": np.mean([b["v"] for b in buf]),
                            "session": buf[0]["session"]})
            buf = []
        buf.append(r)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    sessions = {}
    for name, files, windows in SESSIONS:
        rows = load_session(name, files, windows)
        secs = sum(r["dt"] for r in rows)
        wh = sum(r["w"] * r["dt"] for r in rows) / 3600
        socs = [r["soc"] for r in rows]
        sessions[name] = {"rows": rows, "cells": per_cell(rows), "hours": secs / 3600,
                          "wh": wh, "soc_start": socs[0], "soc_end": socs[-1]}
    names = [s[0] for s in SESSIONS]
    allrows = [r for n in names for r in sessions[n]["rows"]]

    # ---- 1. pooled per-activity model ------------------------------------
    model = pooled_model(sessions, names)
    P = lambda a, c: model[(a, c)]["mean_w"] if (a, c) in model else None

    # ---- 2. hotel load and add-ons ----------------------------------------
    lying_off = P("lying", "off")
    stand_off = P("standing", "off")
    stand_stack = P("standing", "stack")
    lying_stack = P("lying", "stack")
    lying_light = P("lying", "light")
    # Add-ons are worked out WITHIN one session (same day, same battery level,
    # same room), then averaged over the sessions that have both cells.
    # Comparing pooled means across different days mixes in day-to-day drift.
    def paired(a1, c1, a2, c2):
        d = []
        for n in names:
            cs = sessions[n]["cells"]
            if (a1, c1) in cs and (a2, c2) in cs:
                d.append((n, cs[(a1, c1)]["mean_w"] - cs[(a2, c2)]["mean_w"]))
        if not d:
            return None
        return {"mean_w": float(np.mean([x for _, x in d])), "per_session": dict(d)}
    addons = {
        "hotel_load_w (lying, nothing extra; pooled)": {"mean_w": lying_off, "per_session": {
            n: sessions[n]["cells"][("lying", "off")]["mean_w"] for n in names if ("lying", "off") in sessions[n]["cells"]}},
        "standing_posture_w (standing - lying, both off)": paired("standing", "off", "lying", "off"),
        "lidar_driver_w (lying: light - off)": paired("lying", "light", "lying", "off"),
        "lidar_stack_w (standing: stack - off)": paired("standing", "stack", "standing", "off"),
        "lidar_stack_w (lying: stack - off)": paired("lying", "stack", "lying", "off"),
        "locomotion_w (walking - standing, both off)": paired("walking", "off", "standing", "off"),
        "locomotion_w (walking - standing, both stack)": paired("walking", "stack", "standing", "stack"),
    }

    # ---- 3. walking: power vs speed ---------------------------------------
    win = one_second_windows(allrows)
    walk = {c: [w for w in win if w["act"] == "walking" and w["cond"] == c] for c in CONDITIONS}
    edges = np.round(np.arange(0.05, 1.35, 0.10), 2)
    speed_bins = {}
    fits = {}
    for c, ws in walk.items():
        if len(ws) < MIN_SECONDS:
            continue
        v = np.array([w["v"] for w in ws]); p = np.array([w["w"] for w in ws])
        rows_c = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (v >= lo) & (v < hi)
            if m.sum() >= 30:                                   # >= 30 s in this bin
                vm, pm = float(v[m].mean()), float(p[m].mean())
                rows_c.append({"v_lo": float(lo), "v_hi": float(hi), "seconds": int(m.sum()),
                               "v_mean": vm, "p_mean_w": pm,
                               "wh_per_m": pm / (3600 * vm),
                               "cot": pm / (MASS_KG * G * vm),
                               "cot_alt_mass": pm / (MASS_KG_ALT * G * vm),
                               "net_cot": (pm - (stand_stack if c == "stack" else stand_off)) / (MASS_KG * G * vm)})
        speed_bins[c] = rows_c
        sel = (v >= 0.15)                                       # below this "walking" is mostly shuffling
        if sel.sum() >= 60:
            b, a = np.polyfit(v[sel], p[sel], 1)
            pred = a + b * v[sel]
            r2 = 1 - ((p[sel] - pred) ** 2).sum() / ((p[sel] - p[sel].mean()) ** 2).sum()
            fits[c] = {"intercept_w": float(a), "slope_w_per_mps": float(b), "r2": float(r2),
                       "n_seconds": int(sel.sum()), "v_range": [float(v[sel].min()), float(v[sel].max())]}

    # ---- 4. leave-one-session-out check -----------------------------------
    loso = []
    for test in names:
        train = [n for n in names if n != test]
        m = pooled_model(sessions, train)
        meas = pred = 0.0
        for r in sessions[test]["rows"]:
            if r["act"] not in ACTIVITIES or r["cond"] == "excl":
                continue
            p = predict_power(m, r["act"], r["cond"])
            if p is None:
                continue
            meas += r["w"] * r["dt"] / 3600
            pred += p * r["dt"] / 3600
        loso.append({"session": test, "hours": sessions[test]["hours"], "measured_wh": meas,
                     "predicted_wh": pred, "error_pct": 100 * (pred - meas) / meas})

    # ---- 5. Wh per 1 % SoC, runtime -----------------------------------------
    wh_per_pct = []
    for n in names:
        s = sessions[n]
        drop = s["soc_start"] - s["soc_end"]
        if drop >= 10:
            wh_per_pct.append({"session": n, "soc_drop": drop, "wh": s["wh"], "wh_per_pct": s["wh"] / drop})
    usable = PACK_WH * (100 - RESERVE_SOC) / 100
    runtime = {f"{a} ({c})": usable / P(a, c) for (a, c) in model}

    results = {"mass_kg": MASS_KG, "mass_kg_alt": MASS_KG_ALT, "pack_wh": PACK_WH,
               "sessions": {n: {k: v for k, v in sessions[n].items() if k not in ("rows", "cells")}
                            | {"cells": {f"{a}|{c}": s for (a, c), s in sessions[n]["cells"].items()}}
                            for n in names},
               "model": {f"{a}|{c}": v for (a, c), v in model.items()},
               "addons": addons, "walking_speed_bins": speed_bins, "walking_fit": fits,
               "loso": loso, "wh_per_pct": wh_per_pct,
               "runtime_h_to_15pct": runtime}
    with open(os.path.join(OUT, "t14_results.json"), "w") as f:
        json.dump(results, f, indent=1, default=str)

    plots(sessions, names, model, walk, speed_bins, fits, loso, stand_off, stand_stack)
    write_report(results, sessions, names)
    print(open(os.path.join(OUT, "T14_RESULTS.md")).read())


# ------------------------------------------------------------------ plots
def plots(sessions, names, model, walk, speed_bins, fits, loso, stand_off, stand_stack):
    colours = {"off": "#2a6f97", "light": "#8ab17d", "stack": "#e76f51"}

    # Fig 1: power per activity, one dot per session, bar = pooled mean
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = 0; ticks = []
    for a in ACTIVITIES:
        for c in CONDITIONS:
            if (a, c) not in model:
                continue
            m = model[(a, c)]
            ax.bar(x, m["mean_w"], color=colours[c], alpha=0.55, width=0.7)
            pts = [sessions[n]["cells"][(a, c)]["mean_w"] for n in names if (a, c) in sessions[n]["cells"]]
            ax.scatter([x] * len(pts), pts, color="k", s=12, zorder=3)
            ax.text(x, m["mean_w"] + 6, f"{m['mean_w']:.0f}", ha="center", fontsize=8)
            ticks.append((x, f"{a}\n{c}"))
            x += 1
        x += 0.5
    ax.set_xticks([t[0] for t in ticks]); ax.set_xticklabels([t[1] for t in ticks], fontsize=8)
    ax.set_ylabel("Battery power (W)")
    ax.set_title("A2 power by activity (bar = all sessions, dot = one session)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_power_by_activity.png"), dpi=150); plt.close(fig)

    # Fig 2: walking power vs speed + Wh/m
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    for c, ws in walk.items():
        if not ws:
            continue
        a1.scatter([w["v"] for w in ws], [w["w"] for w in ws], s=3, alpha=0.15, color=colours[c])
        if c in speed_bins and speed_bins[c]:
            bv = [b["v_mean"] for b in speed_bins[c]]
            a1.plot(bv, [b["p_mean_w"] for b in speed_bins[c]], "o-", color=colours[c], label=f"{c} (bin means)")
            a2.plot(bv, [b["wh_per_m"] for b in speed_bins[c]], "o-", color=colours[c], label=c)
        if c in fits:
            f = fits[c]; vv = np.linspace(*f["v_range"], 50)
            a1.plot(vv, f["intercept_w"] + f["slope_w_per_mps"] * vv, "--", color=colours[c], lw=1)
    a1.axhline(stand_off, color="grey", ls=":", lw=1); a1.text(0.02, stand_off + 4, "standing, stack off", fontsize=7, color="grey")
    a1.set_xlabel("Speed from leg odometry (m/s)"); a1.set_ylabel("Power (W)"); a1.set_ylim(0, 500)
    a1.set_title("Walking power vs speed (1-s windows)"); a1.legend(fontsize=7); a1.grid(alpha=0.3)
    a2.set_xlabel("Speed (m/s)"); a2.set_ylabel("Wh per metre"); a2.set_title("Energy per metre")
    a2.legend(fontsize=7); a2.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_walking_speed.png"), dpi=150); plt.close(fig)

    # Fig 3: leave-one-session-out
    fig, ax = plt.subplots(figsize=(5, 4.5))
    m = [l["measured_wh"] for l in loso]; p = [l["predicted_wh"] for l in loso]
    ax.scatter(m, p, color="#2a6f97")
    for l in loso:
        ax.annotate(f"{l['session']} ({l['error_pct']:+.0f} %)", (l["measured_wh"], l["predicted_wh"]), fontsize=7,
                    xytext=(4, -10), textcoords="offset points")
    top = max(m + p) * 1.1
    ax.plot([0, top], [0, top], "k--", lw=1); ax.set_xlim(0, top); ax.set_ylim(0, top)
    ax.set_xlabel("Measured energy (Wh)"); ax.set_ylabel("Predicted energy (Wh)")
    ax.set_title("Model check: leave one session out"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_loso_check.png"), dpi=150); plt.close(fig)


# ------------------------------------------------------------------ report
def write_report(res, sessions, names):
    L = []
    L.append("# T14 results (auto-generated by t14_energy_model.py)\n")
    L.append("## Sessions used\n")
    L.append("| Session | Hours | Energy (Wh) | SoC start → end |")
    L.append("|---|---|---|---|")
    for n in names:
        s = sessions[n]
        L.append(f"| {n} | {s['hours']:.2f} | {s['wh']:.0f} | {s['soc_start']:.0f} → {s['soc_end']:.0f} % |")
    tot_h = sum(sessions[n]["hours"] for n in names); tot_wh = sum(sessions[n]["wh"] for n in names)
    L.append(f"| **Total** | **{tot_h:.1f}** | **{tot_wh:.0f}** | |\n")

    L.append("## Power per activity (all sessions pooled)\n")
    L.append("| Activity | PC2 load | Minutes | Mean W | Sessions | Range of session means (W) |")
    L.append("|---|---|---|---|---|---|")
    for a in ACTIVITIES:
        for c in CONDITIONS:
            k = f"{a}|{c}"
            if k in res["model"]:
                m = res["model"][k]
                L.append(f"| {a} | {c} | {m['minutes']:.0f} | {m['mean_w']:.1f} | {m['n_sessions']} | "
                         f"{m['session_min_w']:.0f}–{m['session_max_w']:.0f} |")
    L.append("\n## Hotel load and add-ons\n")
    L.append("Differences are taken within the same session, then averaged.\n")
    L.append("| Part | Watts (mean) | Per session |"); L.append("|---|---|---|")
    for k, v in res["addons"].items():
        if v is None:
            L.append(f"| {k} | no data | |")
        else:
            per = ", ".join(f"{n} {x:+.1f}" if "hotel" not in k else f"{n} {x:.1f}" for n, x in v["per_session"].items())
            L.append(f"| {k} | {v['mean_w']:.1f} | {per} |")
    L.append("\n## Walking: speed bins\n")
    for c, rows in res["walking_speed_bins"].items():
        if not rows:
            continue
        L.append(f"**PC2 load: {c}**\n")
        L.append("| Speed bin (m/s) | Seconds | Mean W | Wh/m | CoT (37 kg) | CoT (42 kg) | Net CoT (37 kg) |")
        L.append("|---|---|---|---|---|---|---|")
        for b in rows:
            L.append(f"| {b['v_lo']:.2f}–{b['v_hi']:.2f} (mean {b['v_mean']:.2f}) | {b['seconds']} | {b['p_mean_w']:.0f} | "
                     f"{b['wh_per_m']:.3f} | {b['cot']:.2f} | {b['cot_alt_mass']:.2f} | {b['net_cot']:.2f} |")
        L.append("")
    L.append("**Linear fit P = a + b·v (speed ≥ 0.15 m/s)**\n")
    L.append("| PC2 load | a (W) | b (W per m/s) | R² | Seconds | Speed range |"); L.append("|---|---|---|---|---|---|")
    for c, f in res["walking_fit"].items():
        L.append(f"| {c} | {f['intercept_w']:.0f} | {f['slope_w_per_mps']:.0f} | {f['r2']:.2f} | {f['n_seconds']} | "
                 f"{f['v_range'][0]:.2f}–{f['v_range'][1]:.2f} |")
    L.append("\n## Model check: leave one session out\n")
    L.append("| Left-out session | Hours | Measured Wh | Predicted Wh | Error |"); L.append("|---|---|---|---|---|")
    for l in res["loso"]:
        L.append(f"| {l['session']} | {l['hours']:.2f} | {l['measured_wh']:.0f} | {l['predicted_wh']:.0f} | {l['error_pct']:+.1f} % |")
    errs = [abs(l["error_pct"]) for l in res["loso"]]
    L.append(f"\nMean absolute error: **{np.mean(errs):.1f} %**, worst {max(errs):.1f} %.\n")
    L.append("## Energy per 1 % SoC\n")
    L.append("| Session | SoC drop | Wh | Wh per 1 % |"); L.append("|---|---|---|---|")
    for w in res["wh_per_pct"]:
        L.append(f"| {w['session']} | {w['soc_drop']:.0f} % | {w['wh']:.0f} | {w['wh_per_pct']:.2f} |")
    L.append("\n## Runtime on a full pack down to 15 % (theory)\n")
    L.append("| Activity (PC2 load) | Hours |"); L.append("|---|---|")
    for k, h in sorted(res["runtime_h_to_15pct"].items(), key=lambda x: -x[1]):
        L.append(f"| {k} | {h:.1f} |")
    with open(os.path.join(OUT, "T14_RESULTS.md"), "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
