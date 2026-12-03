#!/usr/bin/env python3
"""
G4 batch (3 Dec 2026): PPO + curriculum vs rule-based, 5 seeds x 3 worlds, then a summary table and plot.

Runs the trainings ONE AT A TIME (10 min each, about 2.5 h for 15 runs). Runs that already have a result
file in results/t22/ are skipped, so you can stop it (Ctrl+C) and start it again later.

Worlds:
  W0 realistic : camera + house + 1 cm pad error
  W1 no camera : FAST-LIO pose + house + 1 cm pad error   (e.g. too dark for the markers)
  W2 marker 23 hidden : camera + house + 1 cm pad error, one back marker covered

Run:  .venv-rl/bin/python run_g4.py            (all)
      .venv-rl/bin/python run_g4.py --summary  (only rebuild the table/plot from finished runs)
Output: results/t22/G4_SUMMARY.md, results/t22/g4_summary.png
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "t22")
PY = sys.executable
SEEDS = [0, 1, 2, 3, 4]
MINUTES = 10
WORLDS = [
    ("W0 realistic (camera + house + 1 cm pad error)", ["--pose", "aruco", "--house", "--pad-err", "0.01"],
     "tape_v2_aruco_house_pad10mm"),
    ("W1 no camera (FAST-LIO + house + 1 cm pad error)", ["--house", "--pad-err", "0.01"],
     "tape_v2_house_pad10mm"),
    ("W2 marker 23 hidden (camera + house + 1 cm pad error)", ["--pose", "aruco", "--house", "--pad-err", "0.01", "--hide", "23"],
     "tape_v2_aruco_house_pad10mm_hide23"),
]


def result_path(tag, seed):
    return os.path.join(OUT, f"ppo_cur_{tag}_bonus1_start0_seed{seed}.json")


def run_all():
    for wname, args, tag in WORLDS:
        if not os.path.exists(os.path.join(HERE, "results", f"baseline_summary_{tag}.json")):
            print(f"\n=== rule-based baseline: {wname}", flush=True)
            subprocess.run([PY, "run_baseline.py", *args], cwd=HERE, check=True)
        for seed in SEEDS:
            if os.path.exists(result_path(tag, seed)):
                print(f"skip (done): {wname}, seed {seed}", flush=True)
                continue
            print(f"\n=== PPO: {wname}, seed {seed} ({MINUTES} min)", flush=True)
            subprocess.run([PY, "train_ppo_curriculum.py", "--minutes", str(MINUTES), "--seed", str(seed), *args],
                           cwd=HERE, check=True)


def summary():
    lines = ["# G4: PPO + curriculum vs rule-based (simulation)", "",
             f"1,000 test runs per policy from the normal pre-dock start, same seeds for both controllers. "
             f"PPO: {MINUTES} min training per seed, curriculum + stop hint (training only).", "",
             "| World | Rule-based (best aim) | PPO mean ± sd over seeds | PPO per seed | PPO time | Rule time |",
             "|---|---|---|---|---|---|"]
    plot = []
    for wname, args, tag in WORLDS:
        bf = os.path.join(HERE, "results", f"baseline_summary_{tag}.json")
        if not os.path.exists(bf):
            continue
        b = json.load(open(bf))
        rb = max((b["aim at centre"], b["aim corrected"]), key=lambda s: s["contact_rate"])
        runs = [json.load(open(result_path(tag, s))) for s in SEEDS if os.path.exists(result_path(tag, s))]
        if not runs:
            lines.append(f"| {wname} | {100 * rb['contact_rate']:.1f} % | (no PPO runs yet) | | | {rb['mean_time_s']} s |")
            continue
        p = np.array([100 * r["test"]["contact_rate"] for r in runs])
        t = np.mean([r["test"]["mean_time_s"] for r in runs])
        per = ", ".join(f"{v:.1f}" for v in p)
        lines.append(f"| {wname} | {100 * rb['contact_rate']:.1f} % | **{p.mean():.1f} ± {p.std(ddof=1) if len(p) > 1 else 0:.1f} %** "
                     f"(n = {len(p)}) | {per} | {t:.1f} s | {rb['mean_time_s']} s |")
        plot.append((wname.split(" (")[0], 100 * rb["contact_rate"], p))
    lines += ["", "Simulation only. W2's marker model is an approximation (a fix needs >= 2 of the other markers; "
              "errors are not increased), see dock_env.py."]
    with open(os.path.join(OUT, "G4_SUMMARY.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    if plot:
        fig, ax = plt.subplots(figsize=(8, 4.2))
        x = np.arange(len(plot))
        ax.bar(x - 0.18, [r for _, r, _ in plot], 0.36, label="rule-based", color="#888")
        ax.bar(x + 0.18, [p.mean() for _, _, p in plot], 0.36, label="PPO + curriculum (mean)", color="#3b7dd8",
               yerr=[p.std(ddof=1) if len(p) > 1 else 0 for _, _, p in plot], capsize=4)
        for i, (_, _, p) in enumerate(plot):
            ax.scatter(np.full(len(p), i + 0.18), p, s=10, color="k", zorder=3)
        ax.set_xticks(x); ax.set_xticklabels([n for n, _, _ in plot])
        ax.set_ylabel("charged (%), 1,000 test runs"); ax.set_ylim(0, 105)
        ax.set_title("G4: PPO vs rule-based docking (simulation)"); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False); ax.grid(axis="y", alpha=0.3)
        fig.tight_layout(); fig.savefig(os.path.join(OUT, "g4_summary.png"), dpi=150)
    print("\nSaved results/t22/G4_SUMMARY.md and g4_summary.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true")
    if not ap.parse_args().summary:
        run_all()
    summary()
